"""Opt-in FlashVSR+ Base with bounded, reversible source fidelity and motion guards.

External model weights and CUDA are never bundled. A failed gate returns bicubic.
"""

import argparse
import json
import tempfile
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from neural.video_pipeline import is_cut

from .dataset_quality import hash_file
from .media_contract import inspect_video, restore_audio
from .publish import publish_new
from .video_io import reader, writer


def metadata(path):
    info = inspect_video(path)
    return info.width, info.height, info.frames, str(info.fps)


def _edge_energy(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))


def guarded_frame(
    low, raw, *, strength=0.55, max_lr_error=12.0, max_edge_ratio=2.2, base=None
):
    if not (0 <= strength <= 1 and max_lr_error > 0 and max_edge_ratio >= 1):
        raise ValueError("Invalid guard limits")
    h, w = low.shape[:2]
    if raw.shape != (2 * h, 2 * w, 3):
        raise ValueError("Candidate is not 2x input")
    if base is None:
        base = cv2.resize(low, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
    degraded = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)
    err = float(np.mean(np.abs(degraded.astype("float32") - low.astype("float32"))))
    edge_ratio = _edge_energy(raw) / (_edge_energy(base) + 0.25)
    if (
        not np.isfinite(err + edge_ratio)
        or err > max_lr_error
        or edge_ratio > max_edge_ratio
    ):
        return base, 0.0, "fidelity_or_sharpening"
    alpha = strength * max(0.0, 1.0 - err / max_lr_error)
    blended = np.clip(
        np.rint(
            base.astype("float32")
            + alpha * (raw.astype("float32") - base.astype("float32"))
        ),
        0,
        255,
    ).astype("uint8")
    return blended, alpha, "limited_residual"


def protected(guidance, frame, fps):
    if not guidance:
        return False
    t = frame / float(Fraction(fps))
    for segment in guidance.get("segments", []):
        if float(segment["start"]) <= t < float(segment["end"]) and (
            segment.get("restoration", {}).get("preserve_lips")
            or segment.get("delivery_cue") == "energetic"
        ):
            return True
    return any(
        abs(t - float(o.get("time", -1e9))) <= 0.5
        for o in guidance.get("onscreen_text", [])
    )


def _preview(low, base, raw, safe):
    h, w = base.shape[:2]
    nearest = cv2.resize(low, (w, h), interpolation=cv2.INTER_NEAREST)
    panel = np.concatenate([nearest, base, raw, safe], axis=1)
    for j, label in enumerate(
        ("Original pixels", "Bicubic", "Candidate", "Guarded result")
    ):
        cv2.rectangle(panel, (j * w, 0), ((j + 1) * w, 32), (20, 20, 20), -1)
        cv2.putText(
            panel,
            label,
            (j * w + 8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
    return panel


def _render(source, candidate, info, silent, preview, guidance, strength):
    w, h = 2 * info.width, 2 * info.height
    counts = {"frames": 0, "fallback": 0, "protected": 0, "temporal_fallback": 0}
    with (
        reader(source) as cap,
        reader(candidate) as rawcap,
        writer(silent, w, h, info.fps) as enc,
        writer(preview, 4 * w, h, info.fps) as comparison,
    ):
        previous_low = previous_safe = previous_base = None
        for index in range(info.frames):
            ok, low = cap.read()
            ok2, raw = rawcap.read()
            if not ok or not ok2:
                raise RuntimeError("Input ended early")
            base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
            if protected(guidance, index, info.fps):
                safe, alpha = base, 0
                counts["protected"] += 1
            else:
                safe, alpha, _ = guarded_frame(low, raw, strength=strength, base=base)
                if alpha and previous_low is not None and not is_cut(previous_low, low):
                    change = cv2.absdiff(safe, previous_safe).mean()
                    baseline = cv2.absdiff(base, previous_base).mean()
                    if change > baseline + 6.0:
                        safe, alpha = base, 0
                        counts["temporal_fallback"] += 1
            if not alpha:
                counts["fallback"] += 1
            enc.write(safe.tobytes())
            comparison.write(_preview(low, base, raw, safe).tobytes())
            previous_low, previous_safe, previous_base = low, safe, base
            counts["frames"] += 1
        if cap.read()[0] or rawcap.read()[0]:
            raise ValueError("Unexpected trailing frames")
    return counts


def video_guard(
    source, candidate, output, comparison, report, *, guidance=None, strength=0.55
):
    source, candidate = Path(source).resolve(), Path(candidate).resolve()
    targets = [Path(p).absolute() for p in (output, comparison, report)]
    output, comparison, report = targets
    if len({p.resolve() for p in (source, candidate, *targets)}) != 5:
        raise ValueError("Input and output paths must be unique")
    if not source.is_file() or not candidate.is_file():
        raise FileNotFoundError("Input missing")
    if any(p.exists() or p.is_symlink() for p in targets):
        raise FileExistsError("Refusing overwrite")
    if not 0 <= strength <= 1:
        raise ValueError("Invalid guard strength")
    if any(p.suffix.lower() != ".mp4" for p in (output, comparison)):
        raise ValueError("Output and preview must be MP4")
    info = inspect_video(source)
    info.validate_output(inspect_video(candidate))
    if info.width % 2 or info.height % 2:
        raise ValueError("Even input dimensions required")
    source_hash, candidate_hash = hash_file(source), hash_file(candidate)

    with ExitStack() as stack:
        # Stage each item beside its destination, even across filesystems.
        def stage(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(
                tempfile.TemporaryDirectory(prefix=".guarded-", dir=path.parent)
            )
            return Path(folder) / ("final" + path.suffix)

        final, final_preview, record = (stage(p) for p in targets)
        silent = final.parent / "frames.tmp.mp4"
        preview = final_preview.parent / "preview.tmp.mp4"
        counts = _render(source, candidate, info, silent, preview, guidance, strength)
        restore_audio(source, info, silent, final)
        restore_audio(source, info, preview, final_preview, width_scale=8)
        if hash_file(source) != source_hash or hash_file(candidate) != candidate_hash:
            raise RuntimeError("An input was modified")
        result = {
            "status": "experimental_guarded_output",
            "raw_neural_quality_proven": False,
            "source_sha256": source_hash,
            "candidate_sha256": candidate_hash,
            "counts": counts,
            "config": {"strength": strength, "max_lr_error": 12, "max_edge_ratio": 2.2},
            "warning": "Heuristic guards do not prove accuracy, identity, lip sync, or perceptual quality",
        }
        record.write_text(json.dumps(result, indent=2), encoding="utf-8")
        publish_new((record, report), (final_preview, comparison), (final, output))
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--candidate", type=Path, help="Pre-rendered 2x model video")
    p.add_argument("--python", type=Path, help="Python executable in isolated CUDA env")
    p.add_argument(
        "--upstream", type=Path, help="Official FlashVSR+ repo with Base weights"
    )
    p.add_argument("--comparison", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--guidance", type=Path)
    p.add_argument("--strength", type=float, default=0.55)
    args = p.parse_args(argv)
    guidance = (
        json.loads(args.guidance.read_text(encoding="utf-8")) if args.guidance else None
    )
    with tempfile.TemporaryDirectory(prefix=".flash-restoration-") as tmp:
        candidate = args.candidate
        if candidate is None:
            if not (args.python and args.upstream):
                p.error("Provide --candidate or --python and --upstream")
            from .external_engines import main as external_engine_main

            candidate = Path(tmp) / "model.mp4"
            external_engine_main(
                [
                    "flashvsr_plus",
                    str(args.source),
                    str(candidate),
                    "--python",
                    str(args.python),
                    "--upstream",
                    str(args.upstream),
                    "--preset",
                    "base",
                ]
            )
        report = video_guard(
            args.source,
            candidate,
            args.output,
            args.comparison,
            args.report,
            guidance=guidance,
            strength=args.strength,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
