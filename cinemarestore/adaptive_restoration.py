"""Scene-aware, dialogue-guided restoration controller.

Conservative by construction: dialogue analysis never rewrites image, speech,
subtitles, or model weights. Candidate neural engines must be explicitly opted in.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from .media_contract import inspect_video, restore_audio

ENGINES = (
    "bicubic",
    "fastvr",
    "seedvr2",
    "flashvsr_plus",
    "realbasicvsr",
    "temporal_refiner",
)


def ffprobe(path):
    p = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(p.stdout)
    if not data.get("streams"):
        raise ValueError("No video stream")
    v = data["streams"][0]
    fps = Fraction(v["avg_frame_rate"])
    if v.get("r_frame_rate") and Fraction(v["r_frame_rate"]) != fps:
        raise ValueError(
            "Variable-frame-rate inputs require CFR normalization before scene routing"
        )
    if fps <= 0:
        raise ValueError("Invalid video FPS")
    n = int(v.get("nb_read_frames") or 0)
    if not n:
        raise ValueError("Could not count video frames")
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": str(fps),
        "frames": n,
        "duration": float(Fraction(n, 1) / fps),
    }


def detect_scene_frames(video, metadata, *, threshold=0.35, min_scene_frames=8):
    """Find candidate hard cuts from FFmpeg scene-change scores.

    Inexact timestamps are rounded to nearest CFR frame. Use explicit scene
    boundaries for variable-framerate video or precise editorial cuts.
    """
    if not 0 < threshold < 1 or min_scene_frames < 1:
        raise ValueError("Invalid scene detection parameters")
    fps = float(Fraction(metadata["fps"]))
    n = metadata["frames"]
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        str(video),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    guesses = []
    for line in p.stderr.splitlines():
        if "Parsed_showinfo" not in line:
            continue
        match = re.search(r"pts_time:\s*([0-9.]+)", line)
        if match:
            frame = round(float(match.group(1)) * fps)
            if 0 < frame < n:
                guesses.append(frame)
    cuts = [0]
    for frame in sorted(set(guesses)):
        if frame - cuts[-1] >= min_scene_frames and n - frame >= min_scene_frames:
            cuts.append(frame)
    return cuts + [n]


def _overlaps(start, end, item):
    a, b = (
        float(item.get("start", item.get("time", -1))),
        float(item.get("end", item.get("time", -1))),
    )
    return a < end and b > start


def _text_at(start, end, items, radius=1.0):
    # OCR results are sparse snapshots. Treat sightings near the clip as protected.
    return [
        o for o in items if start - radius <= float(o.get("time", -1)) < end + radius
    ]


@dataclass(frozen=True)
class ScenePlan:
    index: int
    start_frame: int
    end_frame: int
    engine: str
    profile: str
    speech_rate_wps: float
    delivery_cue: str
    protected_text: bool
    reason: str


def plan_scenes(
    guidance,
    metadata,
    *,
    scene_frames=None,
    allowed=("bicubic",),
    primary="flashvsr_plus",
    protect_text=True,
):
    """Return deterministic frame-accurate per-scene execution plans.

    scene_frames are exact frame boundaries including 0 and video frame count.
    They can come from a shot detector; no ASR segment can split a scene here.
    """
    if primary not in ENGINES:
        raise ValueError("Unknown preferred engine")
    allowed = tuple(allowed)
    if (
        not allowed
        or any(e not in ENGINES for e in allowed)
        or "bicubic" not in allowed
    ):
        raise ValueError("Allowed engines must include bicubic fallback")
    frames = int(metadata["frames"])
    if frames <= 0:
        raise ValueError("No video frames")
    fps = float(Fraction(metadata["fps"]))
    cuts = list(scene_frames) if scene_frames is not None else [0, frames]
    if (
        len(cuts) < 2
        or cuts[0] != 0
        or cuts[-1] != frames
        or any(not isinstance(x, int) or isinstance(x, bool) for x in cuts)
        or any(a >= b for a, b in itertools.pairwise(cuts))
    ):
        raise ValueError(
            "Scene boundaries must be strictly increasing frame indices from 0 to N"
        )
    segments = guidance.get("segments", [])
    ocr = guidance.get("onscreen_text", [])
    result = []
    for i, (start_frame, end_frame) in enumerate(itertools.pairwise(cuts)):
        start, end = start_frame / fps, end_frame / fps
        speech = [s for s in segments if _overlaps(start, end, s)]
        rates = [float(s.get("speech_rate_wps", 0)) for s in speech]
        fast = bool(rates and max(rates) >= 3.4)
        energetic = any(s.get("delivery_cue") == "energetic" for s in speech)
        protected = bool(_text_at(start, end, ocr))
        cue = (
            "energetic"
            if energetic
            else "soft"
            if speech and all(s.get("delivery_cue") == "soft" for s in speech)
            else "neutral"
        )
        engine = primary if primary in allowed else "bicubic"
        reason = (
            "Preferred explicitly enabled restoration engine"
            if engine != "bicubic"
            else "Safe default: bicubic"
        )
        profile = "normal"
        if fast or energetic:
            profile = "motion_safe"
            # No uncalibrated neural sharpening during fast dialogue or high-energy motion.
            engine = "bicubic"
            reason = "Fast or energetic speech: protect lip contours and timing"
        if protected and protect_text:
            profile = "text_safe"
            engine = "bicubic"
            reason = "On-screen OCR sighting: avoid rewriting typography"
        result.append(
            ScenePlan(
                i,
                start_frame,
                end_frame,
                engine,
                profile,
                round(max(rates, default=0), 3),
                cue,
                protected,
                reason,
            )
        )
    return result


def write_plan(plan, destination, metadata=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "metadata": metadata or {},
        "scenes": [asdict(item) for item in plan],
    }
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


def _run(cmd, cwd=None):
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def _extract_frames(source, target, start_frame, end_frame, fps):
    # trim by decoded frame index, not floating second boundaries.
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            source,
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "ultrafast",
            "-r",
            str(fps),
            target,
        ]
    )


def _bicubic(source, target):
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            source,
            "-vf",
            "scale=iw*2:ih*2:flags=bicubic",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "medium",
            target,
        ]
    )


def _external(engine, source, target, config):
    """Invoke opt-in isolated backends without importing model frameworks."""
    if engine == "temporal_refiner":
        from .dataset_train import infer as refiner_infer

        refiner_infer(
            source,
            target,
            config["checkpoint"],
            device=config.get("device", "cpu"),
            tile=int(config.get("tile", 160)),
            allow_unvalidated=config.get("allow_unvalidated") is True,
        )
        return
    if engine == "fastvr":
        from .fastvr_backend import main as fastvr_main

        argv = [
            str(source),
            str(target),
            "--python",
            config["python"],
            "--checkpoint",
            config["checkpoint"],
            "--low-memory",
            config.get("low_memory", "on"),
        ]
        fastvr_main(argv)
        return
    from .external_engines import main as external_main

    argv = [
        engine,
        str(source),
        str(target),
        "--python",
        config["python"],
        "--upstream",
        config["upstream"],
    ]
    if config.get("checkpoint"):
        argv += ["--checkpoint", config["checkpoint"]]
    if engine == "flashvsr_plus":
        argv += ["--preset", config.get("preset", "base")]
    external_main(argv)


def execute_plan(source, output, plans, metadata, engine_config=None):
    """Run scene-local enhancement and reassemble with the *original* audio.

    Returns only after frame-count, FPS and dimensions checks. Never overwrites.
    Publish the finished video exclusively on the same filesystem.
    """
    source, output = Path(source).resolve(), Path(output).absolute()
    if (
        not source.is_file()
        or output.exists()
        or output.is_symlink()
        or output.suffix.lower() != ".mp4"
    ):
        raise ValueError("Input missing, output exists, or output is not MP4")
    if (
        not plans
        or plans[0].start_frame != 0
        or plans[-1].end_frame != metadata["frames"]
    ):
        raise ValueError("Plan does not cover the full video")
    for a, b in itertools.pairwise(plans):
        if a.end_frame != b.start_frame:
            raise ValueError("Plan has gaps or overlaps")
    original = inspect_video(source)
    if (
        metadata["width"],
        metadata["height"],
        metadata["frames"],
        Fraction(metadata["fps"]),
    ) != (original.width, original.height, original.frames, original.fps):
        raise ValueError("Plan metadata does not match the source")
    config = engine_config or {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".adaptive-", dir=output.parent) as temp:
        tmp = Path(temp)
        restored = []
        for scene in plans:
            clip = tmp / f"input-{scene.index:05}.mp4"
            result = tmp / f"up-{scene.index:05}.mp4"
            _extract_frames(
                source, clip, scene.start_frame, scene.end_frame, metadata["fps"]
            )
            if scene.engine == "bicubic":
                _bicubic(clip, result)
            else:
                if scene.engine not in config:
                    raise ValueError(
                        f"Missing isolated runtime configuration for {scene.engine}"
                    )
                _external(scene.engine, clip, result, config[scene.engine])
            actual = ffprobe(result)
            expected = scene.end_frame - scene.start_frame
            if (
                actual["frames"] != expected
                or Fraction(actual["fps"]) != original.fps
                or actual["width"] != metadata["width"] * 2
                or actual["height"] != metadata["height"] * 2
            ):
                raise RuntimeError(
                    f"Scene {scene.index} failed dimension/frame-count verification"
                )
            restored.append(result)
        listing = tmp / "concat.txt"
        listing.write_text(
            "".join("file '" + str(f).replace("'", "'\\''") + "'\n" for f in restored),
            encoding="utf-8",
        )
        silent = tmp / "video.mp4"
        final = tmp / "final.mp4"
        _run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                listing,
                "-an",
                "-vf",
                f"setpts=N/({original.fps}*TB)",
                "-r",
                str(original.fps),
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-preset",
                "medium",
                silent,
            ]
        )
        restore_audio(source, original, silent, final)
        output.hardlink_to(final)
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--guidance", required=True, type=Path)
    p.add_argument(
        "--scenes", type=Path, help="Optional JSON array of exact frame boundaries"
    )
    p.add_argument(
        "--no-scene-detect", action="store_true", help="Treat entire video as one scene"
    )
    p.add_argument("--scene-threshold", type=float, default=0.35)
    p.add_argument(
        "--engines",
        default="bicubic",
        help="Comma-separated opt-in engines, always including bicubic",
    )
    p.add_argument("--prefer", default="flashvsr_plus", choices=ENGINES)
    p.add_argument(
        "--engine-config",
        type=Path,
        help="JSON map of engine to isolated runtime settings",
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument(
        "--plan-output",
        type=Path,
        help="Defaults to output path with .plan.json suffix",
    )
    args = p.parse_args(argv)
    if not args.video.is_file() or not args.guidance.is_file():
        p.error("Source video and dialogue guidance JSON must exist")
    info = ffprobe(args.video)
    guidance = json.loads(args.guidance.read_text(encoding="utf-8"))
    if guidance.get("schema_version") != 1:
        p.error("Unsupported guidance schema")
    cuts = (
        json.loads(args.scenes.read_text())
        if args.scenes
        else None
        if args.no_scene_detect
        else detect_scene_frames(args.video, info, threshold=args.scene_threshold)
    )
    allowed = tuple(x.strip() for x in args.engines.split(",") if x.strip())
    plan = plan_scenes(
        guidance, info, scene_frames=cuts, allowed=allowed, primary=args.prefer
    )
    plan_path = args.plan_output or args.output.with_suffix(".plan.json")
    write_plan(plan, plan_path, info)
    if not args.plan_only:
        cfg = json.loads(args.engine_config.read_text()) if args.engine_config else {}
        execute_plan(args.video, args.output, plan, info, cfg)
    print(
        json.dumps(
            {
                "plan": str(plan_path),
                "output": None if args.plan_only else str(args.output),
                "scene_count": len(plan),
                "engines": sorted({s.engine for s in plan}),
            }
        )
    )


if __name__ == "__main__":
    main()
