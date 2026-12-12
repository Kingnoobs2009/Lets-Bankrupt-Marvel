"""Reference-aware model gate against cubic 2x; never promote on training data alone.

Measures PSNR, luma SSIM, mean frame-difference error and a simple
reference-flow-warped temporal residual error. These are diagnostics, not a
perceptual/video-quality guarantee; real unseen validation remains mandatory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .dataset_forge import audit_existing, read_jsonl
from .media_contract import inspect_video


def frames(path, max_frames=180):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Unable to decode video")
    result = []
    try:
        for _ in range(max_frames + 1):
            good, x = cap.read()
            if not good:
                break
            if len(result) == max_frames:
                raise ValueError("Video exceeds evaluation frame budget")
            result.append(x)
    finally:
        cap.release()
    return result


def _ssim_luma(a, b):
    x = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu1 = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu1 * mu2
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    return float(
        np.mean(
            ((2 * mu1 * mu2 + c1) * (2 * s12 + c2))
            / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))
        )
    )


def _warp_error(ref_prev, ref_curr, pred_prev, pred_curr):
    h, w = ref_curr.shape[:2]
    size = (max(64, w // 4), max(36, h // 4))

    def gray(x):
        return cv2.cvtColor(
            cv2.resize(x, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )

    a, b = gray(ref_curr), gray(ref_prev)
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 11, 2, 5, 1.1, 0)
    xx, yy = np.meshgrid(
        np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32)
    )
    coords = np.stack((xx + flow[:, :, 0], yy + flow[:, :, 1]), axis=2)

    def residual(prev, curr):
        prev = cv2.resize(prev, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        curr = cv2.resize(curr, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        warped = cv2.remap(
            prev, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101
        )
        return curr - warped

    ref_res = residual(ref_prev, ref_curr)
    pred_res = residual(pred_prev, pred_curr)
    return float(np.mean(np.abs(ref_res - pred_res)))


def _summarize(reference, predictions):
    if len(predictions) != len(reference) or not reference:
        raise ValueError("Mismatching frame count")
    if any(p.shape != r.shape for r, p in zip(reference, predictions)):
        raise ValueError("Mismatching geometry")
    mse = []
    ssim = []
    diff = []
    warp = []
    flicker = []
    for i, (r, p) in enumerate(zip(reference, predictions)):
        mse.append(float(np.mean((r.astype(np.float32) - p.astype(np.float32)) ** 2)))
        ssim.append(_ssim_luma(r, p))
        if i:
            residual_r = r.astype(np.float32) - reference[i - 1].astype(np.float32)
            residual_p = p.astype(np.float32) - predictions[i - 1].astype(np.float32)
            diff.append(float(np.mean(np.abs(residual_r - residual_p))))
            warp.append(_warp_error(reference[i - 1], r, predictions[i - 1], p))
            rmean = float(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY).mean())
            rpmean = float(cv2.cvtColor(reference[i - 1], cv2.COLOR_BGR2GRAY).mean())
            pmean = float(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).mean())
            ppmean = float(cv2.cvtColor(predictions[i - 1], cv2.COLOR_BGR2GRAY).mean())
            flicker.append(abs((rmean - rpmean) - (pmean - ppmean)))
    return {
        "psnr_db": round(10 * math.log10(255.0**2 / max(1e-8, np.mean(mse))), 4),
        "ssim_luma": round(float(np.mean(ssim)), 5),
        "temporal_difference_error": round(float(np.mean(diff)), 4) if diff else None,
        "flow_warp_temporal_error": round(float(np.mean(warp)), 4) if warp else None,
        "luma_flicker_error": round(float(np.mean(flicker)), 4) if flicker else None,
    }


def verify_holdout(dataset, source_id, reference, low_res):
    root = Path(dataset).resolve()
    matches = [
        row
        for row in read_jsonl(root / "train_pairs.jsonl")
        if row.get("source_id") == source_id
    ]
    if not source_id or len(matches) != 1:
        raise ValueError("Expected exactly one matching holdout source")
    item = matches[0]
    if (
        item.get("origin") not in ("commons", "archive", "locally_owned")
        or item.get("people_voice_reviewed") is not True
        or item.get("split") not in ("val", "test")
    ):
        raise ValueError("No reviewed real holdout for this source")
    if not audit_existing(root, check_media=True)["passed"]:
        raise ValueError("Holdout dataset audit failed")
    for kind, given in (("reference", reference), ("input", low_res)):
        if (root / item[kind]).resolve() != Path(given).resolve():
            raise ValueError("Holdout media does not match audited catalog")
    return True


def evaluate(
    reference,
    low_res,
    restored,
    *,
    origin="synthetic",
    dataset=None,
    source_id=None,
    min_psnr_gain=0.1,
    max_warp_regression=0.03,
    min_ssim_gain=-0.002,
):
    if origin not in ("synthetic", "training_real", "heldout_real"):
        raise ValueError("Unrecognized evaluation origin")
    holdout_verified = False
    if origin == "heldout_real":
        if not dataset or not source_id:
            raise ValueError(
                "A manifest and source ID are required for held-out footage"
            )
        holdout_verified = verify_holdout(dataset, source_id, reference, low_res)
    videos = [inspect_video(p) for p in (reference, low_res, restored)]
    if not 2 <= videos[0].frames <= 180:
        raise ValueError("Expected 2..180 frames for temporal evaluation")
    videos[1].validate_output(videos[0])
    videos[1].validate_output(videos[2])
    ref = frames(reference)
    lr = frames(low_res)
    pred = frames(restored)
    if not (len(ref) == len(lr) == len(pred) == videos[0].frames):
        raise ValueError("Frames misaligned")
    h, w = ref[0].shape[:2]
    if h % 2 or w % 2 or not all(x.shape[:2] == (h // 2, w // 2) for x in lr):
        raise ValueError("Reference and LR are not 2x aligned")
    bicubic = [cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC) for x in lr]
    base = _summarize(ref, bicubic)
    candidate = _summarize(ref, pred)
    psnr_delta = candidate["psnr_db"] - base["psnr_db"]
    ssim_delta = candidate["ssim_luma"] - base["ssim_luma"]
    warp_before = base["flow_warp_temporal_error"]
    warp_delta = (candidate["flow_warp_temporal_error"] - warp_before) / max(
        warp_before, 1e-6
    )
    local_gates = {
        "psnr_gain": psnr_delta >= min_psnr_gain,
        "ssim_regression": ssim_delta >= min_ssim_gain,
        "temporal_regression": warp_delta <= max_warp_regression,
    }
    improvement = all(local_gates.values())
    return {
        "schema_version": 1,
        "origin": origin,
        "frames": len(ref),
        "bicubic": base,
        "candidate": candidate,
        "delta": {
            "psnr_db": round(psnr_delta, 4),
            "ssim": round(ssim_delta, 5),
            "relative_flow_warp_error": round(warp_delta, 5),
        },
        "gates": local_gates,
        "passes_local_quality_gates": improvement,
        "independent_real_holdout": origin == "heldout_real" and holdout_verified,
        "eligible_for_human_promotion_review": improvement
        and origin == "heldout_real"
        and holdout_verified,
        "note": "A passing metric gate does not replace checking lip-sync, text, faces and real long shots",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--low-res", type=Path, required=True)
    p.add_argument("--restored", type=Path, required=True)
    p.add_argument(
        "--origin",
        choices=["synthetic", "training_real", "heldout_real"],
        default="synthetic",
    )
    p.add_argument(
        "--dataset", type=Path, help="Catalog root required for heldout_real"
    )
    p.add_argument("--source-id", help="Source ID proving held-out membership")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite evaluation")
    result = evaluate(
        args.reference,
        args.low_res,
        args.restored,
        origin=args.origin,
        dataset=args.dataset,
        source_id=args.source_id,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
