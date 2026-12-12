"""Experimental 3-frame residual CNN: train on curated HR/LR pairs, optional 2x inference.

This is a deliberately bounded research baseline, NOT a trained replacement for
FastVR, SeedVR2 or FlashVSR+. Synthetic-only weights require explicit inference
opt-in and cannot pass an independent real-video release gate by themselves.

Torch is an optional dependency, imported only by this module.
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from neural.video_pipeline import is_cut

from .dataset_forge import audit_existing, read_jsonl
from .media_contract import inspect_video, restore_audio
from .publish import publish_new
from .video_io import reader, writer


class TemporalRefiner(nn.Module):
    """Opt-in bounded residual correction conditioned on neighboring frames."""

    def __init__(self, channels=12, max_correction=0.10):
        super().__init__()
        self.max_correction = float(max_correction)
        self.features = nn.Sequential(
            nn.Conv3d(3, channels, (3, 3, 3), padding=1),
            nn.SiLU(),
            nn.Conv3d(channels, channels, (3, 3, 3), padding=1),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, samples):
        # samples [B,3,T=3,H,W], output [B,3,H,W] between 0 and 1.
        if samples.ndim != 5 or samples.shape[1:3] != (3, 3):
            raise ValueError("Expected B, RGB, 3 neighboring frames, H, W")
        mid = samples[:, :, 1]
        res = (
            torch.tanh(self.head(self.features(samples)[:, :, 1])) * self.max_correction
        )
        return torch.clamp(mid + res, 0, 1)


def _frames(path, *, max_frames=36):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot decode training video")
    frames = []
    try:
        for _ in range(max_frames):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 3:
        raise ValueError("Not enough decoded frames for temporal model")
    return frames


def _load_pair(root, pair):
    hr = _frames(root / pair["reference"])
    lr = _frames(root / pair["input"])
    if len(hr) != len(lr):
        raise ValueError("Training frames are not aligned")
    n = len(hr)
    if n < 3:
        raise ValueError("Too few frames")
    height, width = hr[0].shape[:2]
    if lr[0].shape[:2] != (height // 2, width // 2):
        raise ValueError("Scale ratio is not exactly 2")
    up = [cv2.resize(x, (width, height), interpolation=cv2.INTER_CUBIC) for x in lr[:n]]
    return np.stack(hr[:n]), np.stack(up)


def _tensor_patch(hr, up, rng, patch, device):
    n, height, width = hr.shape[:3]
    if min(height, width) < patch:
        raise ValueError("Patch larger than video")
    t = rng.randrange(1, n - 1)
    x = rng.randrange(width - patch + 1)
    y = rng.randrange(height - patch + 1)

    def window(idx):
        stack = np.stack(
            [
                up[max(0, min(n - 1, j)), y : y + patch, x : x + patch]
                for j in (idx - 1, idx, idx + 1)
            ],
            axis=0,
        )
        return (
            torch.from_numpy(np.ascontiguousarray(stack))
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )

    def target(idx):
        return (
            torch.from_numpy(
                np.ascontiguousarray(hr[idx, y : y + patch, x : x + patch])
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )

    return window(t), target(t), window(t - 1), target(t - 1)


def _loss(output, target, prev, prev_target, *, text_weight=1):
    # True consecutive-frame differences, not an absolute penalty on real motion.
    charbonnier = lambda e: torch.sqrt(e * e + 1.0e-6).mean()
    pixel = charbonnier(output - target)
    spatial = charbonnier(
        (output[:, :, :, 1:] - output[:, :, :, :-1])
        - (target[:, :, :, 1:] - target[:, :, :, :-1])
    ) + charbonnier(
        (output[:, :, 1:] - output[:, :, :-1]) - (target[:, :, 1:] - target[:, :, :-1])
    )
    temporal = charbonnier((output - prev) - (target - prev_target))
    # Protect from overcorrection/hallucinated texture via small residual penalty.
    return pixel + 0.10 * text_weight * spatial + 0.18 * temporal


def train(
    dataset,
    output,
    *,
    epochs=1,
    steps_per_epoch=8,
    patch=64,
    channels=12,
    learning_rate=3.0e-4,
    device="cpu",
    seed=111,
):
    if (
        not 1 <= epochs <= 200
        or not 1 <= steps_per_epoch <= 100000
        or not 16 <= patch <= 512
    ):
        raise ValueError("Training budget invalid")
    output = Path(output).absolute()
    report_path = output.with_suffix(".train.json")
    if any(p.exists() or p.is_symlink() for p in (output, report_path)):
        raise FileExistsError("Checkpoint or report already exists")
    root = Path(dataset).resolve()
    check = audit_existing(root, check_media=True)
    if not check["passed"]:
        raise ValueError("Dataset audit failed: " + str(check["errors"][:3]))
    pairs = [
        p for p in read_jsonl(root / "train_pairs.jsonl") if p.get("split") == "train"
    ]
    if not pairs:
        raise ValueError("No training pairs available")
    if any(
        p.get("origin") != "synthetic" and p.get("people_voice_reviewed") is not True
        for p in pairs
    ):
        raise ValueError("Missing rights/privacy review")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if torch_device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = TemporalRefiner(channels).to(torch_device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    cached_id = None
    cached = None
    for epoch in range(epochs):
        running = 0.0
        for step in range(steps_per_epoch):
            pair = rng.choice(pairs)
            if pair["id"] != cached_id:
                cached = _load_pair(root, pair)
                cached_id = pair["id"]
            a, b, c, d = _tensor_patch(*cached, rng, patch, torch_device)
            out = model(a)
            previous = model(c)
            weight = 1.35 if "onscreen_text" in pair.get("coverage_tags", []) else 1.0
            loss = _loss(out, b, previous, d, text_weight=weight)
            residual = (out - a[:, :, 1]).abs().mean()
            loss = loss + 0.05 * residual
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.detach().cpu())
        history.append(
            {
                "epoch": epoch + 1,
                "mean_training_loss": round(running / steps_per_epoch, 7),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    used_synthetic = all(p.get("origin") == "synthetic" for p in pairs)
    payload = {
        "state_dict": model.cpu().state_dict(),
        "channels": channels,
        "max_correction": 0.10,
        "training_history": history,
        "synthetic_only": used_synthetic,
        "training_samples": len(pairs),
        "independent_real_validation": False,
        "training_pipeline_version": 1,
    }
    report = {
        "checkpoint": str(output),
        "history": history,
        "trained_on_synthetic_only": used_synthetic,
        "independent_real_validation": False,
        "production_ready": False,
        "disclaimer": "Training loss is not evidence of better real-world video quality",
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        weights = Path(temp) / "weights.pt"
        summary = Path(temp) / "report.json"
        torch.save(payload, weights)
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        publish_new((summary, report_path), (weights, output))
    return report


def _predict_tiled(model, frames, *, device, tile=160, halo=8):
    h, w = frames[1].shape[:2]
    output = np.zeros((h, w, 3), dtype=np.uint8)
    with torch.inference_mode():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y2 = min(h, y + tile)
                x2 = min(w, x + tile)
                ya = max(0, y - halo)
                yb = min(h, y2 + halo)
                xa = max(0, x - halo)
                xb = min(w, x2 + halo)
                sample = np.stack([f[ya:yb, xa:xb] for f in frames])
                t = (
                    torch.from_numpy(np.ascontiguousarray(sample))
                    .permute(3, 0, 1, 2)
                    .unsqueeze(0)
                )
                t = t.to(device=device, dtype=torch.float32) / 255.0
                patch = model(t)[0].permute(1, 2, 0).cpu().numpy()
                patch = patch[(y - ya) : (y2 - ya), (x - xa) : (x2 - xa)]
                output[y:y2, x:x2] = np.clip(np.rint(patch * 255), 0, 255).astype(
                    "uint8"
                )
    return output


def infer(
    video, output, checkpoint, *, device="cpu", tile=160, allow_unvalidated=False
):
    """2x sliding-window inference with original audio and bounded tile memory."""
    src = Path(video).resolve()
    dst = Path(output).absolute()
    ckpt = Path(checkpoint).resolve()
    if not src.is_file() or dst.exists() or dst.is_symlink() or dst.suffix != ".mp4":
        raise ValueError("Input missing, output exists or output is not MP4")
    if tile < 32 or tile > 1024:
        raise ValueError("Invalid tile size")
    meta = inspect_video(src)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    if not allow_unvalidated and not payload.get("independent_real_validation"):
        raise ValueError(
            "Checkpoint lacks independent real-video validation; opt in explicitly"
        )
    model = (
        TemporalRefiner(payload["channels"], payload.get("max_correction", 0.10))
        .to(device)
        .eval()
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    w, h = meta.width * 2, meta.height * 2
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".refine-", dir=dst.parent) as tmp:
        intermediate = Path(tmp) / "video.mp4"
        with reader(src) as cap, writer(intermediate, w, h, meta.fps) as stream:

            def read_scaled():
                ok, frame = cap.read()
                if not ok:
                    return None
                return cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    (w, h),
                    interpolation=cv2.INTER_CUBIC,
                )

            cur = read_scaled()
            prev = cur
            n = 0
            while cur is not None:
                nxt = read_scaled()
                cut = nxt is None or is_cut(cur, nxt)
                window = [prev, cur, cur if cut else nxt]
                pred = _predict_tiled(model, window, device=device, tile=tile)
                stream.write(cv2.cvtColor(pred, cv2.COLOR_RGB2BGR).tobytes())
                n += 1
                prev, cur = (nxt if cut else cur), nxt
        final = Path(tmp) / "final.mp4"
        if meta.frames != n:
            raise RuntimeError("Source decode ended early")
        restore_audio(src, meta, intermediate, final)
        publish_new((final, dst))
    return {
        "output": str(dst),
        "frames": n,
        "width": w,
        "height": h,
        "validated_dimensions_and_count": True,
        "independent_quality_verified": False,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("train")
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--epochs", type=int, default=1)
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--patch", type=int, default=64)
    a.add_argument("--device", default="cpu")
    b = sub.add_parser("infer")
    b.add_argument("video", type=Path)
    b.add_argument("output", type=Path)
    b.add_argument("--checkpoint", required=True, type=Path)
    b.add_argument("--device", default="cpu")
    b.add_argument("--tile", type=int, default=160)
    b.add_argument("--allow-unvalidated", action="store_true")
    args = p.parse_args(argv)
    if args.command == "train":
        result = train(
            args.dataset,
            args.output,
            epochs=args.epochs,
            steps_per_epoch=args.steps,
            patch=args.patch,
            device=args.device,
        )
    else:
        result = infer(
            args.video,
            args.output,
            args.checkpoint,
            device=args.device,
            tile=args.tile,
            allow_unvalidated=args.allow_unvalidated,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
