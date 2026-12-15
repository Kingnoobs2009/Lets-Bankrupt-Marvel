"""Resumable training for the experimental 2x temporal detail refiner."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch

from neural.refiner import MODEL_ID, DetailRefiner
from neural.video_pipeline import is_cut

from .dataset_forge import audit_existing, read_jsonl
from .dataset_train import _frames
from .publish import publish_new


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _add_texture(hr, rng):
    """Synthesize moving, multi-scale texture with variable contrast and focus."""
    size = hr.shape[-1]
    side = size + 12
    generator = np.random.default_rng(rng.getrandbits(64))
    field = np.zeros((side, side), np.float32)
    # A sum of octaves covers gentle gradients through nearly pixel-scale detail.
    slope = rng.uniform(-0.15, 0.8)
    for divisor in (1, 2, 4, 8, 16):
        n = max(3, side // divisor)
        noise = generator.standard_normal((n, n), dtype=np.float32)
        field += (
            cv2.resize(noise, (side, side), interpolation=cv2.INTER_CUBIC)
            * divisor**slope
        )
    field *= rng.uniform(4.0, 60.0) / max(float(field.std()), 1e-6)
    if rng.random() < 0.35:
        field = np.tanh(field / rng.uniform(2, 12)) * rng.uniform(12, 72)
    dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
    gain = rng.uniform(0.25, 1.1)
    sigma = rng.uniform(0.45, 1.7)
    result = []
    for i, frame in enumerate(hr):
        x, y = 6 + dx * i, 6 + dy * i
        mixed = (
            (frame.astype(np.float32) - 128) * gain
            + 128
            + field[y : y + size, x : x + size]
        )
        smooth = cv2.GaussianBlur(mixed, (0, 0), sigma)
        result.append(np.clip(np.rint(smooth), 0, 255).astype(np.uint8))
    return np.stack(result)


class PatchSampler:
    """Cache decoded luma clips under a byte budget. Sample aligned LR crops."""

    def __init__(self, root, patch, cache_mib=512, texture=False):
        self.texture = texture
        self.root, self.patch = root, patch
        self.cache = OrderedDict()
        self.limit = cache_mib * 1024**2
        self.used = 0

    def _load(self, row):
        key = row["id"]
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]

        def luma(rgb):
            return np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in rgb])

        lr = _frames(self.root / row["input"])
        cuts = {i for i in range(1, len(lr)) if is_cut(lr[i - 1], lr[i])}
        if row.get("origin") == "synthetic" and row.get("scenario") == "shot_cut":
            cuts.add(row["pair_validation"]["frames"] // 2)
        low = luma(lr)
        hr = luma(_frames(self.root / row["reference"]))
        n, h, w = low.shape
        if hr.shape != (n, 2 * h, 2 * w) or min(h, w) < self.patch:
            raise ValueError(f"Unaligned or undersized clip: {key}")
        # The two center frames are always from one shot. Duplicate missing context.
        windows = [
            (i if i in cuts else i - 1, i, i + 1, i + 1 if i + 2 in cuts else i + 2)
            for i in range(1, n - 2)
            if i + 1 not in cuts
        ]
        if not windows:
            raise ValueError(f"No consecutive training window in {key}")
        size = low.nbytes + hr.nbytes
        while self.cache and self.used + size > self.limit:
            _, (old, ref, _) = self.cache.popitem(last=False)
            self.used -= old.nbytes + ref.nbytes
        if size <= self.limit:
            self.cache[key] = (low, hr, windows)
            self.used += size
        return low, hr, windows

    def batch(self, rows, rng, device):
        # Mix the forged H.264 observation with fresh clean 2x area observations.
        # Rotate and flip both sides, preserving the subpixel sampling grid.
        inputs, residuals = [], []
        size = self.patch
        for row in rows:
            low, high, windows = self._load(row)
            window = rng.choice(windows)
            y = rng.randrange(low.shape[1] - size + 1)
            x = rng.randrange(low.shape[2] - size + 1)
            hr = high[list(window), 2 * y : 2 * (y + size), 2 * x : 2 * (x + size)]
            augment = self.texture and rng.random() < 0.70
            if augment:
                hr = _add_texture(hr, rng)
            if augment or rng.random() < 0.5:
                lr = np.stack(
                    [
                        cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
                        for f in hr
                    ]
                )
            else:
                lr = low[list(window), y : y + size, x : x + size]
            if rng.randrange(2):
                lr, hr = lr[:, :, ::-1], hr[:, :, ::-1]
            k = rng.randrange(4)
            lr, hr = np.rot90(lr, k, (1, 2)), np.rot90(hr, k, (1, 2))
            if rng.randrange(2):
                lr, hr = lr[::-1], hr[::-1]
            for t in (1, 2):
                up = cv2.resize(
                    lr[t], (2 * size, 2 * size), interpolation=cv2.INTER_CUBIC
                )
                inputs.append(lr[t - 1 : t + 2])
                residuals.append(hr[t].astype(np.float32) - up)
        a = torch.from_numpy(np.stack(inputs)).to(device, torch.float32) / 255
        b = torch.from_numpy(np.stack(residuals)).to(device)[:, None] / 255
        return a, b


def _errors(model, batch):
    x, target = batch
    # Ignore crop boundaries where the model sees padding instead of scene context.
    e = (model(x) - target)[:, :, 10:-10, 10:-10]
    return e, e[1::2] - e[::2]


@torch.inference_mode()
def _diagnostic(model, batches, device="cpu"):
    squared = temporal = 0.0
    for x, y in batches:
        err, change = _errors(model, (x.to(device), y.to(device)))
        squared += err.square().mean().item()
        temporal += change.abs().mean().item()
    return {
        "patch_psnr_db": round(-10 * math.log10(max(squared / len(batches), 1e-12)), 6),
        "patch_temporal_mae": round(temporal / len(batches), 8),
    }


def _save_epoch(path, state):
    # Never destroy the previous completed epoch if serialization is interrupted.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "resume.pt"
        torch.save(state, staged)
        os.replace(staged, path)


@contextmanager
def _exclusive_training(output):
    """Advisory lock, released by the OS even if a process crashes mid-epoch."""
    output.parent.mkdir(exist_ok=True, parents=True)
    lock = output.with_name("." + output.name + ".lock")
    if lock.is_symlink():
        raise ValueError("Training lock cannot be a symbolic link")
    # Keep one stable inode for all waiters. An empty lock file is not a running job.
    with lock.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot reserve {output.name} for training") from exc
        yield


def train(
    dataset,
    output,
    *,
    epochs=20,
    steps=200,
    batch_size=4,
    patch=24,
    seed=111,
    lr=0.001,
    dev_count=1,
    device="cpu",
    resume=False,
    texture=False,
):
    """Select by fixed development crops from training groups, never test footage."""
    root = Path(dataset).resolve()
    output = Path(output).absolute()
    report_path = output.with_suffix(".train.json")
    state_path = output.with_suffix(".resume.pt")
    if output.suffix != ".pt" or output.name.endswith(".resume.pt"):
        raise ValueError("Choose a .pt output")
    if any(p.exists() or p.is_symlink() for p in (output, report_path)):
        raise FileExistsError("Choose a new model and report name")
    if (state_path.exists() or state_path.is_symlink()) and not resume:
        raise FileExistsError("Progress exists. Use --resume or a new output name")
    if state_path.is_symlink() or (resume and not state_path.is_file()):
        raise ValueError("Expected a regular local resume checkpoint")
    if not (
        1 <= epochs <= 500
        and 1 <= steps <= 100000
        and 1 <= batch_size <= 32
        and 16 <= patch <= 128
        and 0 < lr <= 0.01
        and 1 <= dev_count <= 64
    ):
        raise ValueError("Invalid training budget or development set size")
    if device not in ("cpu", "cuda") or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Requested training device unavailable")
    manifest = root / "train_pairs.jsonl"
    config = {
        "model_id": MODEL_ID,
        "version": 2 if texture else 1,
        "steps": steps,
        "patch": patch,
        "batch_size": batch_size,
        "seed": seed,
        "lr": lr,
        "dev_count": dev_count,
        "device": device,
        "manifest_sha256": _digest(manifest),
    }
    check = audit_existing(root, check_media=True)
    if not check["passed"]:
        raise ValueError("Dataset audit failed: " + str(check["errors"][:3]))
    rows = [r for r in read_jsonl(manifest) if r.get("split") == "train"]
    if len(rows) <= dev_count:
        raise ValueError("Need more training clips than development clips")
    if any(
        r["origin"] != "synthetic" and r.get("people_voice_reviewed") is not True
        for r in rows
    ):
        raise ValueError("Missing review for real training footage")
    train_rows, dev_rows = rows[:-dev_count], rows[-dev_count:]
    for key in ("group_id", "source_id", "input_sha256", "reference_sha256"):
        if {r.get(key) or r["source_id"] for r in train_rows} & {
            r.get(key) or r["source_id"] for r in dev_rows
        }:
            raise ValueError("Training/development overlap: " + key)
    if _digest(manifest) != config["manifest_sha256"]:
        raise ValueError("Training manifest changed during audit")

    with _exclusive_training(output):
        # A concurrent trainer might have finished while the audit ran.
        if any(p.exists() or p.is_symlink() for p in (output, report_path)):
            raise FileExistsError("Model or report appeared during audit")
        if state_path.is_symlink() or state_path.exists() != resume:
            raise FileExistsError("Recovery file changed during audit")
        return _fit(root, output, config, train_rows, dev_rows, epochs, resume)


def _fit(root, output, config, train_rows, dev_rows, epochs, resume):
    seed, device = config["seed"], config["device"]
    patch, lr = config["patch"], config["lr"]
    steps, batch_size = config["steps"], config["batch_size"]
    texture = config["version"] == 2
    state_path = output.with_suffix(".resume.pt")
    report_path = output.with_suffix(".train.json")
    rows = train_rows + dev_rows
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = DetailRefiner(config["version"])
    sampler = PatchSampler(root, patch, texture=texture)
    rng = random.Random(seed + 1)
    dev = [sampler.batch([r] * 4, rng, "cpu") for r in dev_rows for _ in range(3)]
    baseline = _diagnostic(model, dev)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history, best, best_score, selected = [], None, -math.inf, 0
    if resume:
        old = torch.load(state_path, weights_only=True, map_location="cpu")
        if old["config"] != config or old["baseline"] != baseline:
            raise ValueError(
                "Resume requires matching data, model and training settings"
            )
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        history, best = old["history"], old["best"]
        selected, best_score = old["selected"], old["best_score"]
        if epochs < len(history):
            raise ValueError("Requested epochs precede the saved progress")
    for epoch in range(len(history), epochs):
        rng = random.Random(seed + 1000 + epoch)
        model.train()
        total = 0.0
        for _ in range(steps):
            batch = sampler.batch(rng.choices(train_rows, k=batch_size), rng, device)
            error, change = _errors(model, batch)
            loss = (
                error.abs().mean()
                + 6 * error.square().mean()
                + 0.2 * change.abs().mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item()
        model.eval()
        score = _diagnostic(model, dev, device)
        if not math.isfinite(total) or not all(
            math.isfinite(x) for x in score.values()
        ):
            raise RuntimeError("Training produced nonfinite values")
        history.append(
            dict(epoch=epoch + 1, mean_loss=round(total / steps, 8), **score)
        )
        if score["patch_psnr_db"] > best_score:
            best_score, selected = score["patch_psnr_db"], epoch + 1
            best = copy.deepcopy(model.state_dict())
        _save_epoch(
            state_path,
            {
                "config": config,
                "baseline": baseline,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best": best,
                "history": history,
                "selected": selected,
                "best_score": best_score,
            },
        )
        print(json.dumps(history[-1]), flush=True)
    report = {
        "config": config,
        "history": history,
        "selected_epoch": selected,
        "bicubic_dev": baseline,
        "training_pairs": len(train_rows),
        "development_pairs": len(dev_rows),
        "dataset_group_sha256": sorted(
            {
                hashlib.sha256(
                    (r.get("group_id") or r["source_id"]).encode()
                ).hexdigest()
                for r in rows
            }
        ),
        "synthetic_only": all(r["origin"] == "synthetic" for r in rows),
        "independent_real_validation": False,
        "production_ready": False,
        "torch_version": str(torch.__version__),
        "opencv_version": cv2.__version__,
        "selection": "Highest luma PSNR on fixed mixed crops from the last dev_count train rows. Diagnostic only.",
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        weights, summary = Path(tmp) / "weights.pt", Path(tmp) / "summary.json"
        torch.save(
            {
                "model_id": MODEL_ID,
                "version": config["version"],
                "state_dict": {k: v.cpu() for k, v in best.items()},
            },
            weights,
        )
        report["checkpoint_sha256"] = _digest(weights)
        summary.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        publish_new((summary, report_path), (weights, output))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--patch", type=int, default=24)
    p.add_argument("--dev-count", type=int, default=1)
    p.add_argument("--seed", type=int, default=111)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--texture",
        action="store_true",
        help="Train v2 with directional gradients and multi-scale procedural texture",
    )
    args = p.parse_args(argv)
    result = train(**vars(args))
    print(
        json.dumps(
            {
                "selected_epoch": result["selected_epoch"],
                "checkpoint_sha256": result["checkpoint_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
