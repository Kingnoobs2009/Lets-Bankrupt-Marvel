"""Small shot-local, luminance-only 2x residual model. Requires optional PyTorch."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL_ID = "refiner-x2"
HALO = 6


class DetailRefiner(nn.Module):
    """Predict the four subpixels from local contrast and gated temporal differences."""

    def __init__(self, version=1):
        super().__init__()
        if version not in (1, 2):
            raise ValueError("Unsupported refiner version")
        self.version = version
        # Bias-free convolutions preserve a constant, stationary picture.
        self.layers = nn.Sequential(
            nn.Conv2d(5 if version == 2 else 3, 24, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(24, 4, 3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.layers[-2].weight)

    def forward(self, y):
        """B x 3 x H x W consecutive normalized luma -> bounded 2x correction."""
        mid = y[:, 1:2]
        detail = mid - F.avg_pool2d(mid, 3, 1, 1, count_include_pad=False)
        delta = y[:, ::2] - mid
        # Reject displaced edges rather than propagating an unaligned neighbor.
        neighbors = delta / (1.0 + (delta * 32).square())
        features = torch.cat((detail * 16, neighbors * 32), dim=1)
        if self.version == 2:
            # Gradients expose edge orientation even when local curvature is low.
            padded = F.pad(mid, (1, 1, 1, 1), mode="replicate")
            dx = padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]
            dy = padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]
            features = torch.cat((features, dx * 6, dy * 6), dim=1)
        return 0.1 * torch.tanh(self.layers(features))


def _detail_correction(delta, center):
    """Limit slow brightness changes while retaining subpixel detail.

    Work on the enlarged tile, including the halo. A 2x2 subpixel block maps
    back to one observed pixel. Remove the low-frequency correction
    that would change this observation and suppress corrections in flat areas.
    """
    height, width = center.shape
    shape = (width * 2, height * 2)
    mean = cv2.blur(center, (3, 3))
    variance = np.maximum(0, cv2.blur(center * center, (3, 3)) - mean * mean)
    # Half strength at local RMS contrast of four 8-bit luma levels.
    confidence = cv2.resize(
        variance / (variance + 16), shape, interpolation=cv2.INTER_LINEAR
    )
    low = cv2.resize(delta, (width, height), interpolation=cv2.INTER_AREA)
    smooth = cv2.resize(low, shape, interpolation=cv2.INTER_CUBIC)
    return np.clip((delta - smooth) * confidence, -0.1, 0.1)


class RefinerBackend:
    """Load a locally trained checkpoint and its matching training receipt."""

    def __init__(
        self,
        path,
        *,
        tile=128,
        halo=None,
        device="cpu",
        precision="fp32",
        detail_only=False,
    ):
        self.detail_only = detail_only
        # The network uses five input pixels of context. Interpolating the
        # subpixel averages can reach two additional pixels on either side.
        minimum = 7 if detail_only else HALO
        halo = minimum if halo is None else halo
        if type(tile) is not int or (tile != 0 and not 8 <= tile <= 2048):
            raise ValueError("refiner tile must be 0 (full frame) or 8..2048")
        if type(halo) is not int or not minimum <= halo <= 128:
            raise ValueError(f"refiner halo must be {minimum}..128")
        if device not in ("cpu", "cuda") or precision != "fp32":
            raise ValueError("refiner supports FP32 on cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        path = Path(path)
        receipt = json.loads(
            path.with_suffix(".train.json").read_text(encoding="utf-8")
        )
        if path.stat().st_size > 2_000_000:
            raise ValueError("oversized refiner checkpoint")
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        if (
            not isinstance(receipt, dict)
            or receipt.get("checkpoint_sha256") != self.digest
        ):
            raise ValueError(
                "refiner checkpoint SHA256 does not match training receipt"
            )
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("model_id") != MODEL_ID
            or payload.get("version") not in (1, 2)
            or not isinstance(payload.get("state_dict"), dict)
        ):
            raise ValueError("unsupported refiner checkpoint")
        if detail_only and payload["version"] != 2:
            raise ValueError("refiner-detail-x2 requires version 2 weights")
        self.model = DetailRefiner(payload["version"])
        self.model.load_state_dict(payload["state_dict"], strict=True)
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("nonfinite refiner parameters")
        self.model.eval().requires_grad_(False).to(device)
        self.device, self.tile, self.halo = device, tile, halo

    def metadata(self):
        return {
            "model_id": MODEL_ID,
            "inference_method": "refiner-detail-x2" if self.detail_only else MODEL_ID,
            "sha256": self.digest,
            "version": self.model.version,
            "rounding": "single" if self.model.version == 2 else "legacy",
            "device": self.device,
            "torch_version": str(torch.__version__),
            "precision": "fp32",
            "tile": self.tile,
            "halo": self.halo,
            "temporal_model": True,
            "experimental": True,
            "independent_real_validation": False,
            "max_luma_correction": 0.1,
            "quality_status": "Opt-in research checkpoint. No production approval.",
        }

    def reset(self):
        """All temporal context is supplied in the window. No state persists."""

    @torch.inference_mode()
    def enhance_window(self, frames, anchor):
        if (
            frames.ndim != 4
            or frames.dtype != np.uint8
            or frames.shape[-1] != 3
            or not 1 <= len(frames) <= 3
            or not 0 <= anchor < len(frames)
        ):
            raise ValueError("Expected 1..3 uint8 RGB frames and a valid anchor")
        height, width = frames.shape[1:3]
        center = frames[anchor]
        # Keep a zero correction pixel-identical to the project's bicubic path.
        base = cv2.resize(
            center.astype(np.float32) / 255,
            (2 * width, 2 * height),
            interpolation=cv2.INTER_CUBIC,
        )
        # Version 1 was fitted against a quantized base. Preserve its behavior.
        # Version 2 combines the fractional RGB signal and residual before rounding.
        base = np.clip(base, 0, 1) * 255
        if self.model.version == 1:
            np.rint(base, out=base)
        indices = max(0, anchor - 1), anchor, min(len(frames) - 1, anchor + 1)
        if self.detail_only:
            # Keep sub-code-level changes in RGB through the network.
            luma = np.stack(
                [
                    cv2.cvtColor(frames[i].astype(np.float32), cv2.COLOR_RGB2GRAY)
                    for i in indices
                ]
            )
        else:
            luma = np.stack(
                [cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY) for i in indices]
            )
        step = self.tile or max(height, width)
        for y in range(0, height, step):
            for x in range(0, width, step):
                a, b = max(0, y - self.halo), max(0, x - self.halo)
                ey, ex = min(height, y + step), min(width, x + step)
                tile = luma[:, a : ey + self.halo, b : ex + self.halo]
                sample = (
                    torch.from_numpy(tile[None]).to(self.device, torch.float32) / 255
                )
                delta = self.model(sample)[0, 0].cpu().numpy()
                if self.detail_only:
                    delta = _detail_correction(delta, tile[1])
                delta = delta[2 * (y - a) : 2 * (ey - a), 2 * (x - b) : 2 * (ex - b)]
                if not np.isfinite(delta).all():
                    raise ValueError("nonfinite model output")
                region = base[2 * y : 2 * ey, 2 * x : 2 * ex]
                region[:] = np.clip(np.rint(region + 255 * delta[..., None]), 0, 255)
        return base.astype(np.uint8)
