"""Measure known-phase recovery and repeated-frame controls on synthetic patterns."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cinemarestore.runtime import write_json_exclusive
from neural.phase_inverse import adjoint, observe, reconstruct


def controls():
    rng = np.random.default_rng(5501)
    y, x = np.mgrid[:192, :192]
    phases = [(0, 0), (0, 1), (1, 0), (1, 1)]
    rows = []
    a = rng.normal(size=(192, 192))
    b = rng.normal(size=(96, 96))
    residual = np.sum(observe(a, (1, 0)) * b) - np.sum(a * adjoint(b, (1, 0)))
    if not abs(residual) < 1e-8:
        raise AssertionError("Known-phase observation failed the adjoint check")
    for i in range(8):
        kx, ky = 54 + 3 * i, 7 + 2 * i
        phi = rng.uniform(0, 2 * np.pi)
        high = np.sin(2 * np.pi * (kx * x + ky * y) / 192 + phi)
        low = np.cos(2 * np.pi * (12 * x + 9 * y) / 192 + phi)
        gt = (0.5 + 0.22 * high + 0.12 * low).astype(np.float32)
        obs = [
            (observe(gt, p) + rng.normal(0, 0.001, (96, 96))).astype(np.float32)
            for p in phases
        ]
        bic = np.clip(
            cv2.resize(obs[0], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 0, 1
        )
        rec = reconstruct(obs, phases)
        dup = reconstruct([obs[0]] * 4, [(0, 0)] * 4)
        if not np.allclose(bic, dup):
            raise AssertionError("Repeated frames must fall back to bicubic")
        for name, p in (
            ("bicubic", bic),
            ("repeat_control", dup),
            ("known_phase_inverse", rec),
        ):
            err = float(np.mean((gt - p) ** 2))
            amp = float(2 * np.mean((p - 0.5) * high))
            rows.append(
                {
                    "pattern": i,
                    "cycles_per_hr_px": float(np.hypot(kx, ky) / 192),
                    "method": name,
                    "psnr": float(-10 * np.log10(err)),
                    "amplitude": amp,
                    "amplitude_error": abs(0.22 - amp),
                }
            )
    summary = {
        method: {
            key: float(np.mean([r[key] for r in rows if r["method"] == method]))
            for key in ("psnr", "amplitude_error")
        }
        for method in ("bicubic", "repeat_control", "known_phase_inverse")
    }
    return {
        "scope": "known phase box-PSF idealized synthetic test; not blind H264 or natural video",
        "controls": {"adjoint_identity": "PASS", "duplicate_no_diversity": "PASS"},
        "rows": rows,
        "summary": summary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="directory for a new phase_control.json"
    )
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    report = controls()
    write_json_exclusive(args.output / "phase_control.json", report)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
