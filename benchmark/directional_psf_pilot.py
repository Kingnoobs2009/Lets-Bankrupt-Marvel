"""Deterministic synthetic test of directional PSF and its exact adjoint."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.directional_psf import MotionPSF, Observation, reconstruct


PHASES = ((0, 0), (.5, 0), (0, .5), (.5, .5))


def scene(seed, shape=(96, 128)):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape)
    texture = gaussian_filter(rng.normal(size=shape), .8)
    image = (.5 + .13 * np.sin(.45 * xx + .18 * yy)
             + .12 * np.cos(.36 * yy - .22 * xx)
             + .13 * (xx > shape[1] // 2) + .09 * (yy > shape[0] // 3)
             + .12 * texture)
    return np.clip(image, .02, .98)


def psnr(reference, estimate):
    # Crop the synthetic periodic seam and the sampling boundary.
    error = reference[8:-8, 8:-8] - estimate[8:-8, 8:-8]
    return float(-10 * np.log10(np.mean(error * error)))


def run():
    rng = np.random.default_rng(20261202)
    cases = ((112, 3.2, 0), (113, 3.2, 45), (114, 3.2, 90), (115, 3.2, 135),
             (116, 1.8, 25), (117, 4.0, 72))
    rows = []
    for seed, length, angle in cases:
        truth = scene(seed)
        h, w = truth.shape[0] // 2, truth.shape[1] // 2
        actual = MotionPSF(length, angle)
        observations = []
        for phase in PHASES:
            operator = Observation((h, w), phase, actual)
            observed = operator.forward(truth)
            observed = np.rint(np.clip(observed + rng.normal(0, .003, observed.shape), 0, 1) * 255) / 255
            observations.append(observed)
        anchor = np.clip(zoom(observations[0], 2, order=3)[:2*h, :2*w], 0, 1)
        scores = {"anchor": psnr(truth, anchor)}
        for label, proposed in (("zero_blur", MotionPSF(0, 0)),
                                ("wrong_direction", MotionPSF(length, angle + 90)),
                                ("known_direction", actual)):
            ops = [(Observation((h, w), phase, proposed), observed)
                   for phase, observed in zip(PHASES, observations)]
            result = reconstruct(ops, anchor)
            scores[label] = psnr(truth, result)
        rows.append(dict(seed=seed, length=length, angle=angle, **scores))

    check = Observation((48, 64), (.25, -.25), MotionPSF(3.2, 37))
    x = rng.normal(size=check.hr_shape)
    y = rng.normal(size=check.lr_shape)
    lhs, rhs = np.vdot(check.forward(x), y), np.vdot(x, check.adjoint(y))
    adjoint_error = float(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12))
    assert adjoint_error < 1e-12, adjoint_error
    assert abs(sum(weight for _, _, weight in MotionPSF(3.2, 37).taps()) - 1) < 1e-12
    summary = {"scope": "synthetic known-PSF upper bound; no real Doomsday frames or natural 720p claim",
               "adjoint_relative_error": adjoint_error,
               "scenes": len(rows),
               "means": {key: float(np.mean([row[key] for row in rows]))
                         for key in ("anchor", "zero_blur", "wrong_direction", "known_direction")},
               "rows": rows}
    target = Path(__file__).resolve().parents[1] / "reports" / "directional-psf-pilot.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    run()
