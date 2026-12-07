"""Select a motion PSF from observed LR frames using held-out phase prediction."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.directional_psf_pilot import PHASES, psnr, scene
from neural.directional_psf import MotionPSF, Observation, reconstruct


CANDIDATES = (MotionPSF(0, 0),) + tuple(
    MotionPSF(length, angle)
    for length in (1.8, 3.2, 4.)
    for angle in (0, 30, 60, 90, 120, 150)
)


def select(observations, anchor):
    """Leave the last LR phase out during reconstruction and predict it."""
    shape = observations[0].shape
    best = None
    for candidate in CANDIDATES:
        training = [(Observation(shape, phase, candidate), data)
                    for phase, data in zip(PHASES[:-1], observations[:-1])]
        estimate = reconstruct(training, anchor)
        prediction = Observation(shape, PHASES[-1], candidate).forward(estimate)
        residual = prediction[4:-4, 4:-4] - observations[-1][4:-4, 4:-4]
        score = float(np.mean(residual * residual))
        if best is None or score < best[0]:
            best = (score, candidate)
    return best


def run():
    rng = np.random.default_rng(20261203)
    # These source images are separate from the six scenes of the known-PSF pilot.
    cases = tuple((seed, length, angle)
                  for seed, length, angle in zip(range(212, 224),
                                                  (1.8, 3.2, 4.) * 4,
                                                  (0, 30, 60, 90, 120, 150) * 2))
    rows = []
    for seed, length, angle in cases:
        truth = scene(seed)
        shape = (truth.shape[0] // 2, truth.shape[1] // 2)
        actual = MotionPSF(length, angle)
        observations = []
        for phase in PHASES:
            data = Observation(shape, phase, actual).forward(truth)
            observations.append(np.rint(np.clip(data + rng.normal(0, .003, shape), 0, 1) * 255) / 255)
        anchor = np.clip(zoom(observations[0], 2, order=3)[:truth.shape[0], :truth.shape[1]], 0, 1)
        holdout_mse, choice = select(observations, anchor)
        scores = {}
        for label, psf in (("baseline", MotionPSF(0, 0)), ("selected", choice), ("oracle", actual)):
            operators = [(Observation(shape, phase, psf), data)
                         for phase, data in zip(PHASES, observations)]
            scores[label] = psnr(truth, reconstruct(operators, anchor))
        rows.append(dict(seed=seed, actual_length=length, actual_angle=angle,
                         selected_length=choice.length, selected_angle=choice.angle,
                         holdout_mse=holdout_mse, **scores))
        print(f"scene {seed}: selected {choice.length:g}/{choice.angle:g}, "
              f"delta {scores['selected'] - scores['baseline']:+.3f} dB", flush=True)
    no_blur_controls = []
    for seed in range(312, 318):
        truth = scene(seed)
        shape = (truth.shape[0] // 2, truth.shape[1] // 2)
        observations = []
        for phase in PHASES:
            data = Observation(shape, phase, MotionPSF(0, 0)).forward(truth)
            observations.append(np.rint(np.clip(data + rng.normal(0, .003, shape), 0, 1) * 255) / 255)
        anchor = np.clip(zoom(observations[0], 2, order=3)[:truth.shape[0], :truth.shape[1]], 0, 1)
        _, selected = select(observations, anchor)
        no_blur_controls.append(dict(seed=seed, selected_length=selected.length,
                                     selected_angle=selected.angle))
    report = {"scope": "blind parameter selection on synthetic independent scenes; LR phase withheld per scene; no real-video calibration",
              "scenes": len(rows),
              "means": {key: float(np.mean([row[key] for row in rows])) for key in ("baseline", "selected", "oracle")},
              "wins_selected_vs_baseline": sum(row["selected"] > row["baseline"] for row in rows),
              "false_psf_on_no_blur": sum(row["selected_length"] > 0 for row in no_blur_controls),
              "no_blur_controls": no_blur_controls,
              "rows": rows}
    target = Path(__file__).resolve().parents[1] / "reports" / "psf-blind-select.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    run()
