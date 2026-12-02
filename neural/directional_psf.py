"""Experimental 2x observation operator with an explicitly adjoint motion PSF.

Periodic boundaries make the convolution transpose exact. They are a controlled
model assumption; real footage needs edge masks and a calibrated sensor model.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class MotionPSF:
    length: float
    angle: float
    samples: int = 17

    def __post_init__(self):
        if not (0 <= self.length <= 8) or self.samples < 1:
            raise ValueError("invalid PSF support")

    def taps(self):
        """Bilinearly deposit a uniformly exposed line onto the HR grid."""
        theta = np.deg2rad(self.angle)
        taps = {}
        for t in np.linspace(-self.length / 2, self.length / 2, self.samples):
            x, y = t * np.cos(theta), t * np.sin(theta)
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            for dx in (0, 1):
                for dy in (0, 1):
                    weight = (1 - abs(x - x0 - dx)) * (1 - abs(y - y0 - dy))
                    key = (y0 + dy, x0 + dx)
                    taps[key] = taps.get(key, 0.0) + weight / self.samples
        return tuple((dy, dx, weight) for (dy, dx), weight in taps.items() if weight > 0)


class Observation:
    """Linear LR sampling after the directional HR exposure."""

    def __init__(self, lr_shape, phase, psf):
        h, w = lr_shape
        if h < 2 or w < 2 or len(phase) != 2:
            raise ValueError("invalid observation dimensions")
        self.lr_shape, self.hr_shape = (h, w), (2 * h, 2 * w)
        self.taps = psf.taps()
        yy, xx = np.indices((h, w))
        x = np.clip(2 * (xx + phase[0]) + .5, 0, 2 * w - 1.0001).ravel()
        y = np.clip(2 * (yy + phase[1]) + .5, 0, 2 * h - 1.0001).ravel()
        x0, y0 = x.astype(int), y.astype(int)
        a, b = x - x0, y - y0
        indices = np.stack((y0 * 2 * w + x0, y0 * 2 * w + x0 + 1,
                            (y0 + 1) * 2 * w + x0, (y0 + 1) * 2 * w + x0 + 1), axis=1)
        weights = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), axis=1)
        self.sampling = csr_matrix((weights.ravel(), indices.ravel(),
                                    np.arange(0, 4 * (h * w + 1), 4)),
                                   shape=(h * w, 4 * h * w))

    def blur(self, image, transpose=False):
        result = np.zeros(self.hr_shape, dtype=np.float64)
        for dy, dx, weight in self.taps:
            sign = -1 if transpose else 1
            result += weight * np.roll(image, (sign * dy, sign * dx), axis=(0, 1))
        return result

    def forward(self, image):
        return (self.sampling @ self.blur(image).ravel()).reshape(self.lr_shape)

    def adjoint(self, image):
        sampled = (self.sampling.T @ image.ravel()).reshape(self.hr_shape)
        return self.blur(sampled, transpose=True)


def reconstruct(observations, anchor, iterations=12, step=.6, prior=.04):
    """Conservative projected gradient descent on observed residuals."""
    estimate = np.asarray(anchor, dtype=np.float64).copy()
    denominator = sum(op.adjoint(np.ones_like(lr)) for op, lr in observations)
    for _ in range(iterations):
        residual = sum(op.adjoint(lr - op.forward(estimate)) for op, lr in observations)
        estimate += step * (residual / (denominator + .15) - prior * (estimate - anchor))
        estimate = np.clip(estimate, 0, 1)
    return estimate
