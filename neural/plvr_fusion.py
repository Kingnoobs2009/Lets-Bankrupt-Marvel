"""Experimental PLVR: robust fusion of already aligned observations.

This is not a super-resolution or alignment engine. Weights must encode
visibility and match quality. Repeated observations must be deduplicated
upstream; support counts are not calibrated probabilities of authenticity.
"""
import numpy as np


def fuse_aligned(observations, weights, fallback, *, threshold=0.08):
    """Fuse N x H x W x C observations in [0,1] with N x H x W weights.

    Return the estimate, support, disagreement, strongest source index and
    effective sample count. Work on small spatial tiles for large video.
    """
    x = np.asarray(observations, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    ref = np.asarray(fallback, dtype=np.float32)
    if x.ndim != 4 or not 1 <= x.shape[0] <= 20 or min(x.shape[1:]) < 1:
        raise ValueError('expected 1 to 20 aligned HWC observations')
    if w.shape != x.shape[:3] or ref.shape != x.shape[1:]:
        raise ValueError('incompatible weight or fallback shape')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('threshold must be positive and finite')
    if not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
        raise ValueError('weights must be finite and in [0,1]')
    if not np.isfinite(ref).all() or np.any((ref < 0) | (ref > 1)):
        raise ValueError('fallback must be finite and in [0,1]')
    valid = np.isfinite(x).all(axis=-1) & ((x >= 0) & (x <= 1)).all(axis=-1)
    w = np.where(valid, w, 0)
    x = np.where(valid[..., None], x, 0)
    # Weighted median per channel, followed by one shared robust RGB weight.
    order = np.argsort(x, axis=0, kind='stable')
    sx = np.take_along_axis(x, order, axis=0)
    sw = np.take_along_axis(np.broadcast_to(w[..., None], x.shape), order, axis=0)
    total = w.sum(axis=0)
    midpoint = (np.cumsum(sw, axis=0) >= total[None, ..., None] * .5).argmax(axis=0)
    median = np.take_along_axis(sx, midpoint[None], axis=0)[0]
    residual = np.max(np.abs(x - median), axis=-1)
    robust = w * np.minimum(1, threshold / np.maximum(residual, 1e-8))
    denom = robust.sum(axis=0)
    good = denom > 0
    normalized = robust / np.where(good, denom, 1)
    estimate = np.sum(x * normalized[..., None], axis=0)
    estimate = np.where(good[..., None], estimate, ref)
    variance = np.sum(w * np.mean((x-estimate)**2, axis=-1), axis=0) / np.where(total > 0,total,1)
    effective = np.where(good, 1 / np.where(good, np.sum(normalized**2, axis=0), 1), 0)
    return {'image': estimate, 'support': (w > 0).sum(axis=0),
            'disagreement': np.sqrt(variance), 'source_index': np.where(good, robust.argmax(axis=0), -1),
            'effective_samples': effective, 'fallback_mask': ~good}
