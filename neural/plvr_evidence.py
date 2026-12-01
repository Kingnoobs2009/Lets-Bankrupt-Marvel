"""Shot-local evidence selection and tiled fusion for the PLVR research path.

Only exact decoded-frame duplicates are removed; similar observations are
not necessarily independent. Registration and confidence are external.
"""
import hashlib
import operator
import numpy as np
from neural.plvr_fusion import fuse_aligned


def select_frames(frames, timestamps, shot_ids, anchor, *, limit=20, radius_seconds=None):
    """Return immutable frame references; do not modify the decoded input.

    Candidates are ordered by distance in time, then frame index. Shot IDs
    are contiguous runs, even if the same label recurs after another shot.
    """
    x = np.asarray(frames)
    t = np.asarray(timestamps, dtype=np.float64)
    s = np.asarray(shot_ids)
    anchor, limit = operator.index(anchor), operator.index(limit)
    if x.ndim != 4 or x.dtype != np.uint8 or min(x.shape) < 1:
        raise ValueError('expected nonempty uint8 NHWC frames')
    n = len(x)
    if t.shape != (n,) or s.shape != (n,) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('expected matching shot IDs and increasing timestamps')
    if not 0 <= anchor < n or not 1 <= limit <= 20:
        raise ValueError('invalid anchor or limit')
    if radius_seconds is not None and (not np.isfinite(radius_seconds) or radius_seconds < 0):
        raise ValueError('invalid temporal radius')
    lo, hi = anchor, anchor + 1
    while lo > 0 and s[lo-1] == s[anchor]:
        lo -= 1
    while hi < n and s[hi] == s[anchor]:
        hi += 1
    seen, selected = set(), []
    for i in sorted(range(lo, hi), key=lambda i: (abs(t[i]-t[anchor]), i)):
        if radius_seconds is not None and abs(t[i]-t[anchor]) > radius_seconds:
            continue
        digest = hashlib.sha256(np.ascontiguousarray(x[i]).tobytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        selected.append({'frame_index': i, 'timestamp': float(t[i]), 'sha256': digest})
        if len(selected) == limit:
            break
    return tuple(selected)


def fuse_tiled(observations, weights, fallback, frame_indices, *, tile=128, threshold=.08):
    """Fuse registered observations with tile-bounded working arrays.

    frame_indices map local observation positions to original frame IDs.
    Returns a strongest-source frame map, not full pixel provenance.
    Inputs and complete output maps still occupy memory; no GPU claim.
    """
    x, w, ref = map(np.asarray, (observations, weights, fallback))
    ids = np.asarray(frame_indices)
    tile = operator.index(tile)
    if x.ndim != 4 or not 1 <= len(x) <= 20 or min(x.shape[1:]) < 1:
        raise ValueError('expected 1 to 20 aligned NHWC observations')
    if w.shape != x.shape[:3] or ref.shape != x.shape[1:] or tile < 1:
        raise ValueError('incompatible input shapes or tile size')
    if ids.shape != (len(x),) or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max) or len(np.unique(ids)) != len(ids):
        raise ValueError('expected unique nonnegative frame indices')
    ids = ids.astype(np.int64)
    h, width, _ = ref.shape
    out = {}
    for y in range(0, h, tile):
        for z in range(0, width, tile):
            sy, sx = slice(y, y+tile), slice(z, z+tile)
            result = fuse_aligned(x[:, sy, sx], w[:, sy, sx], ref[sy, sx], threshold=threshold)
            local = result.pop('source_index')
            result['source_frame'] = np.where(local >= 0, ids[np.maximum(local, 0)], -1)
            for k, value in result.items():
                if k not in out:
                    out[k] = np.empty((h, width) + value.shape[2:], dtype=value.dtype)
                out[k][sy, sx] = value
    return out
