"""Bounded-window, shot-local RGB restoration; no trained model required.

This baseline denoises aligned evidence before bicubic 2x resizing. It does
not claim recovery of missing frequencies, semantic recognition or deblurring.
"""
from collections import deque
import copy
from dataclasses import dataclass
import hashlib
import operator

import cv2
import numpy as np

from neural.plvr_evidence import fuse_tiled

SPATIAL_MODELS = ('fsrcnn-x2', 'realesrgan-x2plus')
REFINER_METHODS = ('refiner-x2', 'refiner-detail-x2')
TEMPORAL_MODELS = ('basicvsr-reds4-x2',) + REFINER_METHODS
NEURAL_METHODS = SPATIAL_MODELS + TEMPORAL_MODELS
METHODS = ('bicubic', 'scene-fusion') + NEURAL_METHODS


@dataclass(frozen=True)
class Config:
    radius: int = 2
    tile: int = 128
    photometric_sigma: float = .055
    cycle_sigma: float = .8
    max_exposure_offset: float = .06

    def __post_init__(self):
        if isinstance(self.radius, bool) or not 0 <= operator.index(self.radius) <= 9:
            raise ValueError('radius must be an integer from 0 to 9')
        if isinstance(self.tile, bool) or operator.index(self.tile) < 1:
            raise ValueError('tile must be a positive integer')
        for value in (self.photometric_sigma, self.cycle_sigma):
            if not np.isfinite(value) or value <= 0:
                raise ValueError('confidence scales must be finite and positive')
        if not np.isfinite(self.max_exposure_offset) or not 0 <= self.max_exposure_offset <= .1:
            raise ValueError('exposure offset must be in [0, .1]')


def validate_context(context):
    """Frame ranges use the normalized CFR timeline, with exclusive ends."""
    if not isinstance(context, dict) or set(context) - {'cuts', 'segments'}:
        raise ValueError('context accepts only cuts and segments')
    cuts = context.get('cuts', [])
    if not isinstance(cuts, list) or any(type(c) is not int or c <= 0 for c in cuts):
        raise ValueError('cuts must be positive integer frame indices')
    if cuts != sorted(set(cuts)):
        raise ValueError('cuts must be sorted and unique')
    segments = context.get('segments', [])
    if not isinstance(segments, list):
        raise ValueError('segments must be a list')
    end = 0
    for segment in segments:
        if not isinstance(segment, dict) or set(segment) - {'start_frame', 'end_frame', 'scene_id', 'description'}:
            raise ValueError('invalid scene segment')
        start, stop = segment.get('start_frame'), segment.get('end_frame')
        if type(start) is not int or type(stop) is not int or start < end or stop <= start:
            raise ValueError('scene ranges must be ordered, non-overlapping and nonempty')
        if not isinstance(segment.get('scene_id'), str) or not segment['scene_id'].strip():
            raise ValueError('each segment needs a nonempty scene_id')
        if not isinstance(segment.get('description', ''), str):
            raise ValueError('description must be text')
        end = stop
    return copy.deepcopy(context)


def scene_at(index, context):
    for segment in context.get('segments', []):
        if segment['start_frame'] <= index < segment['end_frame']:
            return segment['scene_id'], segment.get('description', '')
    return None, ''


def is_cut(previous, current):
    """Conservative heuristic; supplied cuts override it. Fades may be missed."""
    a, b = [cv2.resize(x, (96, 64), interpolation=cv2.INTER_AREA) for x in (previous, current)]
    hist = []
    for frame in (a, b):
        h = cv2.calcHist([frame], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        hist.append(h / h.sum())
    distance = cv2.compareHist(hist[0], hist[1], cv2.HISTCMP_BHATTACHARYYA)
    difference = np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255
    return bool((distance > .55 and difference > .10) or difference > .32)


def aligned_evidence(anchor, candidate, flow, config):
    """Anchor-to-candidate pull warp with cycle/visibility/photo confidence."""
    gray_a, gray_b = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (anchor, candidate)]
    forward = flow.calc(gray_a, gray_b, None)
    backward = flow.calc(gray_b, gray_a, None)
    h, w = gray_a.shape
    y, x = np.indices((h, w), dtype=np.float32)
    coords = np.stack((x, y), -1) + forward
    remap = lambda image: cv2.remap(image, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped = remap(candidate.astype(np.float32) / 255)
    reference = anchor.astype(np.float32) / 255
    cycle = np.linalg.norm(forward + remap(backward), axis=-1)
    valid = ((coords[..., 0] >= 1) & (coords[..., 0] < w - 2)
             & (coords[..., 1] >= 1) & (coords[..., 1] < h - 2))
    reliable = valid & (cycle < 1.)
    difference = warped - reference
    offset = np.median(difference[reliable], axis=0) if reliable.any() else np.zeros(3)
    offset = np.clip(offset, -config.max_exposure_offset, config.max_exposure_offset)
    corrected = np.clip(warped - offset, 0, 1)
    residual = np.max(np.abs(corrected - reference), axis=-1)
    weight = valid * np.exp(-cycle / config.cycle_sigma - residual / config.photometric_sigma)
    # Saturation carries no reliable detail; never propagate clipped highlights.
    saturated = np.any((warped <= 1 / 255) | (warped >= 254 / 255), axis=-1)
    weight[saturated | (cycle > 2.5) | (residual > .18)] = 0
    return corrected.astype(np.float32), weight.astype(np.float32)


def restore_window(frames, anchor, frame_indices, config=Config()):
    """Restore one frame from a pre-isolated shot window, deduplicating evidence."""
    data = np.asarray(frames)
    if data.ndim != 4 or data.shape[-1] != 3 or data.dtype != np.uint8 or min(data.shape[1:3]) < 16:
        raise ValueError('expected uint8 RGB frames at least 16x16')
    if not 1 <= len(data) <= 19 or not 0 <= anchor < len(data):
        raise ValueError('invalid window or anchor')
    ids = list(frame_indices)
    if len(ids) != len(data) or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('expected unique nonnegative frame indices')
    ref = data[anchor].astype(np.float32) / 255
    observations, weights, sources = [ref], [np.ones(ref.shape[:2], np.float32)], [ids[anchor]]
    seen = {hashlib.sha256(data[anchor].tobytes()).digest()}
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for j in sorted(range(len(data)), key=lambda j: (abs(j - anchor), j)):
        digest = hashlib.sha256(data[j].tobytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        warped, weight = aligned_evidence(data[anchor], data[j], flow, config)
        weight /= 1 + .25 * max(0, abs(ids[j] - ids[anchor]) - 1)
        observations.append(warped)
        weights.append(weight)
        sources.append(ids[j])
    fused = fuse_tiled(np.stack(observations), np.stack(weights), ref, sources,
                       tile=config.tile, threshold=.04)
    up = cv2.resize(fused['image'], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    output = np.rint(np.clip(up, 0, 1) * 255).astype(np.uint8)
    return output, {
        'source_frames': sources,
        'effective_samples_mean': float(fused['effective_samples'].mean()),
        'disagreement_mean': float(fused['disagreement'].mean()),
        'neighbor_weight_mean': float(np.mean(weights[1:])) if len(weights) > 1 else 0.,
        'anchor_only_fraction': float(np.mean(np.sum(weights[1:], axis=0) < .05)) if len(weights) > 1 else 1.,
    }


def restore_stream(frames, *, config=Config(), context=None, method='scene-fusion', enhancer=None):
    """Yield (RGB output, provenance) with at most 2*radius+1 source frames.

    Adjacent frames are segmented before restoration. Matching semantic scene
    labels never permit evidence to cross a cut. No recursive restored history
    is used, avoiding unbounded drift and repeated interpolation of history.
    """
    context = validate_context({} if context is None else context)
    neural_method = method in NEURAL_METHODS
    temporal_method = method in TEMPORAL_MODELS
    if method not in METHODS:
        raise ValueError('unknown restoration method')
    if neural_method != (enhancer is not None):
        raise ValueError('neural methods require exactly one verified enhancer')
    if temporal_method and config.radius > 2:
        raise ValueError('the validated temporal backend accepts radius 0..2 (at most five frames)')
    cuts = set(context.get('cuts', []))
    boundaries = {s[k] for s in context.get('segments', []) for k in ('start_frame', 'end_frame')}
    queue, shot, next_output, shape, previous = deque(), 0, 0, None, None
    last_emitted_shot = None
    # Single-frame models need no lookahead or decoded history. This does not
    # turn their spatial prediction into temporally conditioned reconstruction.
    radius = config.radius if method == 'scene-fusion' or temporal_method else 0

    if method in REFINER_METHODS:
        radius = min(1, radius)

    def emit(index):
        nonlocal last_emitted_shot
        center = next(item for item in queue if item[0] == index)
        chosen = [item for item in queue if item[2] == center[2] and abs(item[0] - index) <= radius]
        if method == 'bicubic' or method in SPATIAL_MODELS:
            chosen = [center]
        local = next(i for i, item in enumerate(chosen) if item[0] == index)
        if neural_method:
            if center[2] != last_emitted_shot:
                enhancer.reset()
            if temporal_method:
                result = enhancer.enhance_window(np.stack([item[1] for item in chosen]), local)
            else:
                result = enhancer.enhance(center[1])
            h, w = center[1].shape[:2]
            if not isinstance(result, np.ndarray) or result.dtype != np.uint8 or result.shape != (2*h, 2*w, 3):
                raise ValueError('enhancer must return uint8 RGB at exactly 2x input dimensions')
            diagnostics = {'source_frames': [item[0] for item in chosen],
                           'effective_samples_mean': None if temporal_method else 1.,
                           'uncertainty_calibrated': False, 'neural_model': method,
                           'temporal_model': temporal_method,
                           'support_note': 'input frame support is not independent evidence or calibrated confidence'}
        else:
            result, diagnostics = restore_window([item[1] for item in chosen], local,
                                                 [item[0] for item in chosen], config)
        last_emitted_shot = center[2]
        scene, description = scene_at(index, context)
        diagnostics.update(frame_index=index, shot_id=center[2], scene_id=scene,
                           description=description, source_sha256=hashlib.sha256(center[1].tobytes()).hexdigest())
        return result, diagnostics

    for index, frame in enumerate(frames):
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape[:2]) < 16:
            raise ValueError('expected uint8 RGB frames at least 16x16')
        if shape is not None and frame.shape != shape:
            raise ValueError('frame size changed within the stream')
        shape = frame.shape
        if previous is not None and (index in cuts or index in boundaries or is_cut(previous, frame)):
            shot += 1
        queue.append((index, frame.copy(), shot))
        previous = queue[-1][1]
        if index >= radius:
            yield emit(next_output)
            next_output += 1
            while queue and queue[0][0] < next_output - radius:
                queue.popleft()
    while queue and next_output <= queue[-1][0]:
        yield emit(next_output)
        next_output += 1
        while queue and queue[0][0] < next_output - radius:
            queue.popleft()
