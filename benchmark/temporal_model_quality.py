"""Predeclared 6-clip CPU regression subset for the pinned BasicVSR backend.

Clean/noise/cut, seeds 901 and 1207, all 12 frames were chosen before metrics
were observed, based on a measured ~1.6 second small-window inference cost.
No blur/light/occlusion quality or unseen-test claim follows from this subset.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.temporal_quality import make_clip, luma, metrics
from neural.sr_backend import create_backend
from neural.video_pipeline import Config, restore_stream

KINDS = ('clean', 'noise', 'cut')
SEEDS = (901, 1207)
METHODS = ('bicubic', 'scene-fusion', 'basicvsr-reds4-x2')


def evaluate(weights, output):
    import torch
    output = Path(output)
    if output.exists():
        raise FileExistsError('quality report already exists')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    backend = create_backend('basicvsr-reds4-x2', weights, device='cpu', tile=128, precision='fp32')
    rows = []
    started = time.perf_counter()
    for kind in KINDS:
        for seed in SEEDS:
            truth, source, cuts = make_clip(seed, kind)
            scores, seconds = {}, {}
            for name in METHODS:
                before = time.perf_counter()
                result = np.stack([image for image, _ in restore_stream(
                    source, config=Config(radius=2), context={'cuts': cuts}, method=name,
                    enhancer=backend if name == 'basicvsr-reds4-x2' else None)])
                seconds[name] = time.perf_counter() - before
                scores[name] = metrics(luma(truth), luma(result.astype(np.float32) / 255), cuts)
            rows.append({'kind': kind, 'seed': seed, 'frames': len(source), 'cuts': cuts,
                         'source_sha256': hashlib.sha256(source.tobytes()).hexdigest(),
                         'reference_float32_sha256': hashlib.sha256(truth.tobytes()).hexdigest(),
                         'methods': scores, 'seconds': seconds})
            print(kind, seed, {name: round(value['psnr_db'], 4) for name, value in scores.items()}, flush=True)
    means = {name: {metric: float(np.mean([row['methods'][name][metric] for row in rows]))
                    for metric in rows[0]['methods'][name]} for name in METHODS}
    report = {'schema_version': 1, 'measured_on': '2026-12-10',
              'scope': 'predeclared subset of existing published synthetic fixtures: 6 clips / 72 frames, 72x48 to 144x96, CPU only',
              'subset_reason': 'declared before observing quality, based on measured small-window CPU cost; clean/noise/cut both seeds all12frames',
              'not_evaluated': ['blur', 'light', 'occlusion', 'real footage', '720p temporal restoration', 'GPU'],
              'fixture_role': 'fixed regression subset, not unseen held-out footage',
              'inference_access': 'degraded RGB and declared cuts only; reference used only in metrics',
              'kinds': list(KINDS), 'seeds': list(SEEDS), 'methods': list(METHODS),
              'model': backend.metadata(), 'radius': 2,
              'metric_units': 'luma[0,1], four-pixel crop; mean per-frame PSNR; temporal consecutive reference error excluding cuts',
              'means': means, 'candidate_minus_bicubic': {
                  key: means['basicvsr-reds4-x2'][key] - means['bicubic'][key] for key in means['bicubic']},
              'rows': rows, 'total_seconds': time.perf_counter() - started,
              'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                           'opencv': cv2.__version__, 'torch': torch.__version__},
              'threads': {'opencv': 1, 'torch': 2}, 'gpu_tested': False,
              'promotion_decision': 'none; default remains bicubic',
              'limitations': ['BIx4 pretrained model is explicitly area-reduced to2x',
                              'five-frame windows reset recurrent state and differ from full-shot inference',
                              'this subset cannot establish broad quality or temporal stability']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'means': means, 'promotion_decision': report['promotion_decision']}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path('models/basicvsr_reds4_20120409-0e599677.pth'))
    parser.add_argument('--output', type=Path, default=Path('reports/local-temporal-model-quality/report.json'))
    args = parser.parse_args()
    evaluate(args.weights, args.output)
