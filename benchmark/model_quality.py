"""Run pinned pretrained methods on the existing fixed synthetic stress suite.

This is a regression characterization, not an unseen held-out benchmark. Model
selection, parameters and seeds are fixed before inference; no HR pixels are
passed to the restoration API. The report never promotes a method automatically.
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
from neural.model_registry import MODELS
from neural.sr_backend import create_backend
from neural.video_pipeline import Config, restore_stream

KINDS = ('clean', 'noise', 'occlusion', 'light', 'blur', 'cut')
SEEDS = (901, 1207)
METHODS = ('bicubic', 'scene-fusion', 'fsrcnn-x2', 'realesrgan-x2plus')


def evaluate(weights_directory, output, *, torch_threads=2):
    output = Path(output)
    if output.exists():
        raise FileExistsError('quality report already exists; choose a fresh output name')
    if type(torch_threads) is not int or torch_threads < 1:
        raise ValueError('torch_threads must be a positive integer')
    try:
        import torch
    except ImportError as error:
        raise RuntimeError('this four-method benchmark requires the optional CPU PyTorch build') from error
    torch.set_num_threads(torch_threads)
    cv2.setNumThreads(1)
    backends = {name: create_backend(name, Path(weights_directory) / MODELS[name].filename,
                                    device='cpu', tile=128, precision='fp32')
                for name in ('fsrcnn-x2', 'realesrgan-x2plus')}
    started = time.perf_counter()
    rows = []
    for kind in KINDS:
        for seed in SEEDS:
            truth, source, cuts = make_clip(seed, kind)
            scores, timings = {}, {}
            for name in METHODS:
                inference_start = time.perf_counter()
                # Only the degraded observation and supplied shot boundaries
                # enter the production API. Reference metrics are computed later.
                restored = np.stack([image for image, _ in restore_stream(
                    source, config=Config(), context={'cuts': cuts}, method=name,
                    enhancer=backends.get(name))])
                timings[name] = time.perf_counter() - inference_start
                scores[name] = metrics(luma(truth), luma(restored.astype(np.float32) / 255), cuts)
            row = {'kind': kind, 'seed': seed, 'frames': len(source), 'cuts': cuts,
                   'input_dimensions': [source.shape[2], source.shape[1]],
                   'reference_dimensions': [truth.shape[2], truth.shape[1]],
                   'source_sha256': hashlib.sha256(source.tobytes()).hexdigest(),
                   'reference_float32_sha256': hashlib.sha256(truth.tobytes()).hexdigest(),
                   'methods': scores, 'seconds': timings}
            rows.append(row)
            print(kind, seed, {name: round(value['psnr_db'], 3) for name, value in scores.items()}, flush=True)
    means = {name: {metric: float(np.mean([row['methods'][name][metric] for row in rows]))
                    for metric in rows[0]['methods'][name]} for name in METHODS}
    differences = {name: {metric: means[name][metric] - means['bicubic'][metric]
                          for metric in means[name]} for name in METHODS if name != 'bicubic'}
    report = {
        'schema_version': 1, 'measured_on': '2026-12-10',
        'scope': '12 previously published synthetic clips / 144 frames, 72x48 to 144x96; CPU only',
        'fixture_role': 'fixed regression suite; not an unseen test set or a real-footage evaluation',
        'methods_declared_before_run': list(METHODS), 'kinds': list(KINDS), 'seeds': list(SEEDS),
        'inference_access': 'degraded RGB source frames and declared cuts only; no HR to model inference',
        'model_settings': {name: model.metadata() for name, model in backends.items()},
        'baseline_note': 'all four methods use production restore_stream uint8 output; bicubic is quantized like candidates',
        'metric_units': 'luma in [0,1], four-pixel crop; temporal metric compares consecutive HR-relative errors excluding cuts',
        'aggregation': 'equal clip weight, mean per-frame PSNR; no confidence interval or generalization claim',
        'means': means, 'candidate_minus_bicubic': differences,
        'total_inference_seconds': {name: sum(row['seconds'][name] for row in rows) for name in METHODS},
        'rows': rows, 'elapsed_seconds': time.perf_counter() - started,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'opencv': cv2.__version__, 'torch': torch.__version__},
        'threads': {'opencv': 1, 'torch': torch_threads},
        'promotion_decision': 'none; default remains bicubic', 'gpu_tested': False,
        'limitations': ['not real footage, not 720p detail validation, and no perceptual preference assessment',
                        'FSRCNN and Real-ESRGAN are single-frame pretrained models without learned temporal conditioning',
                        'GAN reconstruction may invent or suppress detail; dimensions do not prove recovered frequencies',
                        'model/runtime choices were not tuned using these reference metrics'],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'means': means, 'promotion_decision': report['promotion_decision']}, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-directory', type=Path, default=Path('models'))
    parser.add_argument('--output', type=Path, default=Path('reports/local-model-quality/report.json'))
    parser.add_argument('--torch-threads', type=int, default=2)
    args = parser.parse_args(argv)
    evaluate(args.weights_directory, args.output, torch_threads=args.torch_threads)


if __name__ == '__main__':
    main()
