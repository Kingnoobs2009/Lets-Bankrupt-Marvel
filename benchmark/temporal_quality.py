"""Deterministic synthetic temporal stress suite; never uses HR to select pixels."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.motion_inverse import restore as archived_restore
from neural.video_pipeline import restore_stream


def make_clip(seed, kind, count=12, height=96, width=144):
    rng = np.random.default_rng(seed)
    texture = rng.uniform(.12, .8, (height, width, 3)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (0, 0), .65)
    texture = np.rint(texture * 255).astype(np.uint8)
    cv2.putText(texture, 'CINEMA 27', (5, height // 2), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 204, 51), 1, cv2.LINE_AA)
    for x in range(10, width - 10, 7):
        cv2.line(texture, (x, 6), (x, 20), (26, 51, 204), 1)
    texture = texture.astype(np.float32) / 255
    truth, degraded = [], []
    cuts = [count // 2] if kind == 'cut' else []
    for t in range(count):
        frame = cv2.warpAffine(texture, np.float32([[1, 0, t * 1.15], [0, 1, t * .45]]), (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if kind == 'occlusion':
            left = 10 + t * 5
            cv2.rectangle(frame, (left, 50), (left + 20, 75), (.85, .15, .12), -1)
        if kind == 'light':
            frame = np.clip(frame + .06 * np.sin(t * .7), 0, 1)
            if t in (5, 6):
                frame[:, width // 2:] = np.clip(frame[:, width // 2:] + .35, 0, 1)
        if kind == 'cut' and t >= cuts[0]:
            frame = 1 - np.flip(frame, axis=1)
        truth.append(frame)
        observation = cv2.resize(frame, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        if kind == 'blur':
            kernel = np.ones((1, 3 if t % 3 else 5), np.float32)
            observation = cv2.filter2D(observation, -1, kernel / kernel.size)
        noise = 0 if kind == 'clean' else .025
        observation = np.clip(observation + rng.normal(0, noise, observation.shape), 0, 1)
        degraded.append(np.rint(observation * 255).astype(np.uint8))
    return np.stack(truth), np.stack(degraded), cuts


def luma(frames):
    return np.asarray(frames, np.float32) @ np.array([.299, .587, .114], np.float32)


def metrics(reference, prediction, cuts):
    # Crop only spatial borders; do not hide difficult frames or regions.
    a, b = reference[:, 4:-4, 4:-4], prediction[:, 4:-4, 4:-4]
    error = b - a
    mse = np.mean(error ** 2, axis=(1, 2))
    pairs = [i for i in range(1, len(a)) if i not in cuts]
    temporal = np.mean([np.mean(np.abs(error[i] - error[i - 1])) for i in pairs])
    hf = np.mean([np.mean(np.abs(cv2.Laplacian(x, cv2.CV_32F) - cv2.Laplacian(y, cv2.CV_32F))) for x, y in zip(a, b)])
    scores = []
    for x, y in zip(a, b):
        blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
        ux, uy = blur(x), blur(y)
        vx, vy, cov = blur(x * x) - ux * ux, blur(y * y) - uy * uy, blur(x * y) - ux * uy
        scores.append(np.mean(((2 * ux * uy + .01 ** 2) * (2 * cov + .03 ** 2)) /
                              ((ux ** 2 + uy ** 2 + .01 ** 2) * (vx + vy + .03 ** 2))))
    return {'psnr_db': float(np.mean(-10 * np.log10(np.maximum(mse, 1e-12)))),
            'ssim': float(np.mean(scores)), 'temporal_reference_mae': float(temporal), 'high_frequency_mae': float(hf)}


def evaluate(output, preview=None):
    cv2.setNumThreads(1)
    rows = []
    for kind in ('clean', 'noise', 'occlusion', 'light', 'blur', 'cut'):
        for seed in (901, 1207):
            truth, source, cuts = make_clip(seed, kind)
            reference = luma(truth)
            gray = np.rint(luma(source.astype(np.float32))).astype(np.uint8)
            started = time.perf_counter()
            archived, _, _ = archived_restore(gray, cuts=cuts, modes=())
            archived_seconds = time.perf_counter() - started
            started = time.perf_counter()
            restored = np.stack([image for image, _ in restore_stream(source, context={'cuts': cuts})])
            candidate_seconds = time.perf_counter() - started
            bicubic = np.stack([np.clip(cv2.resize(x.astype(np.float32) / 255, None, fx=2, fy=2,
                                                  interpolation=cv2.INTER_CUBIC), 0, 1) for x in source])
            methods = {'bicubic': luma(bicubic), 'archived_aligned': archived['aligned_medium'],
                       'scene_fusion': luma(restored.astype(np.float32) / 255)}
            row = {'kind': kind, 'seed': seed, 'frames': len(source),
                   'methods': {name: metrics(reference, prediction, cuts) for name, prediction in methods.items()},
                   'seconds': {'archived_aligned': archived_seconds, 'scene_fusion': candidate_seconds}}
            rows.append(row)
            print(kind, seed, {name: round(value['psnr_db'], 3) for name, value in row['methods'].items()}, flush=True)
            if preview and kind == 'light' and seed == 901:
                preview = Path(preview)
                preview.parent.mkdir(parents=True, exist_ok=True)
                canvas = np.concatenate((truth[5], bicubic[5], restored[5].astype(np.float32) / 255), axis=1)
                cv2.imwrite(str(preview), cv2.cvtColor(np.rint(canvas * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    means = {method: {key: float(np.mean([row['methods'][method][key] for row in rows]))
                      for key in rows[0]['methods'][method]} for method in rows[0]['methods']}
    candidate, baseline = means['scene_fusion'], means['archived_aligned']
    gates = {'mean_psnr_vs_archived': candidate['psnr_db'] >= baseline['psnr_db'],
             'mean_temporal_vs_archived': candidate['temporal_reference_mae'] <= baseline['temporal_reference_mae'],
             'mean_psnr_vs_bicubic': candidate['psnr_db'] >= means['bicubic']['psnr_db'],
             'mean_temporal_vs_bicubic': candidate['temporal_reference_mae'] <= means['bicubic']['temporal_reference_mae'],
             'worst_case_psnr_regression_under_0_15db': all(row['methods']['scene_fusion']['psnr_db'] >=
                                                         row['methods']['archived_aligned']['psnr_db'] - .15 for row in rows)}
    report = {'scope': '12 small synthetic clips, 144 frames; no real movie, trained model or 720p detail validation',
              'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__},
              'metric_units': 'luma in [0,1]; temporal metric is output temporal-change error against HR, excluding cuts',
              'baseline_note': 'archived aligned_medium uses quantized luma and its original auto-cut heuristic',
              'gates': gates, 'promote_over_archived': all(gates.values()), 'means': means, 'rows': rows}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'means': means, 'gates': gates}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('reports/local-temporal-quality/report.json'))
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    evaluate(args.output, args.preview)
