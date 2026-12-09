"""Stream a video through the conservative 2x CinemaRestore CPU baseline."""
import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import cv2
import numpy as np

from neural.video_pipeline import Config, restore_stream, validate_context


def probe(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)], text=True)
    streams = json.loads(raw)['streams']
    video = next((s for s in streams if s['codec_type'] == 'video'), None)
    if video is None:
        raise ValueError('input contains no video stream')
    if video.get('color_transfer') in ('smpte2084', 'arib-std-b67'):
        raise ValueError('HDR input requires an explicit tone-mapping workflow; this baseline accepts SDR')
    rotation = float(video.get('tags', {}).get('rotate', 0))
    rotation += sum(float(s.get('rotation', 0)) for s in video.get('side_data_list', []))
    if rotation % 360:
        raise ValueError('rotate the source to display orientation before restoration')
    rate = Fraction(video.get('avg_frame_rate', '0/1'))
    if not 0 < rate <= 240 or min(video['width'], video['height']) < 16:
        raise ValueError('unsupported frame rate or dimensions')
    return video, any(s['codec_type'] == 'audio' for s in streams)


def decoded_frames(source, width, height, rate):
    """Normalize timestamps to CFR explicitly; stderr goes to disk, not a pipe."""
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([
            'ffmpeg', '-v', 'error', '-nostdin', '-noautorotate', '-i', str(source),
            '-map', '0:v:0', '-vf', f'fps={rate}', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=errors)
        try:
            size = width * height * 3
            while True:
                # Buffered read fills size unless EOF; reject truncated raw frames.
                data = process.stdout.read(size)
                if not data:
                    break
                if len(data) != size:
                    raise RuntimeError('decoder returned a truncated frame')
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors='replace'))
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
            process.wait()


def run(source, output, *, config=Config(), context=None, crf=18, method='bicubic'):
    source, output = Path(source).resolve(), Path(output).resolve()
    context = validate_context(context or {})
    if method not in ('bicubic', 'scene-fusion'):
        raise ValueError('unknown restoration method')
    report_path = output.with_suffix('.report.json')
    trace_path = output.with_suffix('.frames.jsonl')
    targets = (output, report_path, trace_path)
    if output.suffix.lower() != '.mp4':
        raise ValueError('output must have an .mp4 extension')
    if not 0 <= crf <= 35:
        raise ValueError('CRF must be between 0 and 35')
    if not source.is_file():
        raise ValueError('input video does not exist')
    if any(p.exists() for p in targets) or source in targets:
        raise FileExistsError('output or sidecar exists; choose a new output name')
    video, has_audio = probe(source)
    rate = Fraction(video['avg_frame_rate'])
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    count, max_sources, shot_count = 0, 0, 0
    with source.open('rb') as handle:
        input_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    with tempfile.TemporaryDirectory(prefix='.cinemarestore-', dir=output.parent) as temp:
        temp = Path(temp)
        silent, final = temp / 'silent.mp4', temp / 'result.mp4'
        trace = temp / 'frames.jsonl'
        with tempfile.TemporaryFile() as errors, trace.open('w', encoding='utf-8') as log:
            encoder = subprocess.Popen([
                'ffmpeg', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', f"{video['width'] * 2}x{video['height'] * 2}", '-r', str(rate),
                '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'medium',
                '-crf', str(crf), '-pix_fmt', 'yuv420p', '-threads', '2', str(silent)],
                stdin=subprocess.PIPE, stderr=errors)
            frames = decoded_frames(source, video['width'], video['height'], rate)
            try:
                for image, metadata in restore_stream(frames, config=config, context=context, method=method):
                    encoder.stdin.write(image.tobytes())
                    metadata['timestamp_seconds'] = count / float(rate)
                    log.write(json.dumps(metadata, ensure_ascii=False) + '\n')
                    max_sources = max(max_sources, len(metadata['source_frames']))
                    shot_count = metadata['shot_id'] + 1
                    count += 1
                encoder.stdin.close()
                if encoder.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors='replace'))
            finally:
                frames.close()
                if not encoder.stdin.closed:
                    encoder.stdin.close()
                if encoder.poll() is None:
                    encoder.terminate()
                encoder.wait()
        if not count:
            raise ValueError('input decoded to zero frames')
        if any(c >= count for c in context.get('cuts', [])) or any(s['end_frame'] > count for s in context.get('segments', [])):
            raise ValueError('scene context extends beyond the decoded video')
        # Preserve the first audio track, clipped to the actual video duration.
        # Both inputs start at their demuxer-normalized origin; unusual edit-list
        # offsets require external validation (recorded in the report).
        subprocess.run([
            'ffmpeg', '-v', 'error', '-nostdin', '-i', str(silent), '-i', str(source),
            '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'copy', '-c:a', 'aac',
            '-b:a', '192k', '-t', f'{count / float(rate):.9f}',
            '-movflags', '+faststart', str(final)], check=True, capture_output=True)
        verified, output_audio = probe(final)
        if (verified['width'], verified['height']) != (video['width'] * 2, video['height'] * 2):
            raise RuntimeError('encoded dimensions failed verification')
        if int(verified.get('nb_frames', -1)) != count or has_audio != output_audio:
            raise RuntimeError('encoded frame count or audio failed verification')
        report = {
            'method': method,
            'experimental': method == 'scene-fusion',
            'scope': 'CPU baseline; no trained model, calibrated uncertainty or effective-resolution claim',
            'input_sha256': input_hash, 'config': asdict(config), 'context': context,
            'frames': count, 'shots': shot_count, 'fps': str(rate),
            'input_dimensions': [video['width'], video['height']],
            'output_dimensions': [verified['width'], verified['height']],
            'decoded_window_limit': 2 * config.radius + 1, 'max_unique_sources': max_sources,
            'elapsed_seconds': time.perf_counter() - started,
            'audio': 'first track transcoded to AAC' if has_audio else 'none in source',
            'timeline': 'normalized to average CFR; sidecar frame indices refer to this timeline',
            'limitations': ['automatic cuts are heuristic; provide explicit cuts for fades or missed transitions',
                            'SDR 8-bit RGB processing; not a color-managed cinema master',
                            'subtitles and additional audio tracks are not copied',
                            'unusual source A/V edit-list offsets need synchronization validation',
                            'GPU and real-film quality have not been benchmarked'],
            'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__},
        }
        report_file = temp / 'report.json'
        report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        # Hard links on the same filesystem publish without replacing any file.
        published = []
        try:
            for staged, target in ((trace, trace_path), (report_file, report_path), (final, output)):
                os.link(staged, target)
                published.append(target)
        except BaseException:
            for target in published:
                target.unlink()
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--context', type=Path, help='JSON shot cuts and scene/script labels')
    parser.add_argument('--radius', type=int, default=2, help='0..9; default window is five frames')
    parser.add_argument('--tile', type=int, default=128, help='fusion working tile; full input frames still occupy RAM')
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--method', choices=['bicubic', 'scene-fusion'], default='bicubic',
                        help='scene-fusion is experimental and did not pass all quality gates')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    context = json.loads(args.context.read_text(encoding='utf-8')) if args.context else None
    report = run(args.input, args.output, config=Config(radius=args.radius, tile=args.tile),
                 context=context, crf=args.crf, method=args.method)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
