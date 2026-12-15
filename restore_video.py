"""Stream SDR video through reproducible 2x restoration with verified model options."""
import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from cinemarestore.publish import publish_new
from cinemarestore.video_io import check_media_exit, error_tail
from neural.video_pipeline import Config, METHODS, NEURAL_METHODS, REFINER_METHODS, TEMPORAL_MODELS, restore_stream, validate_context


def _hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _file_identity(path):
    """Detect source edits/replacements across probing, hashing, decoding and muxing."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _tool(name):
    if not shutil.which(name):
        raise RuntimeError(f'{name} is required; install FFmpeg and ffprobe before restoration')
    return name


def media_info(path, *, count_frames=False):
    command = [_tool('ffprobe'), '-v', 'error', '-show_streams', '-show_format', '-of', 'json']
    if count_frames:
        command.append('-count_frames')
    command.append(str(path))
    with tempfile.TemporaryFile() as errors:
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=errors,
                                    text=True, errors='replace', timeout=None if count_frames else 60)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError('Timed out while inspecting the video') from error
        detail = error_tail(errors)
        if result.returncode or detail:
            raise ValueError(f'Cannot inspect video: {detail}')
    return json.loads(result.stdout)


def _video_stream(info):
    video = next((stream for stream in info.get('streams', [])
                  if stream.get('codec_type') == 'video'
                  and not stream.get('disposition', {}).get('attached_pic', 0)), None)
    if video is None:
        raise ValueError('input contains no video stream (cover images are not video)')
    return video


def _validate_video(video):
    if (video.get('color_transfer') in ('smpte2084', 'arib-std-b67')
            or video.get('color_primaries') == 'bt2020'
            or video.get('color_space', '').startswith('bt2020')):
        raise ValueError('HDR/wide-gamut input requires explicit color conversion; this workflow accepts SDR')
    rotations = [video.get('tags', {}).get('rotate', 0)]
    rotations.extend(side.get('rotation', 0) for side in video.get('side_data_list', []))
    if any(float(rotation) % 360 for rotation in rotations):
        raise ValueError('rotate the source to display orientation before restoration')
    aspect = video.get('sample_aspect_ratio', '1:1')
    if aspect not in ('N/A', '0:1', '1:1'):
        raise ValueError('convert non-square source pixels to square pixels before restoration')
    if video.get('field_order', 'unknown') not in ('unknown', 'progressive'):
        raise ValueError('deinterlace the source explicitly before restoration')
    try:
        rate = Fraction(video.get('avg_frame_rate', '0/1'))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('input has no usable average frame rate') from error
    if not 0 < rate <= 240 or min(video.get('width', 0), video.get('height', 0)) < 16:
        raise ValueError('unsupported frame rate or dimensions')
    return rate


def probe(path):
    """Backward-compatible validated stream metadata and audio-presence query."""
    info = media_info(path)
    video = _video_stream(info)
    _validate_video(video)
    return video, any(stream.get('codec_type') == 'audio' for stream in info['streams'])


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
    process.wait()


def decoded_frames(source, width, height, rate, *, stream_index=None):
    """Normalize the first video presentation to zero, then explicitly make CFR.

    Source video stream index is retained to avoid accidentally decoding cover
    art. Stderr is a file, so a verbose failed decoder cannot fill a pipe.
    """
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen([
            _tool('ffmpeg'), '-v', 'error', '-nostdin', '-noautorotate', '-i', str(source),
            '-map', f'0:{stream_index}' if stream_index is not None else '0:v:0',
            '-vf', f'setpts=PTS-STARTPTS,fps={rate}:start_time=0',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'],
            stdout=subprocess.PIPE, stderr=errors)
        try:
            size = width * height * 3
            while True:
                data = process.stdout.read(size)
                if not data:
                    break
                if len(data) != size:
                    raise RuntimeError('decoder returned a truncated frame')
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            check_media_exit(process.wait(), errors, 'Decoder')
        finally:
            process.stdout.close()
            _stop(process)


def _color_settings(video, lossless):
    known = lambda key: video.get(key) not in (None, 'unknown', 'unspecified', 'reserved')
    # RGB processing preserves the source's nonlinear channels. Matrix conversion
    # on encode is explicit; missing tags are assumptions, not color calibration.
    matrix = video.get('color_space') if known('color_space') else 'bt709'
    if matrix not in ('bt709', 'bt470bg', 'smpte170m', 'smpte240m', 'fcc'):
        matrix = 'bt709'
    transfer = video.get('color_transfer') if known('color_transfer') else 'bt709'
    primaries = video.get('color_primaries') if known('color_primaries') else 'bt709'
    settings = {'matrix': 'rgb' if lossless else matrix, 'transfer': transfer,
                'primaries': primaries, 'range': 'pc' if lossless else 'tv',
                'assumed_missing_tags': [key for key in ('color_space', 'color_transfer', 'color_primaries')
                                        if not known(key)]}
    options = ['-colorspace', settings['matrix'], '-color_trc', transfer,
               '-color_primaries', primaries, '-color_range', settings['range']]
    if not lossless:
        options += ['-vf', f'scale=in_range=full:out_range=tv:out_color_matrix={matrix},setsar=1']
    return options, settings


def _mux_audio(silent, source, final, audio_streams, video_start, duration, lossless):
    """Place each audio stream on the same origin as the first source video PTS.

    Early audio is trimmed; late audio is preceded by silence. copyts keeps the
    source clock until the explicit subtraction. This also handles sources whose
    format timestamp starts before their video stream (e.g. transport streams).
    """
    command = [_tool('ffmpeg'), '-v', 'error', '-nostdin', '-copyts', '-i', str(silent)]
    if audio_streams:
        command += ['-i', str(source)]
        filters = [f'[1:{stream["index"]}]asetpts=PTS-({video_start:.12f})/TB,'
                   f'aresample=async=1:first_pts=0,apad=whole_dur={duration:.12f}[audio{i}]'
                   for i, stream in enumerate(audio_streams)]
        command += ['-filter_complex_threads', '1', '-filter_complex', ';'.join(filters)]
    command += ['-map', '0:v:0']
    for i, stream in enumerate(audio_streams):
        command += ['-map', f'[audio{i}]']
        for key in ('language', 'title'):
            if key in stream.get('tags', {}):
                command += [f'-metadata:s:a:{i}', f'{key}={stream["tags"][key]}']
    command += ['-c:v', 'copy']
    if audio_streams:
        command += ['-c:a', 'flac' if lossless else 'aac']
        if not lossless:
            command += ['-b:a', '192k']
    command += ['-t', f'{duration:.12f}', '-map_metadata', '-1', '-map_chapters', '-1']
    if not lossless:
        command += ['-movflags', '+faststart']
    command.append(str(final))
    with tempfile.TemporaryFile() as errors:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=errors)
        check_media_exit(result.returncode, errors, 'Audio/container export')


def run(source, output, *, config=Config(), context=None, crf=18, method='bicubic',
        weights=None, device='cpu', tile=128, halo=None, precision='fp32',
        audio='first', fps=None, progress=None, allow_unvalidated=False):
    """Write video and two evidence sidecars without replacing existing files.

    `.mp4` is an H.264/AAC viewing output; `.mkv` uses lossless RGB FFV1/FLAC.
    Neural inference is opt-in and never downloads a checkpoint implicitly.
    """
    source, output = Path(source).resolve(), Path(output).absolute()
    context = validate_context({} if context is None else context)
    if method not in METHODS:
        raise ValueError('unknown restoration method')
    if not isinstance(config, Config):
        raise TypeError('config must be a Config instance')
    if method in REFINER_METHODS and config.radius == 2:
        config = replace(config, radius=1)
    if audio not in ('first', 'all', 'none'):
        raise ValueError('audio must be first, all or none')
    if progress is not None and not callable(progress):
        raise TypeError('progress must be callable')
    report_path, trace_path = output.with_suffix('.report.json'), output.with_suffix('.frames.jsonl')
    targets = (output, report_path, trace_path)
    if output.suffix.lower() not in ('.mp4', '.mkv'):
        raise ValueError('output must have an .mp4 or .mkv extension')
    if type(crf) is not int or not 0 <= crf <= 35:
        raise ValueError('CRF must be an integer between 0 and 35')
    if not source.is_file():
        raise ValueError('input video does not exist')
    if any(path.exists() or path.is_symlink() for path in targets) or source in targets:
        raise FileExistsError('output or sidecar exists; choose a new output name')
    source_identity = _file_identity(source)
    info = media_info(source)
    video = _video_stream(info)
    source_rate = _validate_video(video)
    try:
        rate = source_rate if fps is None else Fraction(str(fps))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError('fps must be a positive number or rational such as 24000/1001') from error
    if not 0 < rate <= 240:
        raise ValueError('fps must be in (0, 240]')
    source_audio = [stream for stream in info['streams'] if stream.get('codec_type') == 'audio']
    selected_audio = source_audio if audio == 'all' else source_audio[:1] if audio == 'first' else []
    video_start = float(video.get('start_time', 0))
    if not math.isfinite(video_start):
        raise ValueError('source video has an invalid starting timestamp')
    enhancer = None
    if method in NEURAL_METHODS:
        if weights is None:
            raise ValueError('neural restoration requires --weights')
        from neural.sr_backend import create_backend
        enhancer = create_backend(method, weights, device=device, tile=tile, halo=halo, precision=precision,
                                  allow_unvalidated=allow_unvalidated)
    elif weights is not None or device != 'cpu' or precision != 'fp32':
        raise ValueError('weights, CUDA and model precision apply only to neural methods')
    lossless = output.suffix.lower() == '.mkv'
    color_options, color = _color_settings(video, lossless)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    count, max_sources, shot_count = 0, 0, 0
    input_hash = _hash(source)
    with tempfile.TemporaryDirectory(prefix='.cinemarestore-', dir=output.parent) as temporary:
        temporary = Path(temporary)
        silent, final = temporary / ('silent' + output.suffix), temporary / ('result' + output.suffix)
        trace = temporary / 'frames.jsonl'
        command = [_tool('ffmpeg'), '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f"{video['width'] * 2}x{video['height'] * 2}", '-r', str(rate),
                   '-i', 'pipe:0', '-an']
        command += (['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'bgr0'] if lossless else
                    ['-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p'])
        command += color_options + ['-threads', '2', str(silent)]
        with tempfile.TemporaryFile() as errors, trace.open('w', encoding='utf-8') as log:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            frames = decoded_frames(source, video['width'], video['height'], rate, stream_index=video['index'])
            try:
                for image, metadata in restore_stream(frames, config=config, context=context, method=method, enhancer=enhancer):
                    encoder.stdin.write(image.tobytes())
                    metadata['timestamp_seconds'] = count / float(rate)
                    metadata['source_timeline_seconds'] = video_start + count / float(rate)
                    log.write(json.dumps(metadata, ensure_ascii=False, allow_nan=False) + '\n')
                    max_sources = max(max_sources, len(metadata['source_frames']))
                    shot_count = metadata['shot_id'] + 1
                    count += 1
                    if progress is not None:
                        elapsed = time.perf_counter() - started
                        progress({'frames': count, 'elapsed_seconds': elapsed, 'processing_fps': count / max(elapsed, 1e-9)})
                encoder.stdin.close()
                check_media_exit(encoder.wait(), errors, 'Encoder')
            except BrokenPipeError as error:
                _stop(encoder)
                raise RuntimeError(f'Encoder closed its input: {error_tail(errors)}') from error
            finally:
                frames.close()
                if not encoder.stdin.closed:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
                _stop(encoder)
        if not count:
            raise ValueError('input decoded to zero frames')
        if any(cut >= count for cut in context.get('cuts', [])) or any(segment['end_frame'] > count for segment in context.get('segments', [])):
            raise ValueError('scene context extends beyond the decoded video')
        duration = count / float(rate)
        if _file_identity(source) != source_identity:
            raise RuntimeError('Input video changed during restoration')
        _mux_audio(silent, source, final, selected_audio, video_start, duration, lossless)
        if _file_identity(source) != source_identity:
            raise RuntimeError('Input video changed during audio export')
        verified_info = media_info(final, count_frames=True)
        verified = _video_stream(verified_info)
        output_audio = [stream for stream in verified_info['streams'] if stream.get('codec_type') == 'audio']
        if (verified['width'], verified['height']) != (video['width'] * 2, video['height'] * 2):
            raise RuntimeError('encoded dimensions failed verification')
        if int(verified.get('nb_read_frames', -1)) != count or len(output_audio) != len(selected_audio):
            raise RuntimeError('encoded frame count or audio track count failed verification')
        if Fraction(verified['avg_frame_rate']) != rate:
            raise RuntimeError('encoded frame rate failed verification')
        if selected_audio:
            audio_summary = ('first track transcoded to ' if audio == 'first' else f'{len(selected_audio)} tracks transcoded to ')
            audio_summary += 'FLAC' if lossless else 'AAC'
        else:
            audio_summary = 'none in source' if not source_audio else 'disabled explicitly'
        elapsed = time.perf_counter() - started
        report = {
            'schema_version': 2, 'method': method, 'experimental': method != 'bicubic',
            'scope': 'Executable SDR 2x restoration; model predictions are not proof of recovered detail',
            'input_sha256': input_hash, 'output_sha256': _hash(final), 'trace_sha256': _hash(trace),
            'config': asdict(config), 'context': context,
            'model': enhancer.metadata() if enhancer is not None else None,
            'frames': count, 'shots': shot_count, 'fps': str(rate), 'source_average_fps': str(source_rate),
            'duration_seconds': duration,
            'input_dimensions': [video['width'], video['height']],
            'output_dimensions': [verified['width'], verified['height']],
            'decoded_window_limit': 2 * config.radius + 1 if method == 'scene-fusion' or method in TEMPORAL_MODELS else 1,
            'max_unique_sources': max_sources, 'elapsed_seconds': elapsed,
            'processing_fps': count / max(elapsed, 1e-9),
            'audio': audio_summary, 'source_audio_tracks': len(source_audio), 'output_audio_tracks': len(output_audio),
            'audio_timeline': 'source timestamps minus first video timestamp; early samples trimmed, late tracks silence-padded',
            'source_video_start_seconds': video_start,
            'timeline': 'first video presentation normalized to zero, then explicit CFR; context uses this frame timeline',
            'encoding': {'container': output.suffix[1:].lower(), 'video_codec': verified['codec_name'],
                         'pixel_format': verified['pix_fmt'], 'lossless_rgb': lossless,
                         'crf': None if lossless else crf, 'color': color},
            'limitations': ['automatic cuts are heuristic; provide explicit cuts for fades or missed transitions',
                            'SDR 8-bit nonlinear RGB; HDR, wide gamut and interlaced sources require preprocessing',
                            'subtitles, attachments and chapters are not copied',
                            'CFR normalization may duplicate/drop VFR source frames',
                            'scene descriptions are supplied metadata, not neural scene understanding',
                            'pretrained neural quality needs held-out validation; windowed BasicVSR differs from full-sequence inference',
                            'source frame support and disagreement are not calibrated uncertainty'],
            'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__,
                         'ffmpeg': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]},
        }
        report_file = temporary / 'report.json'
        report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
        publish_new((trace, trace_path), (report_file, report_path), (final, output))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='.mp4 (H.264 viewing copy) or .mkv (lossless RGB FFV1)')
    parser.add_argument('--context', type=Path, help='JSON shot cuts and scene/script labels on the output CFR timeline')
    parser.add_argument('--radius', type=int, default=2, help='0..9; scene-fusion source radius')
    parser.add_argument('--tile', type=int, default=128, help='fusion/model tile size; source/output frames still occupy RAM')
    parser.add_argument('--halo', type=int, help='neural tile context; use model default unless measured')
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--method', choices=METHODS, default='bicubic')
    parser.add_argument('--weights', type=Path, help='local checksum-verified checkpoint; never downloaded implicitly')
    parser.add_argument('--allow-unvalidated', action='store_true',
                        help='opt into an experimental refiner with a local .pt and .train.json')
    parser.add_argument('--device', default='cpu', help='cpu or cuda for supported neural backends')
    parser.add_argument('--precision', choices=('fp32', 'fp16'), default='fp32')
    parser.add_argument('--audio', choices=('first', 'all', 'none'), default='first')
    parser.add_argument('--fps', help='output CFR (e.g. 24000/1001); default source average rate')
    parser.add_argument('--progress', action='store_true', help='write periodic progress to stderr; JSON report remains on stdout')
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    last_update = 0.
    def update(status):
        nonlocal last_update
        if status['elapsed_seconds'] - last_update >= 2. or status['frames'] == 1:
            print(f"{status['frames']} frames, {status['processing_fps']:.2f} frames/s", file=sys.stderr, flush=True)
            last_update = status['elapsed_seconds']
    try:
        context = json.loads(args.context.read_text(encoding='utf-8')) if args.context else None
        fusion_tile = 128 if args.tile == 0 and args.method in NEURAL_METHODS else args.tile
        report = run(args.input, args.output, config=Config(radius=args.radius, tile=fusion_tile),
                     context=context, crf=args.crf, method=args.method, weights=args.weights,
                     device=args.device, tile=args.tile, halo=args.halo, precision=args.precision,
                     audio=args.audio, fps=args.fps, allow_unvalidated=args.allow_unvalidated,
                     progress=update if args.progress else None)
    except (ValueError, RuntimeError, FileExistsError, OSError) as error:
        parser.exit(2, f'cinemarestore: {error}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'cinemarestore: cancelled; no completed output published\n')
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    main()
