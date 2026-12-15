"""Media-level contracts: timestamps, exact pixels, transactional output and models."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from cinemarestore.publish import publish_new
from neural.video_pipeline import Config, restore_stream, validate_context
from restore_video import _validate_video, decoded_frames, media_info, probe, run

FFMPEG = bool(shutil.which('ffmpeg') and shutil.which('ffprobe'))


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *map(str, args)], check=True,
                   capture_output=True)


def source_video(path, *, delayed_audio=False, shifted=False, tracks=1):
    args = ['-f', 'lavfi', '-i', 'testsrc2=size=48x32:rate=6:duration=2']
    for i in range(tracks):
        if delayed_audio:
            args += ['-itsoffset', '0.5']
        args += ['-f', 'lavfi', '-i', f'sine=frequency={440+i*220}:sample_rate=16000:duration=1.5']
    args += ['-map', '0:v:0']
    for i in range(tracks):
        args += ['-map', f'{i+1}:a:0']
    args += ['-c:v', 'ffv1', '-pix_fmt', 'bgr0', '-threads', '1', '-c:a', 'pcm_s16le']
    if shifted:
        args += ['-output_ts_offset', '7', '-avoid_negative_ts', 'disabled']
    ffmpeg(*args, path)


def audio_samples(path):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a:0',
                                   '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])
    return np.frombuffer(raw, '<f4')


class StreamContracts(unittest.TestCase):
    def test_wide_gamut_matrix_without_primaries_is_rejected(self):
        for matrix in ('bt2020nc', 'bt2020c'):
            with self.subTest(matrix=matrix), self.assertRaisesRegex(ValueError, 'wide-gamut'):
                _validate_video({'width': 48, 'height': 32, 'avg_frame_rate': '24/1',
                                 'color_space': matrix})

    def test_publication_conflict_preserves_replaced_sidecar(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            staged, sidecar, target = root/'staged', root/'sidecar', root/'video'
            staged.write_text('evidence')
            link = os.link

            def replace_before_commit(source, destination):
                if destination == target:
                    sidecar.unlink()
                    sidecar.symlink_to(staged)
                    raise FileExistsError('conflict')
                link(source, destination)

            with (
                patch('cinemarestore.publish.os.link', side_effect=replace_before_commit),
                self.assertRaises(FileExistsError),
            ):
                publish_new((staged, sidecar), (staged, target))
            self.assertTrue(sidecar.is_symlink())
            self.assertFalse(target.exists())

    def test_falsey_context_is_not_silently_discarded(self):
        frame = np.zeros((32, 48, 3), np.uint8)
        for invalid in ([], '', False, 0):
            with self.assertRaises(ValueError):
                list(restore_stream([frame], context=invalid))
        context = {'cuts': [1]}
        parsed = validate_context(context)
        context['cuts'].append(2)
        self.assertEqual(parsed, {'cuts': [1]})

    def test_neural_stream_is_one_frame_bounded_and_resets_at_cuts(self):
        frames = [np.full((32, 48, 3), 70+i, np.uint8) for i in range(7)]
        pulled, resets = [], []
        class Enhancer:
            def reset(self):
                resets.append(True)
            def enhance(self, rgb):
                return np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
        def source():
            for i, frame in enumerate(frames):
                pulled.append(i)
                yield frame
        for i, (output, metadata) in enumerate(restore_stream(source(), method='fsrcnn-x2',
                                                              enhancer=Enhancer(), context={'cuts': [3]})):
            self.assertEqual(len(pulled), i+1)
            np.testing.assert_array_equal(output[::2, ::2], frames[i])
            self.assertEqual(metadata['source_frames'], [i])
            self.assertEqual(metadata['shot_id'], int(i >= 3))
        self.assertEqual(len(resets), 2)

    def test_temporal_model_uses_bounded_original_frames_with_cut_isolation(self):
        frames = [np.full((32, 48, 3), 70+i, np.uint8) for i in range(9)]
        calls, pulled = [], []
        class Temporal:
            def reset(self):
                pass
            def enhance_window(self, images, anchor):
                calls.append(([int(x[0, 0, 0])-70 for x in images], anchor))
                return np.repeat(np.repeat(images[anchor], 2, axis=0), 2, axis=1)
        def source():
            for i, frame in enumerate(frames):
                pulled.append(i)
                yield frame
        for i, (output, metadata) in enumerate(restore_stream(source(), method='basicvsr-reds4-x2',
                                                              enhancer=Temporal(), context={'cuts': [4]})):
            self.assertLessEqual(len(pulled), min(len(frames), i+3))
            self.assertLessEqual(len(calls[-1][0]), 5)
            self.assertEqual(calls[-1][0][calls[-1][1]], i)
            self.assertTrue(all((j < 4) == (i < 4) for j in metadata['source_frames']))
            np.testing.assert_array_equal(output[::2, ::2], frames[i])
            self.assertTrue(metadata['temporal_model'])
            self.assertIsNone(metadata['effective_samples_mean'])
        with self.assertRaises(ValueError):
            list(restore_stream(frames, method='basicvsr-reds4-x2', enhancer=Temporal(), config=Config(radius=3)))

    def test_invalid_neural_shape_is_rejected(self):
        class Broken:
            def reset(self):
                pass
            def enhance(self, frame):
                return frame.astype(np.float32)
        frame = np.zeros((32, 48, 3), np.uint8)
        with self.assertRaises(ValueError):
            list(restore_stream([frame], method='fsrcnn-x2', enhancer=Broken()))
        with self.assertRaises(ValueError):
            list(restore_stream([frame], method='fsrcnn-x2'))


@unittest.skipUnless(FFMPEG, 'FFmpeg required')
class VideoIOTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_lossless_export_preserves_exact_restored_rgb_and_all_audio(self):
        source, target = self.folder/'source.mkv', self.folder/'output.mkv'
        source_video(source, tracks=2)
        original, _ = probe(source)
        decoded = list(decoded_frames(source, 48, 32, '6', stream_index=original['index']))
        expected = [image for image, _ in restore_stream(decoded, method='bicubic')]
        report = run(source, target, audio='all')
        actual = list(decoded_frames(target, 96, 64, '6'))
        np.testing.assert_array_equal(np.stack(actual), np.stack(expected))
        self.assertEqual(report['frames'], 12)
        self.assertEqual(report['output_audio_tracks'], 2)
        self.assertEqual(report['encoding']['video_codec'], 'ffv1')
        self.assertTrue(report['encoding']['lossless_rgb'])
        self.assertEqual(report['decoded_window_limit'], 1)
        saved = json.loads(target.with_suffix('.report.json').read_text())
        self.assertEqual(saved, report)

    def test_delayed_audio_alignment_survives_absolute_timestamp_shift(self):
        for shifted in (False, True):
            source, target = self.folder/f'source-{shifted}.mkv', self.folder/f'output-{shifted}.mkv'
            source_video(source, delayed_audio=True, shifted=shifted)
            report = run(source, target)
            samples = audio_samples(target)
            onset = int(np.flatnonzero(np.abs(samples) > .01)[0]) / 16000
            self.assertAlmostEqual(onset, .5, delta=.015)
            self.assertAlmostEqual(len(samples) / 16000, 2., delta=.02)
            self.assertEqual(report['source_video_start_seconds'], 7. if shifted else 0.)

    def test_cancellation_and_context_error_leave_no_output_sidecars(self):
        source_video(self.folder/'source.mkv', tracks=0)
        source = self.folder/'source.mkv'
        def cancel(status):
            if status['frames'] == 2:
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            run(source, self.folder/'cancelled.mp4', progress=cancel)
        with self.assertRaises(ValueError):
            run(source, self.folder/'invalid.mp4', context={'cuts': [100]})
        for name in ('cancelled', 'invalid'):
            for suffix in ('.mp4', '.report.json', '.frames.jsonl'):
                self.assertFalse((self.folder/f'{name}{suffix}').exists())
        self.assertEqual(list(self.folder.glob('.cinemarestore-*')), [])

    def test_explicit_audio_drop_and_fractional_cfr(self):
        source_video(self.folder/'source.mkv')
        report = run(self.folder/'source.mkv', self.folder/'output.mp4', audio='none', fps='12/1')
        self.assertEqual(report['fps'], '12')
        self.assertEqual(report['frames'], 24)
        self.assertEqual(report['output_audio_tracks'], 0)
        self.assertEqual(report['audio'], 'disabled explicitly')
        self.assertFalse(report['encoding']['lossless_rgb'])

    def test_overwrite_sidecar_is_protected_before_work(self):
        source_video(self.folder/'source.mkv', tracks=0)
        target = self.folder/'output.mp4'
        trace = target.with_suffix('.frames.jsonl')
        trace.write_text('keep me')
        with self.assertRaises(FileExistsError):
            run(self.folder/'source.mkv', target)
        self.assertEqual(trace.read_text(), 'keep me')
        self.assertFalse(target.exists())

    def test_dangling_output_link_is_not_followed(self):
        source, target = self.folder/'input.mkv', self.folder/'output.mp4'
        source_video(source, tracks=0)
        destination = self.folder/'unrequested.mp4'
        target.symlink_to(destination)
        with self.assertRaises(FileExistsError):
            run(source, target)
        self.assertTrue(target.is_symlink())
        self.assertFalse(destination.exists())
        self.assertFalse(destination.with_suffix('.report.json').exists())

    def test_source_replacement_cannot_mix_video_audio_and_hashes(self):
        source, target = self.folder/'input.mkv', self.folder/'output.mp4'
        source_video(source)
        replacement = self.folder/'replacement.mkv'
        source_video(replacement, tracks=2)

        def replace_source(status):
            if status['frames'] == 1:
                replacement.replace(source)

        with self.assertRaisesRegex(RuntimeError, 'changed during restoration'):
            run(source, target, progress=replace_source)
        self.assertEqual(list(self.folder.iterdir()), [source])

    def test_partial_decode_never_publishes_a_complete_video(self):
        source, target = self.folder/'input.mkv', self.folder/'output.mp4'
        source_video(source, tracks=0)
        with source.open('r+b') as handle:
            handle.truncate(source.stat().st_size // 2)
        # FFmpeg can decode several complete frames and exit 0 while reporting
        # the truncated Matroska stream only through its error log.
        with self.assertRaises((ValueError, RuntimeError)):
            run(source, target)
        with self.assertRaises(ValueError):
            media_info(source, count_frames=True)
        self.assertEqual(list(self.folder.iterdir()), [source])

    def test_neural_missing_weights_fails_before_publication(self):
        source_video(self.folder/'source.mkv', tracks=0)
        with self.assertRaisesRegex(ValueError, 'requires --weights'):
            run(self.folder/'source.mkv', self.folder/'output.mp4', method='fsrcnn-x2')
        self.assertFalse((self.folder/'output.mp4').exists())


if __name__ == '__main__':
    unittest.main()
