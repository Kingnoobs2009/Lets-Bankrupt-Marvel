import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from neural.video_pipeline import Config, aligned_evidence, restore_stream, restore_window, validate_context
from restore_video import run


class VideoTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.rng = np.random.default_rng(42)
        self.frame = cv2.GaussianBlur(self.rng.integers(30, 220, (64, 96, 3), dtype=np.uint8), (0, 0), 1.)

    def test_duplicates_and_nonmutation(self):
        frames = np.stack([self.frame] * 5)
        before = frames.copy()
        output, metadata = restore_window(frames, 2, list(range(5)))
        expected = np.rint(np.clip(cv2.resize(self.frame.astype('f') / 255, None, fx=2, fy=2,
                                             interpolation=cv2.INTER_CUBIC), 0, 1) * 255).astype(np.uint8)
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(frames, before)
        self.assertEqual(metadata['source_frames'], [2])
        self.assertEqual(metadata['effective_samples_mean'], 1.)

    def test_stream_is_bounded_and_matches_isolated_shots(self):
        frames = [np.clip(self.frame.astype(int) + i, 0, 255).astype(np.uint8) for i in range(12)]
        pulled = []
        def source():
            for i, frame in enumerate(frames):
                pulled.append(i)
                yield frame
        context = {'cuts': [6], 'segments': [{'start_frame': 0, 'end_frame': 12, 'scene_id': 'same-location'}]}
        results = []
        for i, result in enumerate(restore_stream(source(), context=context)):
            self.assertLessEqual(len(pulled), min(len(frames), i + 3))
            results.append(result)
        separated = list(restore_stream(frames[:6])) + list(restore_stream(frames[6:]))
        for i, ((output, metadata), (expected, _)) in enumerate(zip(results, separated)):
            np.testing.assert_array_equal(output, expected)
            self.assertEqual(metadata['shot_id'], i // 6)
            self.assertTrue(all(j // 6 == i // 6 for j in metadata['source_frames']))
            self.assertEqual(metadata['scene_id'], 'same-location')
        self.assertEqual(len(results), len(frames))

    def test_radius_zero_single_frame_and_automatic_cut(self):
        frames = [self.frame, 255 - self.frame, np.zeros_like(self.frame)]
        result = list(restore_stream(frames, config=Config(radius=0), context={'cuts': [1]}))
        self.assertEqual([m['source_frames'] for _, m in result], [[0], [1], [2]])
        self.assertEqual([m['shot_id'] for _, m in result], [0, 1, 2])
        self.assertEqual(len(list(restore_stream([self.frame]))), 1)

    def test_bicubic_path_never_uses_neighbor_pixels(self):
        frames = [self.frame, np.roll(self.frame, 3, axis=1), self.frame + np.uint8(2)]
        output = list(restore_stream(frames, method='bicubic'))
        for i, (image, metadata) in enumerate(output):
            isolated = next(restore_stream([frames[i]], method='bicubic'))[0]
            np.testing.assert_array_equal(image, isolated)
            self.assertEqual(metadata['source_frames'], [i])

    def test_occlusion_and_motion_confidence(self):
        moved = cv2.warpAffine(self.frame, np.float32([[1, 0, 2.3], [0, 1, -1.7]]), (96, 64),
                               borderMode=cv2.BORDER_REFLECT)
        moved[20:40, 35:55] = 0
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        aligned, weight = aligned_evidence(self.frame, moved, flow, Config())
        self.assertGreater(float(weight[10:20, 10:25].mean()), float(weight[24:35, 38:49].mean()))
        self.assertLess(float(np.abs(aligned[10:20, 10:25] - self.frame[10:20, 10:25] / 255).mean()), .04)

    def test_scene_ranges_and_invalid_inputs(self):
        for context in ({'cuts': [-1]}, {'cuts': [2, 1]}, {'segments': [dict(start_frame=2, end_frame=1, scene_id='a')]},
                        {'segments': [dict(start_frame=0, end_frame=2, scene_id='')]}, {'unknown': 1}):
            with self.assertRaises(ValueError):
                validate_context(context)
        with self.assertRaises(ValueError):
            Config(radius=10)
        with self.assertRaises(ValueError):
            list(restore_stream([self.frame, self.frame[:32]]))
        context = {'segments': [dict(start_frame=1, end_frame=3, scene_id='kitchen', description='night')]}
        result = list(restore_stream([self.frame] * 4, context=context))
        self.assertEqual([m['shot_id'] for _, m in result], [0, 1, 1, 2])
        self.assertEqual(result[1][1]['description'], 'night')

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
    def test_video_audio_export_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / 'source.mp4', Path(folder) / 'restored.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=96x64:rate=6:duration=1',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-c:v', 'libx264',
                            '-threads', '1', '-c:a', 'aac', '-shortest', str(source)], check=True)
            report = run(source, target, config=Config(radius=1), method='scene-fusion')
            self.assertEqual(report['frames'], 6)
            self.assertEqual(report['output_dimensions'], [192, 128])
            self.assertEqual(report['audio'], 'first track transcoded to AAC')
            trace = [json.loads(line) for line in target.with_suffix('.frames.jsonl').read_text().splitlines()]
            self.assertEqual(len(trace), 6)
            with self.assertRaises(FileExistsError):
                run(source, target)
            invalid = Path(folder) / 'invalid.mp4'
            with self.assertRaises(ValueError):
                run(source, invalid, context={'cuts': [99]})
            self.assertFalse(invalid.exists())
            self.assertFalse(invalid.with_suffix('.report.json').exists())


if __name__ == '__main__':
    unittest.main()
