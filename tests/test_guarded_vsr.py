"""CPU-only contract tests for the GitHub opt-in guarded VSR adapter."""

import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cinemarestore.guarded_vsr import guarded_frame, metadata, protected, video_guard


class GuardedVSRTests(unittest.TestCase):
    def test_no_overprocessed_or_destroyed_frames(self):
        low = np.zeros((24, 32, 3), dtype=np.uint8)
        cv2.rectangle(low, (8, 6), (26, 19), (180, 130, 90), -1)
        good = cv2.resize(low, (64, 48), interpolation=cv2.INTER_CUBIC)
        result, alpha, reason = guarded_frame(low, good)
        self.assertEqual(result.shape, good.shape)
        self.assertGreaterEqual(alpha, 0)
        self.assertLessEqual(alpha, 0.55)
        self.assertLessEqual(float(np.abs(result.astype(float) - good).mean()), 3)
        destroyed = np.full_like(good, 255)
        rescued, amount, reason = guarded_frame(low, destroyed)
        self.assertEqual(amount, 0)
        self.assertEqual(reason, "fidelity_or_sharpening")
        self.assertTrue(np.array_equal(rescued, good))

    def test_dialogue_boundaries(self):
        g = {
            "segments": [
                {"start": 0.0, "end": 0.5, "restoration": {"preserve_lips": True}}
            ],
            "onscreen_text": [{"time": 1.5}],
        }
        self.assertTrue(protected(g, 0, "6"))
        self.assertFalse(protected(g, 3, "6"))
        self.assertTrue(protected(g, 9, "6"))

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required"
    )
    def test_full_moving_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source.mp4"
            candidate = root / "candidate.mp4"
            output = root / "safe.mp4"
            comparison = root / "four_panel.mp4"
            report = root / "report.json"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x90:rate=6",
                    "-frames:v",
                    "8",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(source),
                    "-vf",
                    "scale=320:180:flags=bicubic",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(candidate),
                ],
                check=True,
            )
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            result = video_guard(
                source,
                candidate,
                output,
                comparison,
                report,
                guidance={
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 0.33,
                            "restoration": {"preserve_lips": True},
                        }
                    ]
                },
            )
            self.assertEqual(result["counts"]["frames"], 8)
            self.assertGreater(result["counts"]["protected"], 0)
            self.assertEqual(metadata(output), (320, 180, 8, "6"))
            self.assertEqual(metadata(comparison), (1280, 180, 8, "6"))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
            self.assertTrue(report.is_file())
            with self.assertRaises(FileExistsError):
                video_guard(source, candidate, output, comparison, report)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required"
    )
    def test_fails_closed_on_missing_frames(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / "a.mp4"
            b = root / "b.mp4"
            for path, scale, frames in ((a, 160, 8), (b, 320, 7)):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"testsrc2=size={scale}x{int(scale * 90 / 160)}:rate=6",
                        "-frames:v",
                        str(frames),
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(path),
                    ],
                    check=True,
                )
            with self.assertRaises(ValueError):
                video_guard(
                    a, b, root / "out.mp4", root / "cmp.mp4", root / "report.json"
                )


if __name__ == "__main__":
    unittest.main()
