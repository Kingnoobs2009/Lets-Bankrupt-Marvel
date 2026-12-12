"""Adapter tests run real FFmpeg, with a CPU stand-in for FastVR only."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from cinemarestore import fastvr_backend
from cinemarestore.adaptive_restoration import _external
from cinemarestore.media_contract import inspect_video


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required"
)
class FastVRTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.mp4"
        self.output = self.root / "output.mp4"
        self.python = self.root / "venv python"
        self.python.symlink_to(sys.executable)
        self.config = {
            "python": str(self.python),
            "checkpoint": str(self.root),
            "low_memory": "off",
        }
        self.argv = [
            str(self.source),
            str(self.output),
            "--python",
            str(self.python),
            "--checkpoint",
            str(self.root),
        ]
        self.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x72:rate=24000/1001",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=480:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "1:a",
            "-frames:v",
            "9",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            self.source,
        )

    @staticmethod
    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], check=True)

    def render(self, source, directory, args):
        result = directory / "render.mp4"
        self.ffmpeg(
            "-i", source, "-an", "-vf", "scale=iw*2:ih*2", "-c:v", "libx264", result
        )
        return result

    def test_controller_keeps_fractional_rate_and_both_audio_tracks(self):
        with patch.object(fastvr_backend, "_render", side_effect=self.render):
            _external("fastvr", self.source, self.output, self.config)
        video = inspect_video(self.output)
        self.assertEqual((video.width, video.height, video.frames), (256, 144, 9))
        self.assertEqual(video.fps, Fraction(24000, 1001))
        self.assertEqual(len(video.audio), 2)
        for audio in video.audio:
            self.assertEqual(audio["codec_name"], "aac")
            self.assertAlmostEqual(
                float(audio["duration"]), 9 / float(video.fps), delta=0.03
            )

    def test_uses_virtualenv_and_rejects_multiple_results(self):
        def fake(command, *, check):
            self.assertTrue(check)
            self.assertEqual(command[0], str(self.python))
            self.assertEqual(command[command.index("--low_memory") + 1], "off")
            folder = Path(command[command.index("--output_dir") + 1])
            for name in ("a.mp4", "b.mp4"):
                (folder / name).touch()

        # Isolate only the adapter's runner, leaving all probes real.
        with patch.object(fastvr_backend, "subprocess") as runner:
            runner.run.side_effect = fake
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                fastvr_backend.main(self.argv + ["--low-memory", "off"])
        self.assertFalse(self.output.exists())

    def test_bad_geometry_or_timing_cannot_publish(self):
        for options in (
            ["-vf", "scale=128:72"],
            ["-vf", "scale=256:144", "-frames:v", "8"],
            ["-vf", "scale=256:144,setpts=2*PTS", "-r", "12000/1001"],
        ):

            def wrong(source, directory, args, options=options):
                result = directory / "wrong.mp4"
                self.ffmpeg("-i", source, "-an", *options, result)
                return result

            with (
                self.subTest(options=options),
                patch.object(fastvr_backend, "_render", wrong),
            ):
                with self.assertRaises(ValueError):
                    fastvr_backend.main(self.argv)
                self.assertFalse(self.output.exists())

    def test_concurrent_writer_wins(self):
        def race(*args):
            self.output.write_bytes(b"keep")
            return self.render(*args)

        with (
            patch.object(fastvr_backend, "_render", race),
            self.assertRaises(FileExistsError),
        ):
            fastvr_backend.main(self.argv)
        self.assertEqual(self.output.read_bytes(), b"keep")
        self.assertFalse(list(self.root.glob(".fastvr-*")))
