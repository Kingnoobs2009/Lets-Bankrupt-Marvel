"""Check external CLI integration with real media and simulated GPU output."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cinemarestore import external_engines
from cinemarestore.guarded_vsr import video_guard
from cinemarestore.media_contract import inspect_video


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed"
)
class AdapterIntegrationTests(unittest.TestCase):
    def test_padding_crop_audio_and_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, raw, out, preview = (
                root / f"{key}.mp4" for key in ("src", "raw", "out", "preview")
            )
            python = root / "isolated-python"
            python.symlink_to(sys.executable)
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=162x90:rate=8:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=550:duration=1",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    src,
                ],
                check=True,
            )
            run = external_engines.run

            def mock_model(cmd, *, cwd=None):
                if str(cmd[0]) == "ffmpeg":
                    return run(cmd, cwd=cwd)
                self.assertEqual(cmd[0], str(python))
                self.assertEqual(cwd, root)
                self.assertEqual(cmd[cmd.index("--width") + 1], "512")
                self.assertEqual(cmd[cmd.index("--height") + 1], "256")
                run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        cmd[cmd.index("--input") + 1],
                        "-vf",
                        "scale=iw*2:ih*2",
                        "-c:v",
                        "libx264",
                        cmd[cmd.index("--output") + 1],
                    ]
                )

            with patch.object(external_engines, "run", mock_model):
                external_engines.main(
                    [
                        "flashvsr_plus",
                        str(src),
                        str(raw),
                        "--python",
                        str(python),
                        "--upstream",
                        str(root),
                    ]
                )
            report = video_guard(src, raw, out, preview, root / "log.json")
            self.assertEqual(report["counts"]["frames"], 8)
            for path, width in ((raw, 324), (out, 324), (preview, 1296)):
                info = inspect_video(path)
                self.assertEqual(
                    (info.frames, info.fps, info.width, info.height, len(info.audio)),
                    (8, 8, width, 180, 1),
                )
