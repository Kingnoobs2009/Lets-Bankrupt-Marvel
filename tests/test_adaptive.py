import json
import pathlib
import subprocess
import tempfile
import unittest

from cinemarestore.adaptive_restoration import (
    execute_plan,
    ffprobe,
    plan_scenes,
    write_plan,
)

INFO = {"fps": "24", "frames": 240, "width": 640, "height": 360}


class ControllerTests(unittest.TestCase):
    def test_safe_default(self):
        scenes = plan_scenes({}, INFO)
        self.assertEqual(scenes[0].engine, "bicubic")

    def test_no_unapproved_neural_engine(self):
        scenes = plan_scenes({}, INFO, allowed=("bicubic", "seedvr2"))
        self.assertEqual(scenes[0].engine, "bicubic")

    def test_optin_normal_scene(self):
        scenes = plan_scenes({}, INFO, allowed=("bicubic", "flashvsr_plus"))
        self.assertEqual(scenes[0].engine, "flashvsr_plus")

    def test_energetic_speech_protects_lips(self):
        guidance = {
            "segments": [
                {
                    "start": 0,
                    "end": 4,
                    "speech_rate_wps": 2,
                    "delivery_cue": "energetic",
                }
            ]
        }
        plans = plan_scenes(
            guidance,
            INFO,
            scene_frames=[0, 120, 240],
            allowed=("bicubic", "seedvr2"),
            primary="seedvr2",
        )
        self.assertEqual([p.engine for p in plans], ["bicubic", "seedvr2"])
        self.assertEqual(plans[0].profile, "motion_safe")

    def test_speech_ending_exactly_at_cut_does_not_protect_next_scene(self):
        guidance = {"segments": [{"start": 0, "end": 5, "delivery_cue": "energetic"}]}
        plans = plan_scenes(
            guidance,
            INFO,
            scene_frames=[0, 120, 240],
            allowed=("bicubic", "seedvr2"),
            primary="seedvr2",
        )
        self.assertEqual([p.engine for p in plans], ["bicubic", "seedvr2"])

    def test_fast_speech_protects_lips(self):
        guidance = {
            "segments": [
                {
                    "start": 0,
                    "end": 4,
                    "speech_rate_wps": 4.0,
                    "delivery_cue": "neutral",
                }
            ]
        }
        self.assertEqual(
            plan_scenes(
                guidance, INFO, allowed=("bicubic", "fastvr"), primary="fastvr"
            )[0].engine,
            "bicubic",
        )

    def test_ocr_guard(self):
        guidance = {
            "onscreen_text": [
                {
                    "time": 5.5,
                    "text": "Warning",
                    "box": [[0, 0], [1, 0], [1, 1], [0, 1]],
                }
            ]
        }
        plans = plan_scenes(
            guidance,
            INFO,
            scene_frames=[0, 120, 240],
            allowed=("bicubic", "seedvr2"),
            primary="seedvr2",
        )
        self.assertEqual(plans[1].engine, "bicubic")
        self.assertTrue(plans[1].protected_text)

    def test_bad_cut_boundaries(self):
        for cuts in (
            [1, 240],
            [0, 100, 99, 240],
            [0, 240, 240],
            [0, 120],
            [0, True, 240],
        ):
            with self.subTest(cuts=cuts), self.assertRaises(ValueError):
                plan_scenes({}, INFO, scene_frames=cuts)

    def test_prevent_bad_engines(self):
        for engines in ((), ("fastvr",), ("bicubic", "untrusted")):
            with self.subTest(engines=engines), self.assertRaises(ValueError):
                plan_scenes({}, INFO, allowed=engines)

    def test_roundtrip_plan(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "plan.json"
            write_plan(plan_scenes({}, INFO), p, INFO)
            d = json.loads(p.read_text())
            self.assertEqual(d["metadata"]["frames"], 240)
            self.assertEqual(d["scenes"][0]["end_frame"], 240)

    def test_real_ffmpeg_bicubic_if_installed(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            src = td / "src.mp4"
            out = td / "out.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=64x36:rate=6:duration=2",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(src),
                    ],
                    check=True,
                )
            except (FileNotFoundError, subprocess.CalledProcessError):
                self.skipTest("ffmpeg with libx264 unavailable")
            info = ffprobe(src)
            self.assertEqual(info["frames"], 12)
            plan = plan_scenes({}, info)
            execute_plan(src, out, plan, info)
            verified = ffprobe(out)
            self.assertEqual((verified["width"], verified["height"]), (128, 72))
            self.assertEqual(verified["frames"], 12)
            self.assertEqual(verified["fps"], "6")
            with self.assertRaises(ValueError):
                execute_plan(src, out, plan, info)

    def test_multi_scene_exact_frame_counts(self):
        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            src = td / "src.mp4"
            out = td / "out.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=size=64x36:rate=6:duration=2",
                        "-c:v",
                        "libx264",
                        str(src),
                    ],
                    check=True,
                )
            except (FileNotFoundError, subprocess.CalledProcessError):
                self.skipTest("ffmpeg unavailable")
            info = ffprobe(src)
            plan = plan_scenes({}, info, scene_frames=[0, 4, 9, 12])
            execute_plan(src, out, plan, info)
            self.assertEqual(ffprobe(out)["frames"], 12)


class SceneDetectionTests(unittest.TestCase):
    def test_scene_cut_detection(self):
        from cinemarestore.adaptive_restoration import detect_scene_frames

        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            a, b = td / "black.mp4", td / "white.mp4"
            joined = td / "joined.mp4"
            for path, color in ((a, "black"), (b, "white")):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c={color}:s=64x36:r=8:d=2",
                        "-c:v",
                        "libx264",
                        str(path),
                    ],
                    check=True,
                )
            manifest = td / "list.txt"
            manifest.write_text("file '" + str(a) + "'\nfile '" + str(b) + "'\n")
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(manifest),
                    "-c",
                    "copy",
                    str(joined),
                ],
                check=True,
            )
            info = ffprobe(joined)
            self.assertEqual(info["frames"], 32)
            cuts = detect_scene_frames(joined, info, threshold=0.15)
            self.assertEqual(cuts, [0, 16, 32])


if __name__ == "__main__":
    unittest.main()
