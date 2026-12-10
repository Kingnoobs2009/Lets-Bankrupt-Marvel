import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from cinemarestore.cli import main
from cinemarestore.runtime import _tool_check, doctor, profile_video, write_json_exclusive


class RuntimeTests(unittest.TestCase):
    def test_report_publication_refuses_overwrite_and_invalid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "report.json"
            write_json_exclusive(target, {"status": "original"})
            with self.assertRaises(FileExistsError):
                write_json_exclusive(target, {"status": "replacement"})
            self.assertEqual(json.loads(target.read_text()), {"status": "original"})
            with self.assertRaises(ValueError):
                write_json_exclusive(Path(folder) / "nan.json", {"score": float("nan")})
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["report.json"])

    def test_doctor_missing_ffmpeg_cannot_claim_ready(self):
        with mock.patch("cinemarestore.runtime.shutil.which", return_value=None):
            report = doctor()
        self.assertFalse(report["ready"])
        self.assertFalse(report["cpu_ready"])
        self.assertFalse(report["executables"]["ffmpeg"]["available"])

    def test_doctor_cuda_required_is_separate_from_cpu(self):
        with mock.patch("cinemarestore.runtime.cuda_diagnostics", return_value={"available": False}), \
             mock.patch("cinemarestore.runtime._tool_check", return_value={"available": True}), \
             mock.patch("cinemarestore.runtime._dependency_check", return_value={"available": True}):
            report = doctor(require_cuda=True)
        self.assertTrue(report["cpu_ready"])
        self.assertFalse(report["ready"])

    def test_ffmpeg_encoder_probe_failure_does_not_pass_doctor(self):
        version = subprocess.CompletedProcess(["ffmpeg", "-version"], 0, stdout="ffmpeg version example\n")
        with mock.patch("cinemarestore.runtime.shutil.which", return_value="/test/ffmpeg"), \
             mock.patch("cinemarestore.runtime.subprocess.run", side_effect=[version, subprocess.TimeoutExpired("ffmpeg", 15)]):
            result = _tool_check("ffmpeg")
        self.assertFalse(result["available"])
        self.assertIn("error", result)

    def test_cuda_request_never_falls_back_to_cpu(self):
        for method in ("realesrgan-x2plus", "basicvsr-reds4-x2"):
            with mock.patch("cinemarestore.runtime.importlib.import_module") as importer:
                importer.return_value.cuda.is_available.return_value = False
                with self.assertRaisesRegex(RuntimeError, "CUDA requested but unavailable"):
                    profile_video("missing.mp4", "missing-output.mp4", device="cuda", method=method)
        with self.assertRaisesRegex(ValueError, "CUDA-capable"):
            profile_video("missing.mp4", "missing-output.mp4", device="cuda", method="bicubic")

    def test_profile_budget_and_paths_are_validated_before_work(self):
        with self.assertRaises(ValueError):
            profile_video("in.mp4", "out.mp4", vram_budget_gib=float("nan"))
        with self.assertRaises(ValueError):
            profile_video("in.mp4", "out.mp4", profile_path="out.mp4")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "out.mp4"
            target.with_suffix(".profile.json").write_text("already measured")
            with self.assertRaises(FileExistsError):
                profile_video("missing.mp4", target)
            self.assertFalse(target.exists())

    def test_cli_invalid_preset_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as folder:
            preset = Path(folder) / "preset.json"
            preset.write_text(json.dumps({"schema_version": 1, "device": "pretend-gpu"}))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                code = main(["profile", "in.mp4", "out.mp4", "--preset", str(preset)])
            self.assertEqual(code, 2)
            self.assertIn("unsupported preset device", errors.getvalue())

    def test_installed_model_list_never_fetches_weights(self):
        with mock.patch("neural.model_registry.fetch_model") as fetch, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["models"])
        self.assertEqual(code, 0)
        fetch.assert_not_called()
        registry = json.loads(output.getvalue())
        self.assertIn("fsrcnn-x2", registry)
        self.assertEqual(len(registry["fsrcnn-x2"]["sha256"]), 64)

    def test_profile_can_request_full_frame_neural_reference(self):
        with mock.patch("cinemarestore.runtime.profile_video", return_value={"allocator_budget_passed": None}) as profile, \
             contextlib.redirect_stdout(io.StringIO()):
            code = main(["profile", "in.mp4", "out.mkv", "--method", "fsrcnn-x2", "--tile", "0"])
        self.assertEqual(code, 0)
        self.assertEqual(profile.call_args.kwargs["tile"], 0)
        self.assertGreater(profile.call_args.kwargs["config"].tile, 0)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_cpu_profile_produces_video_and_measured_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                            "testsrc2=size=64x48:rate=2:duration=1", "-c:v", "libx264",
                            "-threads", "1", str(source)], check=True)
            report = profile_video(source, output)
            self.assertEqual(report["frames"], 2)
            self.assertEqual(report["output_dimensions"], [128, 96])
            self.assertEqual(report["device"], "cpu")
            self.assertIsNone(report["cuda"])
            self.assertIsNone(report["allocator_budget_passed"])
            self.assertGreater(report["elapsed_seconds"], 0)
            self.assertGreater(report["end_to_end_frames_per_second"], 0)
            self.assertEqual(len(report["output_sha256"]), 64)
            self.assertEqual(json.loads(output.with_suffix(".profile.json").read_text()), report)
            with self.assertRaises(FileExistsError):
                profile_video(source, output)


if __name__ == "__main__":
    unittest.main()
