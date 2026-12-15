import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from benchmark.evaluate_video import (
    METRICS,
    assert_contract,
    bootstrap_deltas,
    evaluate_frames,
    evaluate_manifest,
    paired_frames,
    probe_video,
    raw_frames,
    timestamp_tolerances,
    timestamps,
    validate_manifest,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        rng = np.random.default_rng(42)
        self.image = rng.integers(30, 220, (40, 64, 3), dtype=np.uint8)
        self.frames = [np.roll(self.image, i * 2, axis=1) for i in range(5)]

    def manifest(self):
        return {"schema_version": 1, "split": "test", "selection_frozen": True,
                "clips": [{"id": "clip-1", "group": "scene-1", "scope": "synthetic",
                           "reference": "reference.mkv", "baseline": "baseline.mkv",
                           "candidate": "candidate.mkv", "cuts": []}]}

    def test_identity_has_zero_spatial_and_temporal_errors(self):
        for frames in (self.frames, [np.full_like(self.image, 80)] * 4):
            report = evaluate_frames([(x, x, x) for x in frames])
            self.assertEqual(report["frames"], len(frames))
            self.assertGreater(report["motion_visible_pixels"], 0)
            for role in ("baseline", "candidate"):
                for metric, score in report["methods"][role].items():
                    self.assertEqual(score, 120. if metric == "psnr_db" else 1. if metric == "ssim" else 0.)

    def test_freezing_moving_video_is_not_a_temporal_improvement(self):
        report = evaluate_frames([(frame, frame, self.frames[0]) for frame in self.frames])
        baseline, candidate = [report["methods"][role] for role in ("baseline", "candidate")]
        self.assertEqual(baseline["temporal_reference_mae"], 0.)
        self.assertEqual(baseline["motion_compensated_reference_mae"], 0.)
        self.assertGreater(candidate["temporal_reference_mae"], .01)
        self.assertGreater(candidate["motion_compensated_reference_mae"], .01)
        self.assertLess(candidate["psnr_db"], baseline["psnr_db"])

    def test_isoluminant_color_shift_is_visible_to_color_metrics(self):
        reference = np.full_like(self.image, 80)
        # 0.299*4 + 0.587*(-10) + 0.114*41 = 0: a color error can evade luma.
        candidate = (reference.astype(np.int16) + np.array([4, -10, 41])).astype(np.uint8)
        result = evaluate_frames([(reference, reference, candidate)])
        metrics = result["methods"]["candidate"]
        self.assertLess(metrics["luma_mae"], 1e-6)
        self.assertAlmostEqual(metrics["rgb_mae"], 55 / 765, places=7)
        self.assertAlmostEqual(metrics["chroma_mae"], 55 / 765, places=7)
        self.assertEqual(result["methods"]["baseline"]["rgb_mae"], 0.)

    def test_declared_cuts_exclude_transition_and_no_motion_pairs_is_explicit(self):
        dark, light = np.full_like(self.image, 50), np.full_like(self.image, 180)
        wrong_light = np.full_like(self.image, 200)
        triplets = [(dark, dark, dark), (dark, dark, dark),
                    (light, light, wrong_light), (light, light, wrong_light)]
        with_cut = evaluate_frames(triplets, cuts=[2])
        without_cut = evaluate_frames(triplets)
        self.assertEqual(with_cut["temporal_pairs"], 2)
        self.assertEqual(with_cut["methods"]["candidate"]["temporal_reference_mae"], 0.)
        self.assertGreater(without_cut["methods"]["candidate"]["temporal_reference_mae"], 0.)
        single = evaluate_frames([(dark, dark, dark)])
        self.assertIsNone(single["methods"]["candidate"]["temporal_reference_mae"])
        self.assertIsNone(single["methods"]["candidate"]["motion_compensated_reference_mae"])
        self.assertIsNone(single["motion_visibility_fraction"])
        with self.assertRaises(ValueError):
            evaluate_frames(triplets, cuts=[4])

    def test_metric_symmetry_and_reference_visibility_independence(self):
        bad = [np.roll(frame, 3, axis=1) for frame in self.frames]
        first = evaluate_frames(list(zip(self.frames, self.frames, bad)))
        second = evaluate_frames(list(zip(self.frames, bad, self.frames)))
        self.assertEqual(first["methods"]["baseline"], second["methods"]["candidate"])
        self.assertEqual(first["methods"]["candidate"], second["methods"]["baseline"])
        self.assertEqual(first["motion_visibility_fraction"], second["motion_visibility_fraction"])

    def test_bootstrap_groups_related_clips_and_does_not_invent_single_clip_interval(self):
        def row(group, delta):
            return {"group": group, "methods": {"baseline": {m: 1. for m in METRICS},
                                                "candidate": {m: 1. + delta for m in METRICS}}}
        rows = [row("same-scene", 1.), row("same-scene", 1.), row("independent-scene", 3.)]
        first = bootstrap_deltas(rows, samples=200, seed=7)
        second = bootstrap_deltas(rows, samples=200, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["psnr_db"]["candidate_minus_baseline"], 2.)
        self.assertEqual(first["psnr_db"]["independent_groups"], 2)
        self.assertEqual(first["psnr_db"]["clips_used"], 3)
        one = bootstrap_deltas(rows[:2], samples=100)
        self.assertIsNone(one["psnr_db"]["bootstrap_95_percent_interval"])

    def test_manifest_rejects_split_leakage_and_ambiguous_evidence(self):
        good = self.manifest()
        self.assertEqual(validate_manifest(good), good)
        variants = []
        for field, value in (("split", "train"), ("selection_frozen", "true"),
                             ("schema_version", True), ("training_groups", ["scene-1"]),
                             ("selection_groups", ["scene-1"])):
            bad = copy.deepcopy(good)
            bad[field] = value
            variants.append(bad)
        bad = copy.deepcopy(good)
        bad["clips"].append(copy.deepcopy(bad["clips"][0]))
        variants.append(bad)
        for field, value in (("scope", "unknown"), ("cuts", [3, 2]), ("cuts", [True]), ("group", "")):
            bad = copy.deepcopy(good)
            bad["clips"][0][field] = value
            variants.append(bad)
        for bad in variants:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_manifest(bad)

    def test_dimensions_rate_and_color_contracts_fail_closed(self):
        reference = {"width": 64, "height": 40, "fps": "24", "sample_aspect_ratio": "1",
                     "color_range": "tv", "color_space": "bt709", "color_transfer": "bt709",
                     "color_primaries": "bt709"}
        metadata = {role: dict(reference) for role in ("reference", "baseline", "candidate")}
        assert_contract(metadata)
        for field, value in (("width", 80), ("height", 42), ("fps", "25"),
                             ("sample_aspect_ratio", "2"), ("color_space", "smpte170m")):
            bad = copy.deepcopy(metadata)
            bad["candidate"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                assert_contract(bad)
        with self.assertRaises(ValueError):
            evaluate_frames([(self.image, self.image, self.image[:30])])
        with self.assertRaises(ValueError):
            evaluate_frames([])

    def test_explicit_active_image_roi_excludes_letterbox_without_resizing(self):
        reference = np.pad(self.image, ((12, 12), (0, 0), (0, 0)))
        candidate = reference.copy()
        candidate[:10] = 100
        report = evaluate_frames([(reference, reference, candidate)], roi=[0, 12, 64, 40])
        self.assertEqual(report["dimensions"], [64, 64])
        self.assertEqual(report["evaluation_dimensions"], [64, 40])
        self.assertEqual(report["methods"]["candidate"]["luma_mae"], 0.)
        full = evaluate_frames([(reference, reference, candidate)])
        self.assertGreater(full["methods"]["candidate"]["luma_mae"], 0.)
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluate_frames([(reference, reference, candidate)], roi=[0, 30, 64, 40])

    def test_conflicting_rotation_fields_do_not_cancel_a_display_transform(self):
        with tempfile.NamedTemporaryFile() as source:
            stream = {"width": 64, "height": 40, "avg_frame_rate": "24/1", "time_base": "1/1000",
                      "tags": {"rotate": "90"}, "side_data_list": [{"rotation": -90}]}
            response = subprocess.CompletedProcess([], 0, stdout=json.dumps({"streams": [stream]}))
            with patch("benchmark.evaluate_video.subprocess.run", return_value=response):
                with self.assertRaisesRegex(ValueError, "orientation"):
                    probe_video(source.name)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_video_manifest_reads_native_frames_and_protects_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_video(root / "reference.mkv")
            shutil.copyfile(root / "reference.mkv", root / "baseline.mkv")
            shutil.copyfile(root / "reference.mkv", root / "candidate.mkv")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(self.manifest()))
            output = root / "evaluation.json"
            result = evaluate_manifest(manifest, output, bootstrap_samples=100)
            self.assertEqual(result["rows"][0]["frames"], 5)
            self.assertEqual(result["scope_counts"], {"real": 0, "synthetic": 1})
            self.assertTrue(result["rows"][0]["identical_file_comparison"])
            self.assertEqual(result["release_decision"], "not made by this evaluator")
            self.assertEqual(json.loads(output.read_text())["paired_deltas"]["luma_mae"]["candidate_minus_baseline"], 0.)
            with self.assertRaises(FileExistsError):
                evaluate_manifest(manifest, output, bootstrap_samples=100)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_truncated_input_cannot_be_scored_as_a_shorter_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "incomplete.mkv"
            self.write_video(source)
            metadata = probe_video(source)
            with source.open("r+b") as handle:
                handle.truncate(source.stat().st_size // 2)
            with self.assertRaises(RuntimeError):
                list(timestamps(source))
            with self.assertRaises(RuntimeError):
                list(raw_frames(source, metadata))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_native_video_frame_count_mismatch_fails_without_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_video(root / "reference.mkv")
            shutil.copyfile(root / "reference.mkv", root / "baseline.mkv")
            self.write_video(root / "candidate.mkv", count=4)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(self.manifest()))
            output = root / "evaluation.json"
            with self.assertRaisesRegex(ValueError, "counts differ"):
                evaluate_manifest(manifest, output, bootstrap_samples=100)
            self.assertFalse(output.exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_pts_validation_does_not_rely_on_supplied_average_rate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.write_video(root / "reference.mkv")
            # Move an inner PTS. Some VFR containers have no average-rate tag;
            # supply identical rate metadata here to isolate PTS validation.
            self.write_video(root / "candidate.mkv", timestamp_filter="settb=1/1000,setpts=PTS+if(eq(N\\,2)\\,100\\,0)")
            reference = probe_video(root / "reference.mkv")
            paths = {"reference": root / "reference.mkv", "baseline": root / "reference.mkv",
                     "candidate": root / "candidate.mkv"}
            metadata = {role: dict(reference) for role in ("reference", "baseline", "candidate")}
            with self.assertRaisesRegex(ValueError, "timelines differ"):
                list(paired_frames(paths, metadata))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_fractional_cfr_cross_container_clock_rounding_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, codec in (("reference.mkv", "ffv1"), ("candidate.mp4", "libx264")):
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                "testsrc2=size=64x48:rate=24000/1001:duration=0.3", "-c:v", codec,
                                "-threads", "1", str(root / name)], check=True, capture_output=True)
            paths = {"reference": root / "reference.mkv", "baseline": root / "reference.mkv",
                     "candidate": root / "candidate.mp4"}
            metadata = {role: probe_video(path) for role, path in paths.items()}
            assert_contract(metadata)
            self.assertNotEqual(metadata["reference"]["time_base"], metadata["candidate"]["time_base"])
            self.assertEqual(len(list(paired_frames(paths, metadata))), 8)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_nonzero_origin_rounding_does_not_create_false_timestamp_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "original.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=64x48:rate=24000/1001:duration=0.3", "-c:v", "libx264",
                            "-threads", "1", str(original)], check=True, capture_output=True)
            # Shift packet clocks by 13/24000 seconds before each muxer rounds.
            # MKV then starts at 1 ms; MP4 may normalize its origin via edit list.
            for name in ("reference.mkv", "candidate.mp4"):
                subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-i", str(original),
                                "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "setts=pts=PTS+13:dts=DTS+13",
                                "-avoid_negative_ts", "disabled", str(root / name)], check=True, capture_output=True)
            paths = {"reference": root / "reference.mkv", "baseline": root / "reference.mkv",
                     "candidate": root / "candidate.mp4"}
            metadata = {role: probe_video(path) for role, path in paths.items()}
            assert_contract(metadata)
            self.assertGreater(list(timestamps(paths["reference"]))[0], 0)
            self.assertEqual(len(list(paired_frames(paths, metadata))), 8)
            coarse = copy.deepcopy(metadata)
            coarse["reference"]["time_base"] = "1/2"
            with self.assertRaisesRegex(ValueError, "too coarse"):
                timestamp_tolerances(coarse)

    def write_video(self, path, count=5, timestamp_filter=None):
        args = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x40",
                "-r", "5", "-i", "pipe:0"]
        if timestamp_filter:
            args += ["-vf", timestamp_filter]
        args += ["-fps_mode", "passthrough", "-c:v", "ffv1", "-threads", "1", str(path)]
        subprocess.run(args, input=b"".join(frame.tobytes() for frame in self.frames[:count]),
                       capture_output=True, check=True)


if __name__ == "__main__":
    unittest.main()
