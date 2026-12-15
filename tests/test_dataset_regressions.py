"""Small offline regression cases for dataset curation and reproducibility."""

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock, patch

from cinemarestore.dataset_annotations import clean_text, validate_weak_labels
from cinemarestore.dataset_forge import (
    DEFAULT_COVERAGE,
    approvals_map,
    audit_existing,
    discover,
    forge,
    read_jsonl,
    reference_pair,
)
from cinemarestore.dataset_quality import _decoded_clock, run, video_probe
from cinemarestore.dataset_sources import FetchRejected, PoliteClient, license_id
from cinemarestore.dataset_synthetic import build_pair


class DatasetPolicyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_invalid_approval_documents_and_field_types(self):
        path = self.root / "approvals.json"
        record = {
            "reviewer": "reviewer",
            "source_id": "commons:7",
            "license_id": "CC-BY-3.0",
            "rights_checked": True,
            "people_voice_checked": True,
            "training_use_ok": True,
        }
        for invalid in (
            None,
            ["approvals"],
            {"approvals": [dict(record, license_id=[])]},
            {"approvals": [dict(record, source_id=" ")]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                path.write_text(json.dumps(invalid))
                approvals_map(path)

    def test_license_requires_the_actual_authority(self):
        for authority in (
            "name@creativecommons.org",
            "creativecommons.org:123",
            "[invalid",
        ):
            with self.subTest(authority=authority):
                self.assertEqual(
                    license_id(f"https://{authority}/licenses/by/3.0/"), "UNKNOWN"
                )

    def test_manifest_review_license_and_synthetic_leakage(self):
        for name in ("input", "reference"):
            (self.root / name).touch()
        row = {
            "source_id": "commons:1",
            "id": "clip",
            "origin": "commons",
            "split": "val",
            "input": "input",
            "reference": "reference",
            "people_voice_reviewed": True,
            "license_id": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        }
        for overrides, reason in (
            ({"license_id": "CC0-1.0"}, "invalid_license"),
            ({"people_voice_reviewed": False}, "missing_review"),
            ({"origin": "synthetic"}, "synthetic_holdout_leakage"),
            ({"origin": "unknown"}, "unknown_origin"),
            ({"evaluation_use": "train_only"}, "train_only_leakage"),
        ):
            with self.subTest(reason=reason):
                (self.root / "train_pairs.jsonl").write_text(
                    json.dumps(row | overrides)
                )
                self.assertIn(reason + ":clip", audit_existing(self.root)["errors"])

    def test_preserve_existing_output_and_reject_dangling_links(self):
        out = self.root / "catalog.jsonl"
        out.write_text("existing")
        client = Mock()
        with self.assertRaises(FileExistsError):
            discover(query="test", output=out, client=client)
        client.get_json.assert_not_called()
        self.assertEqual(out.read_text(), "existing")
        link = self.root / "dataset"
        link.symlink_to(self.root / "unintended", target_is_directory=True)
        with self.assertRaises(FileExistsError):
            forge(output=link, synthetic_fill=0)
        self.assertFalse(link.exists())

    def test_malformed_annotations_do_not_discard_valid_text(self):
        text = "می‌خواهم\nبروم\x00"
        self.assertEqual(clean_text(text), "می‌خواهم بروم")
        valid = {
            "start": 0,
            "end": 1,
            "text": text,
            "avg_logprob": -0.2,
            "no_speech_prob": 0,
        }
        good = {"text": "sign", "time": 1, "confidence": 0.9}
        result = validate_weak_labels(
            [None, dict(valid, avg_logprob=float("nan")), valid],
            [dict(good, box=[[0, float("inf")]] * 4), dict(good, time=None), good],
            2,
        )
        self.assertEqual(result["segments"][0]["transcript"], "می‌خواهم بروم")
        self.assertEqual(len(result["segments"]), 1)
        self.assertEqual(len(result["onscreen_text"]), 1)
        self.assertEqual(
            result["review_required"], ["invalid_asr_segment", "invalid_ocr_item"]
        )
        json.dumps(result, allow_nan=False)

    def test_transfer_budget_counts_rejected_or_truncated_bytes(self):
        url = "https://archive.org/download/example/sample.mp4"
        for header, expected_bytes, exc in (
            ("7", 4, None),
            ("invalid", 0, None),
            (None, 4, None),
            (None, 2, IncompleteRead(b"ab")),
        ):
            with self.subTest(header=header, exc=exc):
                client = PoliteClient(check_dns=False, delay=0, budget_bytes=8)
                response = io.BytesIO(b"abcd")
                response.headers = {"Content-Length": header}
                if exc:
                    response.read = Mock(side_effect=exc)
                client._opener = Mock()
                client._opener.open.return_value = response
                with self.assertRaises(FetchRejected):
                    client._raw_read(url, "archive", limit=8 if header else 3)
                self.assertEqual(client.bytes_read, expected_bytes)


class MediaContractTests(unittest.TestCase):
    def test_media_errors_are_fatal_even_with_zero_exit(self):
        result = subprocess.CompletedProcess(
            ["ffprobe"], 0, stdout=b"{}", stderr=b"File ended prematurely"
        )
        with (
            patch("cinemarestore.dataset_quality.subprocess.run", return_value=result),
            self.assertRaisesRegex(ValueError, "ended prematurely"),
        ):
            run(["ffprobe", "-v", "error", "dummy"])

    def test_bad_metadata_is_rejected(self):
        data = {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 256,
                    "height": 144,
                    "avg_frame_rate": "0/0",
                    "duration": "1",
                }
            ]
        }
        with (
            patch("cinemarestore.dataset_quality.run", return_value=json.dumps(data)),
            self.assertRaisesRegex(ValueError, "metadata"),
        ):
            video_probe("clip")

    def test_pair_checks_each_timestamp_and_geometry(self):
        meta = {"width": 256, "height": 144, "fps": "12"}
        frames = [
            {"width": 256, "height": 144, "best_effort_timestamp": t}
            for t in (0, 83, 167, 250)
        ]
        doc = {"streams": [{"time_base": "1/1000"}], "frames": frames}
        with patch(
            "cinemarestore.dataset_quality.run",
            side_effect=lambda *a, **k: json.dumps(doc),
        ):
            self.assertEqual(_decoded_clock("clip", meta)[0], 4)
            frames[2]["best_effort_timestamp"] = 165
            with self.assertRaisesRegex(ValueError, "timing"):
                _decoded_clock("clip", meta)
            frames[2]["best_effort_timestamp"] = 167
            frames[2]["width"] = 200
            with self.assertRaisesRegex(ValueError, "geometry"):
                _decoded_clock("clip", meta)

    def test_invalid_inputs_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dataset"
            for opts in ({"width": 130}, {"height": 124}, {"fps": 1, "frames": 181}):
                with self.subTest(opts=opts):
                    with self.assertRaises(ValueError):
                        forge(output=out, **opts)
                    with self.assertRaises(ValueError):
                        build_pair(out, "fast_motion", **opts)
                    with self.assertRaises(ValueError):
                        reference_pair("clip", out, **opts)
                    self.assertFalse(out.exists())

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg needed"
    )
    def test_eighth_pair_cycles_with_unique_seed_and_same_host_repeats(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "data"
            opts = {"width": 128, "height": 128, "frames": 6, "fps": 6}
            report = forge(output=output, synthetic_fill=8, seed=100, **opts)
            self.assertEqual(report["synthetic_pairs"], 8)
            rows = list(read_jsonl(output / "train_pairs.jsonl"))
            self.assertEqual(
                [r["scenario"] for r in rows], [*DEFAULT_COVERAGE, DEFAULT_COVERAGE[0]]
            )
            self.assertEqual(len({r["id"] for r in rows}), 8)
            self.assertTrue(all(r["split"] == "train" for r in rows))
            self.assertNotEqual(rows[0]["input_sha256"], rows[-1]["input_sha256"])
            repeated = build_pair(
                root / "repeat", DEFAULT_COVERAGE[0], seed=107, **opts
            )["record"]
            for key in ("reference_sha256", "input_sha256"):
                self.assertEqual(rows[-1][key], repeated[key])
