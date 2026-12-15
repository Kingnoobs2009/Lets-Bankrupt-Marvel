"""Ensure the held-out Sintel comparison uses its registered source and ROI."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.prepare_sintel import verify
from benchmark.refiner_quality import score

REPORT = Path(__file__).resolve().parents[1] / "reports" / "sintel-provenance.json"


class SintelTests(unittest.TestCase):
    def test_incompatible_fixtures_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "one film"):
                score(
                    root,
                    root / "score",
                    root / "weights.pt",
                    sintel_provenance=REPORT,
                    bbb_provenance=REPORT,
                )
            self.assertFalse((root / "score").exists())

    def test_rejects_modified_active_region(self):
        data = json.loads(REPORT.read_text(encoding="utf-8"))
        data["clips"][0]["roi"] = [0, 0, 1280, 720]
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "provenance.json"
            report.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "interval or group"):
                verify(tmp, report)

    def test_input_hash_checked_independently_of_reference(self):
        data = json.loads(REPORT.read_text(encoding="utf-8"))
        first = data["clips"][0]
        with (
            patch(
                "benchmark.prepare_sintel.describe",
                side_effect=[first["reference"], first["reference"]],
            ),
            self.assertRaisesRegex(ValueError, "sintel-121-input"),
        ):
            verify(REPORT.parent, REPORT)
