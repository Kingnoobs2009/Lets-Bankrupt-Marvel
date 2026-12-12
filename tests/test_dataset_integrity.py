"""Regression cases for manifest isolation and exclusive publication."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cinemarestore.dataset_evaluate import verify_holdout
from cinemarestore.dataset_forge import audit_existing, parse_candidate
from cinemarestore.dataset_quality import hash_file
from cinemarestore.publish import publish_new


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "train_pairs.jsonl"
        self.rows = []
        self.pair("a", "train")
        self.pair("b", "test")

    def pair(self, key, split):
        row = {
            "id": key,
            "source_id": key,
            "group_id": key,
            "origin": "locally_owned",
            "split": split,
            "people_voice_reviewed": True,
        }
        for field in ("reference", "input"):
            path = self.root / f"{key}-{field}"
            path.write_bytes(path.name.encode())
            row[field] = path.name
            row[field + "_sha256"] = hash_file(path)
        self.rows.append(row)

    def save(self):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def test_hash_leak_even_when_sources_and_filenames_differ(self):
        row = self.rows[1]
        duplicate = self.root / row["input"]
        duplicate.write_bytes((self.root / self.rows[0]["input"]).read_bytes())
        row["input_sha256"] = hash_file(duplicate)
        self.save()
        with patch("cinemarestore.dataset_forge.validate_pair"):
            result = audit_existing(self.root, check_media=True)
            self.assertIn("cross_split_duplicate:b:input", result["errors"])
            with self.assertRaisesRegex(ValueError, "audit failed"):
                verify_holdout(self.root, "b", self.root / "b-reference", duplicate)

    def test_different_sources_without_groups_are_independent(self):
        for row in self.rows:
            row["group_id"] = ""
        self.save()
        with patch("cinemarestore.dataset_forge.validate_pair"):
            self.assertTrue(
                verify_holdout(
                    self.root, "b", self.root / "b-reference", self.root / "b-input"
                )
            )
        self.rows[1]["source_id"] = "a"
        self.save()
        self.assertFalse(audit_existing(self.root)["passed"])

    def test_unreviewed_or_unknown_is_not_real_holdout(self):
        for field, value in (
            ("people_voice_reviewed", False),
            ("origin", "unknown"),
            ("split", "other"),
        ):
            old = self.rows[1][field]
            self.rows[1][field] = value
            self.save()
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "reviewed"),
            ):
                verify_holdout(
                    self.root, "b", self.root / "b-reference", self.root / "b-input"
                )
            self.rows[1][field] = old

    def test_invalid_paths_never_go_to_decoder(self):
        self.rows = self.rows[:1]
        self.rows[0]["reference"] = "../outside.mkv"
        self.save()
        with patch("cinemarestore.dataset_forge.validate_pair") as validate:
            result = audit_existing(self.root, check_media=True)
            validate.assert_not_called()
        self.assertIn("path_escape:a", result["errors"])

    def test_malformed_candidate(self):
        with self.assertRaises(ValueError):
            parse_candidate({"provider": "commons"})

    def test_conflict_rolls_back_only_new_files(self):
        report = self.root / "audit"
        collision = self.root / "b-input"
        with self.assertRaises(FileExistsError):
            publish_new(
                (self.root / "a-reference", report), (self.root / "a-input", collision)
            )
        self.assertFalse(report.exists())
        self.assertEqual(collision.read_bytes(), b"b-input")
