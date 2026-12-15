"""Training isolation, shot boundaries and recovery after interrupted epochs."""

import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch required")
class RefinerTrainingTests(unittest.TestCase):
    def setUp(self):
        from cinemarestore import refiner_train

        self.trainer = refiner_train
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "model.pt"
        self.state = self.output.with_suffix(".resume.pt")

    def test_invalid_budget_rejected_before_io(self):
        for name, value in (
            ("epochs", 0),
            ("epochs", 501),
            ("steps", -1),
            ("steps", 100001),
            ("dev_count", 0),
            ("batch_size", 33),
            ("patch", 15),
            ("patch", 129),
            ("lr", 0.0),
            ("lr", float("nan")),
            ("lr", float("inf")),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.trainer.train(self.root, self.output, **{name: value})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_accidental_resume_or_overwrite(self):
        with self.assertRaises(ValueError):
            self.trainer.train(self.root, self.output, resume=True)
        for path in (self.state, self.output, self.output.with_suffix(".train.json")):
            path.write_bytes(b"keep")
            with self.subTest(path=path.name), self.assertRaises(FileExistsError):
                self.trainer.train(self.root, self.output)
            self.assertEqual(path.read_bytes(), b"keep")
            path.unlink()

    def test_failed_epoch_save_preserves_previous_progress(self):
        self.state.write_bytes(b"previous")

        def partial_write(state, path):
            path.write_bytes(b"partial")
            raise OSError("disk full")

        with (
            patch("torch.save", side_effect=partial_write),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.trainer._save_epoch(self.state, {})
        self.assertEqual(self.state.read_bytes(), b"previous")
        self.assertEqual(list(self.root.iterdir()), [self.state])

    def test_development_subset_cannot_share_training_sources_or_media(self):
        # Both rows are legally in the outer train split. Their inner
        # training/development split must still be checked separately.
        rows = []
        for name in ("source-a", "source-b"):
            row = {
                "origin": "synthetic",
                "id": name,
                "source_id": name,
                "group_id": name,
                "split": "train",
            }
            for field in ("input", "reference"):
                path = self.root / f"{name}-{field}"
                content = path.name.encode()
                path.write_bytes(content)
                row[field] = path.name
                row[field + "_sha256"] = hashlib.sha256(content).hexdigest()
            rows.append(row)
        manifest = self.root / "train_pairs.jsonl"
        for field in ("group_id", "source_id", "input", "reference"):
            altered = dict(rows[1])
            altered[field] = rows[0][field]
            if field in ("input", "reference"):
                altered[field + "_sha256"] = rows[0][field + "_sha256"]
            manifest.write_text(
                "".join(json.dumps(r) + "\n" for r in (rows[0], altered))
            )
            with (
                self.subTest(field=field),
                patch("cinemarestore.dataset_forge.validate_pair"),
                self.assertRaisesRegex(ValueError, "overlap"),
            ):
                self.trainer.train(self.root, self.output, epochs=1, steps=1)
        self.assertFalse(self.state.exists())

    def test_windows_do_not_bridge_a_known_cut(self):
        sample = self.trainer.PatchSampler(self.root, patch=16)
        row = {
            "id": "cut",
            "origin": "synthetic",
            "scenario": "shot_cut",
            "pair_validation": {"frames": 8},
            "input": "low.mp4",
            "reference": "high.mkv",
        }
        # The two visually identical shots defeat a difference-only detector.
        low = np.zeros((8, 16, 16, 3), dtype=np.uint8)
        high = np.zeros((8, 32, 32, 3), dtype=np.uint8)
        with patch.object(self.trainer, "_frames", side_effect=[low, high]):
            _, _, windows = sample._load(row)
        self.assertTrue(all(max(w) < 4 or min(w) >= 4 for w in windows))
        self.assertIn((1, 2, 3, 3), windows)
        self.assertIn((4, 4, 5, 6), windows)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required"
    )
    def test_optimizer_updates_live_parameters_after_device_conversion(self):
        import torch

        from cinemarestore.dataset_forge import forge

        # Force device transfers to replace Parameter objects, even on CPU.
        # AdamW built before the final transfer would silently optimize stale tensors.
        self.addCleanup(
            torch.__future__.set_overwrite_module_params_on_conversion,
            torch.__future__.get_overwrite_module_params_on_conversion(),
        )
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        dataset = self.root / "pairs"
        forge(output=dataset, synthetic_fill=2, width=160, height=128, frames=8, fps=8)
        self.trainer.train(
            dataset, self.output, epochs=1, steps=2, patch=16, batch_size=2, seed=111
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(111)
            initial = self.trainer.DetailRefiner().state_dict()
        trained = torch.load(self.output, weights_only=True)["state_dict"]
        self.assertTrue(
            any(not torch.equal(initial[key], trained[key]) for key in initial)
        )

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required"
    )
    def test_resume_reproduces_uninterrupted_cpu_training(self):
        import torch

        from cinemarestore.dataset_forge import forge

        dataset = self.root / "pairs"
        forge(output=dataset, synthetic_fill=2, width=160, height=128, frames=8, fps=8)
        config = {"epochs": 3, "steps": 2, "patch": 16, "batch_size": 2}
        regular = self.root / "regular.pt"
        expected = self.trainer.train(dataset, regular, **config)
        save = self.trainer._save_epoch

        def interrupt_after_write(path, state):
            save(path, state)
            raise KeyboardInterrupt

        with (
            patch.object(
                self.trainer, "_save_epoch", side_effect=interrupt_after_write
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.trainer.train(dataset, self.output, **config)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.output.with_suffix(".train.json").exists())
        first = self.state.read_bytes()
        with self.assertRaisesRegex(ValueError, "matching"):
            self.trainer.train(dataset, self.output, resume=True, lr=0.005, **config)
        self.assertEqual(self.state.read_bytes(), first)

        resumed = self.trainer.train(dataset, self.output, resume=True, **config)
        self.assertEqual(expected["history"], resumed["history"])
        self.assertEqual(resumed["selected_epoch"], expected["selected_epoch"])
        self.assertEqual(
            (resumed["training_pairs"], resumed["development_pairs"]), (1, 1)
        )
        self.assertFalse(resumed["production_ready"])
        self.assertTrue(resumed["synthetic_only"])
        self.assertEqual(
            resumed["checkpoint_sha256"],
            hashlib.sha256(self.output.read_bytes()).hexdigest(),
        )
        # Compare tensor contents. Archive metadata may vary across environments.
        for suffix, key in ((".pt", "state_dict"), (".resume.pt", "model")):
            a = torch.load(regular.with_suffix(suffix), weights_only=True)[key]
            b = torch.load(self.output.with_suffix(suffix), weights_only=True)[key]
            self.assertEqual(a.keys(), b.keys())
            for name in a:
                self.assertTrue(torch.equal(a[name], b[name]), name)
