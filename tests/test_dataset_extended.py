import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest

from cinemarestore.dataset_annotations import clean_text, validate_weak_labels
from cinemarestore.dataset_evaluate import evaluate, verify_holdout


class WeakAnnotationTests(unittest.TestCase):
    def test_bad_asr_rejected_and_confidence_not_ground_truth(self):
        data = validate_weak_labels(
            [
                {
                    "start": 0,
                    "end": 1,
                    "text": "  سلام   دنیا  ",
                    "avg_logprob": -2.0,
                    "no_speech_prob": 0.3,
                },
                {"start": 2, "end": 1, "text": "invalid"},
            ],
            [
                {
                    "time": 0.5,
                    "text": "Scene 1",
                    "confidence": 0.5,
                    "box": [[1, 2], [4, 2], [4, 6], [1, 6]],
                }
            ],
            3,
        )
        self.assertFalse(data["ground_truth"])
        self.assertFalse(data["confidence_is_calibrated"])
        self.assertEqual(len(data["segments"]), 1)
        self.assertEqual(data["segments"][0]["transcript"], "سلام دنیا")
        self.assertIn("invalid_asr_segment", data["review_required"])
        self.assertIn("low_ocr_confidence", data["review_required"])

    def test_control_chars_removed(self):
        self.assertEqual(clean_text("Hello\x00\n   world"), "Hello world")

    def test_holdout_requires_catalog(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "train_pairs.jsonl").write_text(
                json.dumps({"source_id": "x", "origin": "synthetic", "split": "train"})
                + "\n"
            )
            with self.assertRaises(ValueError):
                verify_holdout(root, "x", root / "ref.mkv", root / "lr.mp4")


@unittest.skipUnless(
    shutil.which("ffmpeg")
    and shutil.which("ffprobe")
    and importlib.util.find_spec("torch") is not None,
    "ffmpeg and torch required",
)
class TrainerTests(unittest.TestCase):
    def test_training_optin_inference_and_safety_gate(self):
        import torch

        from cinemarestore.dataset_forge import forge, read_jsonl
        from cinemarestore.dataset_train import TemporalRefiner, infer, train

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dataset = root / "data"
            forge(
                output=dataset, synthetic_fill=1, width=256, height=144, fps=6, frames=8
            )
            ckpt = root / "model.pt"
            existing = ckpt.with_suffix(".train.json")
            existing.write_text("keep")
            with self.assertRaises(FileExistsError):
                train(dataset, ckpt, steps_per_epoch=1)
            self.assertEqual(existing.read_text(), "keep")
            self.assertFalse(ckpt.exists())
            existing.unlink()
            report = train(
                dataset, ckpt, epochs=1, steps_per_epoch=1, patch=32, channels=8
            )
            self.assertFalse(report["production_ready"])
            pair = next(iter(read_jsonl(dataset / "train_pairs.jsonl")))
            source = dataset / pair["input"]
            with self.assertRaises(ValueError):
                infer(source, root / "out.mp4", ckpt)
            response = infer(
                source, root / "out.mp4", ckpt, tile=64, allow_unvalidated=True
            )
            self.assertEqual(
                (response["frames"], response["width"], response["height"]),
                (8, 256, 144),
            )
            model = TemporalRefiner(channels=8)
            batch = torch.rand(1, 3, 3, 32, 32)
            self.assertTrue(torch.allclose(model(batch), batch[:, :, 1]))
            with self.assertRaises(ValueError):
                evaluate(
                    dataset / pair["reference"],
                    source,
                    root / "out.mp4",
                    origin="heldout_real",
                )
            evaluation = evaluate(
                dataset / pair["reference"],
                source,
                root / "out.mp4",
                origin="synthetic",
            )
            self.assertFalse(evaluation["eligible_for_human_promotion_review"])
            self.assertEqual(evaluation["frames"], 8)


if __name__ == "__main__":
    unittest.main()
