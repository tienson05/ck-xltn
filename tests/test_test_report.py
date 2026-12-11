import json
import tempfile
import unittest
from pathlib import Path

from src.test_report import (
    assess_overlap,
    collect_wavs,
    evaluate_records,
    validate_model_selection,
    write_report,
)


class TestReportTests(unittest.TestCase):
    def test_evaluation_exports_classification_confusions_and_matrix_image(self):
        labels = {
            "VC001": "Chủ",
            "VC002": "Về",
            "VC003": "Vào",
        }
        records = [
            {
                "file": "A01.wav",
                "predicted_label_id": "VC001",
                "best_log_likelihood": -1.0,
                "frames": 10,
                "scores": {"VC001": -1.0, "VC002": -2.0, "VC003": -3.0},
            },
            {
                "file": "A02.wav",
                "predicted_label_id": "VC001",
                "best_log_likelihood": -1.1,
                "frames": 11,
                "scores": {"VC001": -1.1, "VC002": -1.2, "VC003": -2.0},
            },
            {
                "file": "A03.wav",
                "predicted_label_id": "VC003",
                "best_log_likelihood": -1.0,
                "frames": 12,
                "scores": {"VC001": -3.0, "VC002": -2.0, "VC003": -1.0},
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = evaluate_records(records, labels, temporary_directory)
            self.assertEqual(result["correct"], 2)
            self.assertEqual(result["utterances"], 3)
            self.assertAlmostEqual(result["accuracy_percent"], 200 / 3)
            self.assertEqual(
                result["confusion_pairs"][0]["true_label_id"],
                "VC002",
            )
            self.assertTrue(Path(result["evaluation_csv"]).is_file())
            self.assertTrue(Path(result["confusion_matrix_csv"]).is_file())
            self.assertTrue(Path(result["classification_report_csv"]).is_file())
            self.assertTrue(Path(result["classification_report_txt"]).is_file())
            self.assertTrue(Path(result["frequent_confusions_csv"]).is_file())

    def test_test_script_rejects_models_not_matching_selected_cv_config(self):
        selected = {
            "N_MFCC": 39,
            "nStates": 11,
            "nMixes": 1,
            "accuracy_mean_percent": 82.30769230769232,
        }
        model = {
            **selected,
            "cross_validation_selection": selected,
        }
        validate_model_selection(model, selected)

        model["nStates"] = 9
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_model_selection(model, selected)

    def test_overlap_audit_detects_duplicate_audio_stems_and_speakers(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            (train_dir / "A01.wav").write_bytes(b"same audio")
            (train_dir / "B02.wav").write_bytes(b"other audio")
            (test_dir / "A01.wav").write_bytes(b"same audio")
            (test_dir / "B03.wav").write_bytes(b"new audio")

            overlap = assess_overlap(test_dir, train_dir)

            self.assertEqual(overlap["exact_duplicate_count"], 1)
            self.assertEqual(overlap["stem_overlap_count"], 1)
            self.assertEqual(overlap["speaker_overlap"], ["A", "B"])

    def test_overlap_audit_rejects_missing_or_malformed_dataset_inputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()
            empty_dir = root / "empty"
            empty_dir.mkdir()
            (train_dir / "A01.wav").write_bytes(b"train")
            (test_dir / "B01.wav").write_bytes(b"test")

            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                assess_overlap(test_dir, root / "missing")

            malformed = test_dir / "sample.wav"
            malformed.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "Cannot determine speaker"):
                assess_overlap(test_dir, train_dir)

            with self.assertRaisesRegex(ValueError, "No WAV files"):
                collect_wavs(empty_dir)

    def test_report_uses_current_oof_config_and_marks_overlap(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            best_config_path = root / "best_config.json"
            best_config_path.write_text(
                json.dumps(
                    {
                        "N_MFCC": 39,
                        "nStates": 11,
                        "nMixes": 1,
                        "accuracy_mean_percent": 82.30769230769232,
                        "folds": 5,
                    }
                ),
                encoding="utf-8",
            )
            summary = {
                "utterances": 208,
                "correct": 204,
                "accuracy_percent": 100 * 204 / 208,
                "prediction_csv": "predictions.csv",
                "evaluation_csv": "evaluation.csv",
                "confusion_matrix_csv": "confusion.csv",
                "classification_report": {},
                "classification_report_text": "",
                "confusion_pairs": [],
                "confusion_matrix_png": "confusion.png",
            }
            overlap = {
                "exact_duplicate_count": 1,
                "stem_overlap_count": 1,
                "speaker_overlap": ["Q"],
            }

            report = write_report(
                root / "report",
                root / "test",
                summary,
                overlap,
                best_config_path=best_config_path,
            )

            self.assertEqual(report["oof_correct"], 856)
            self.assertEqual(report["oof_total"], 1040)
            self.assertEqual(report["oof_accuracy_percent"], 82.30769230769232)
            self.assertIn("Chưa chứng minh độc lập", report["independence_status"])
            markdown = (root / "report" / "test_report.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("856/1040 = 82.31%", markdown)


if __name__ == "__main__":
    unittest.main()
