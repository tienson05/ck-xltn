import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.final_evaluation import evaluate_wav_files


class FinalEvaluationTests(unittest.TestCase):
    def test_metrics_use_filename_ground_truth_and_write_final_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_dir = root / "models"
            model_dir.mkdir()
            labels = {"VC001": "one", "VC002": "two"}
            (model_dir / "model_config.json").write_text(
                json.dumps({"labels": labels, "word_count": 2}),
                encoding="utf-8",
            )
            input_dir = root / "test"
            input_dir.mkdir()
            first = input_dir / "A01.wav"
            second = input_dir / "B02.wav"
            first.touch()
            second.touch()
            destination = root / "report"
            records = [
                {
                    "file": str(first),
                    "predicted_label_id": "VC001",
                    "predicted_label": "one",
                    "best_log_likelihood": -4.0,
                    "frames": 12,
                },
                {
                    "file": str(second),
                    "predicted_label_id": "VC001",
                    "predicted_label": "one",
                    "best_log_likelihood": -5.0,
                    "frames": 13,
                },
            ]
            prediction_path = destination / "final_predictions.csv"
            with patch(
                "src.final_evaluation.recognize_wav_files",
                return_value=(records, prediction_path),
            ) as recognize:
                summary, matrix = evaluate_wav_files(
                    input_dir,
                    model_dir=model_dir,
                    output_dir=destination,
                    expected_model_count=2,
                )

            recognize.assert_called_once()
            self.assertEqual(summary["correct"], 1)
            self.assertEqual(summary["utterances"], 2)
            self.assertEqual(summary["accuracy_percent"], 50.0)
            self.assertEqual(int(matrix.sum()), 2)
            self.assertEqual(matrix[0, 0], 1)
            self.assertEqual(matrix[1, 0], 1)
            with (destination / "evaluation_predictions.csv").open(
                encoding="utf-8-sig", newline=""
            ) as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(rows[1]["true_label_id"], "VC002")
            self.assertEqual(rows[1]["correct"], "False")
            with (destination / "confusion_matrix.csv").open(
                encoding="utf-8-sig", newline=""
            ) as source:
                matrix_rows = list(csv.reader(source))
            self.assertEqual(len(matrix_rows), 3)
            self.assertTrue((destination / "accuracy.txt").is_file())
            self.assertTrue((destination / "accuracy.json").is_file())


if __name__ == "__main__":
    unittest.main()
