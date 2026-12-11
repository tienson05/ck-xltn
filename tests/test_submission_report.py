import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path

from src.submission_report import build_validation_report


class SubmissionReportTests(unittest.TestCase):
    def test_builds_out_of_fold_matrix_and_marks_it_not_test(self):
        labels = {f"VC{index:03d}": f"word{index}" for index in range(1, 53)}
        speakers = [chr(ord("A") + index) for index in range(20)]
        folds = {}
        for fold_index in range(5):
            validation_speakers = speakers[fold_index * 4:(fold_index + 1) * 4]
            train_speakers = [
                speaker for speaker in speakers if speaker not in validation_speakers
            ]
            predictions = [
                {
                    "speaker": speaker,
                    "true_label_id": label_id,
                    "predicted_label_id": label_id,
                    "correct": True,
                }
                for speaker in validation_speakers
                for label_id in labels
            ]
            folds[str(fold_index + 1)] = {
                "validation_speakers": validation_speakers,
                "train_speakers": train_speakers,
                "predictions": predictions,
                "correct": len(predictions),
                "total": len(predictions),
                "accuracy": 1.0,
            }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            checkpoint = root / "checkpoint.pkl"
            with checkpoint.open("wb") as output:
                pickle.dump(
                    {
                        "signature": {"labels": labels},
                        "configurations": {
                            "states_11_mixes_1": {"folds": folds}
                        },
                    },
                    output,
                )
            best_path = root / "best.json"
            best_path.write_text(
                json.dumps(
                    {
                        "N_MFCC": 39,
                        "nStates": 11,
                        "nMixes": 1,
                        "folds": 5,
                        "accuracy_mean_percent": 100.0,
                        "accuracy_std_percent": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            results_path = root / "results.csv"
            with results_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=("nStates", "nMixes", "accuracy_mean_percent"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "nStates": 11,
                        "nMixes": 1,
                        "accuracy_mean_percent": 100.0,
                    }
                )
            report_dir = root / "report"
            summary, matrix = build_validation_report(
                checkpoint,
                results_path,
                best_path,
                report_dir,
            )

            self.assertFalse(summary["is_test_result"])
            self.assertEqual(summary["validation_samples"], 1040)
            self.assertEqual(summary["correct"], 1040)
            self.assertEqual(int(matrix.sum()), 1040)
            with (report_dir / "validation_confusion_matrix.csv").open(
                encoding="utf-8-sig", newline=""
            ) as source:
                matrix_rows = list(csv.reader(source))
            self.assertEqual(len(matrix_rows), 53)
            self.assertEqual(len(matrix_rows[0]), 53)
            report_text = (report_dir / "validation_summary.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("NOT TEST RESULTS", report_text)
            self.assertTrue(
                (report_dir / "validation_fold_accuracy.png").is_file()
            )


if __name__ == "__main__":
    unittest.main()
