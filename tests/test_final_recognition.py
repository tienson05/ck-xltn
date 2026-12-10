import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.final_recognition import collect_wav_files, recognize_wav_files
from src.final_training import train_final_models


class FinalRecognitionTests(unittest.TestCase):
    def _create_models(self, directory):
        rng = np.random.default_rng(38)
        labels = {"VC001": "one", "VC002": "two"}
        sequences = []
        for speaker_index, speaker in enumerate(("A", "B")):
            for label_index, label_id in enumerate(labels):
                features = rng.normal(
                    loc=label_index * 3.0 + speaker_index * 0.1,
                    scale=0.25,
                    size=(9, 39),
                )
                sequences.append((speaker, label_id, features))
        train_final_models(
            sequences,
            labels,
            {"N_MFCC": 39, "nStates": 2, "nMixes": 1},
            output_dir=directory,
            max_iter=2,
            expected_speakers=2,
        )

    def test_recognizes_directory_and_exports_all_model_scores_without_truth(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            model_dir = root / "models"
            input_dir = root / "input"
            nested_dir = input_dir / "speaker"
            nested_dir.mkdir(parents=True)
            (input_dir / "sample.wav").touch()
            (nested_dir / "second.WAV").touch()
            self._create_models(model_dir)
            features = np.full((7, 39), 3.0)
            output_path = root / "reports" / "predictions.csv"

            with patch(
                "src.final_recognition.preprocessing.get_mfcc",
                return_value=features,
            ):
                records, written_path = recognize_wav_files(
                    input_dir,
                    model_dir=model_dir,
                    output_csv=output_path,
                    expected_model_count=2,
                )

            self.assertEqual(len(records), 2)
            self.assertEqual(written_path, output_path)
            self.assertEqual(
                [record["predicted_label_id"] for record in records],
                ["VC002", "VC002"],
            )
            with output_path.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 2)
            self.assertIn("log_likelihood_VC001", rows[0])
            self.assertIn("log_likelihood_VC002", rows[0])
            self.assertNotIn("true_label", rows[0])
            self.assertNotIn("accuracy", rows[0])
            self.assertEqual(int(rows[0]["frames"]), len(features))

    def test_collect_wav_files_accepts_a_single_file_and_rejects_empty_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            wav_path = root / "input.wav"
            wav_path.touch()
            empty_dir = root / "empty"
            empty_dir.mkdir()
            self.assertEqual(collect_wav_files(wav_path), [wav_path])
            with self.assertRaisesRegex(ValueError, "No WAV files"):
                collect_wav_files(empty_dir)

if __name__ == "__main__":
    unittest.main()
