import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.cross_validation import (
    build_speaker_folds,
    evaluate_fold,
    load_or_extract_mfcc_cache,
    run_cross_validation,
)


def make_dataset(seed=12):
    rng = np.random.default_rng(seed)
    sequences = []
    labels = {"VC001": "one", "VC002": "two"}
    for speaker_number in range(20):
        speaker = f"S{speaker_number:02d}"
        for label_id, center in (("VC001", -2.0), ("VC002", 2.0)):
            features = rng.normal(center, 0.3, size=(10, 39))
            sequences.append((speaker, label_id, features))
    return sequences, labels


class CrossValidationTests(unittest.TestCase):
    def test_feature_cache_is_reused_and_invalidated_for_changed_sources(self):
        rng = np.random.default_rng(4)
        sequences = [("A", "VC001", rng.normal(size=(4, 39)))]
        labels = {"VC001": "one"}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            wav = root / "A01.wav"
            wav.write_bytes(b"fixture")
            cache_path = root / "mfcc_features.pkl"
            with patch("src.cross_validation.find_audio_files", return_value=[wav]), patch(
                "src.cross_validation.load_training_sequences", return_value=sequences
            ) as extract:
                first = load_or_extract_mfcc_cache(root, labels, cache_path)
                self.assertEqual(len(first), len(sequences))
                self.assertEqual(first[0][:2], sequences[0][:2])
                self.assertTrue(np.array_equal(first[0][2], sequences[0][2]))
                extract.assert_called_once()

            with patch("src.cross_validation.find_audio_files", return_value=[wav]), patch(
                "src.cross_validation.load_training_sequences",
                side_effect=AssertionError("MFCC cache should be reused"),
            ):
                second = load_or_extract_mfcc_cache(root, labels, cache_path)
                self.assertTrue(np.array_equal(second[0][2], sequences[0][2]))

            wav.write_bytes(b"changed fixture")
            with patch("src.cross_validation.find_audio_files", return_value=[wav]), patch(
                "src.cross_validation.load_training_sequences", return_value=sequences
            ) as extract:
                load_or_extract_mfcc_cache(root, labels, cache_path)
                extract.assert_called_once()

    def test_group_folds_are_16_by_4_and_speaker_disjoint(self):
        sequences, _ = make_dataset()
        folds = build_speaker_folds(sequences)
        self.assertEqual(len(folds), 5)
        for train_indices, validation_indices in folds:
            train_speakers = {sequences[index][0] for index in train_indices}
            validation_speakers = {
                sequences[index][0] for index in validation_indices
            }
            self.assertEqual(len(train_speakers), 16)
            self.assertEqual(len(validation_speakers), 4)
            self.assertFalse(train_speakers & validation_speakers)

    def test_forward_validation_predicts_highest_likelihood_class(self):
        sequences, labels = make_dataset()
        train_indices, validation_indices = build_speaker_folds(sequences)[0]
        result = evaluate_fold(
            sequences,
            train_indices,
            validation_indices,
            list(labels),
            n_states=2,
            n_mixes=1,
            max_iter=3,
            seed=22,
        )
        self.assertEqual(result["total"], 8)
        self.assertEqual(result["correct"], 8)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertFalse(
            set(result["train_speakers"]) & set(result["validation_speakers"])
        )

    def test_cv_rejects_missing_speaker_word_pair_before_training(self):
        sequences, labels = make_dataset()
        sequences[-1] = (sequences[-1][0], "VC001", sequences[-1][2])
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "Duplicate sequence"):
                run_cross_validation(
                    sequences,
                    labels,
                    output_dir=temporary_directory,
                    states=(2,),
                    mixes=(1,),
                    max_iter=2,
                    seed=9,
                    workers=1,
                )

    def test_cv_outputs_checkpoint_csv_xlsx_json_and_plot(self):
        sequences, labels = make_dataset()
        with tempfile.TemporaryDirectory() as temporary_directory:
            results = run_cross_validation(
                sequences,
                labels,
                output_dir=temporary_directory,
                states=(2,),
                mixes=(1,),
                max_iter=2,
                seed=9,
                resume=True,
            )
            root = Path(temporary_directory)
            for name in (
                "cv_checkpoint.pkl",
                "cv_results.csv",
                "cv_results.xlsx",
                "best_config.json",
                "cv_accuracy.png",
            ):
                self.assertTrue((root / name).is_file(), name)
            with (root / "cv_results.csv").open(
                encoding="utf-8-sig", newline=""
            ) as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["nStates"], "2")
            self.assertEqual(len(results[0]["fold_accuracies_percent"]), 5)

            resumed = run_cross_validation(
                sequences,
                labels,
                output_dir=temporary_directory,
                states=(2,),
                mixes=(1,),
                max_iter=2,
                seed=9,
                resume=True,
            )
            self.assertEqual(resumed, results)


if __name__ == "__main__":
    unittest.main()
