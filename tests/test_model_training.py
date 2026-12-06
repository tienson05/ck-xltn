import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.gmm import DiagonalGMM
from src.model_training import load_word_models, train_word_models


class ModelTrainingTests(unittest.TestCase):
    def test_gmm_initialization_handles_fewer_frames_than_mixtures(self):
        samples = np.array([[0.5, -0.5]])
        mixture = DiagonalGMM.initialize(
            samples, n_mixes=3, var_floor=1e-4, random_state=4
        )
        self.assertEqual(mixture.weights_.shape, (3,))
        self.assertEqual(mixture.means_.shape, (3, 2))
        self.assertTrue(np.allclose(mixture.weights_.sum(), 1.0))
        self.assertTrue(np.all(mixture.variances_ >= 1e-4))
        self.assertTrue(np.isfinite(mixture.log_prob(samples)).all())

    def test_zero_effective_mixture_counts_keep_valid_parameters(self):
        mixture = DiagonalGMM.initialize(
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            n_mixes=2,
            var_floor=1e-4,
            random_state=4,
        )
        mixture.update_from_sufficient_statistics(
            counts=np.array([2.0, 0.0]),
            first_moments=np.array([[1.0, 1.0], [0.0, 0.0]]),
            second_moments=np.array([[1.0, 1.0], [0.0, 0.0]]),
        )
        self.assertTrue(np.isfinite(mixture.weights_).all())
        self.assertTrue(np.all(mixture.weights_ > 0))
        self.assertAlmostEqual(mixture.weights_.sum(), 1.0)
        self.assertTrue(np.all(mixture.variances_ > 0))

    def test_training_saves_and_reloads_one_model_per_word(self):
        rng = np.random.default_rng(16)
        sequences = []
        speakers = ("A", "B", "C")
        for speaker_index, speaker in enumerate(speakers):
            for label_id, center in (("VC001", -2.0), ("VC002", 2.0)):
                length = 8 + speaker_index
                features = rng.normal(center, 0.3, size=(length, 39))
                sequences.append((speaker, label_id, features))

        with tempfile.TemporaryDirectory() as temporary_directory:
            models, histories, config = train_word_models(
                sequences,
                {"VC001": "one", "VC002": "two"},
                temporary_directory,
                n_states=2,
                n_mixes=2,
                max_iter=3,
                expected_speakers=3,
                random_state=5,
            )
            resumed_models, resumed_histories, resumed_config = train_word_models(
                sequences,
                {"VC001": "one", "VC002": "two"},
                temporary_directory,
                n_states=2,
                n_mixes=2,
                max_iter=3,
                expected_speakers=3,
                random_state=5,
            )
            reloaded, labels, saved_config = load_word_models(temporary_directory)

            model_files = list((Path(temporary_directory) / "models").glob("*.pkl"))
            self.assertEqual(len(model_files), 2)
            self.assertEqual(resumed_config, config)
            self.assertEqual(resumed_histories, histories)
            self.assertEqual(set(resumed_models), set(models))
            self.assertEqual(labels, {"VC001": "one", "VC002": "two"})
            self.assertEqual(set(reloaded), set(models))
            self.assertEqual(saved_config, config)
            self.assertTrue((Path(temporary_directory) / "log_likelihood.csv").is_file())
            with (Path(temporary_directory) / "training_config.json").open(
                encoding="utf-8"
            ) as source:
                self.assertEqual(json.load(source)["config"], config)
            for label_id, model in reloaded.items():
                self.assertGreaterEqual(len(histories[label_id]), 2)
                self.assertTrue(np.isfinite(histories[label_id]).all())
                self.assertTrue(
                    np.allclose(model.transmat_.sum(axis=1), 1.0)
                )
                self.assertTrue(
                    np.allclose(model.weights_.sum(axis=1), 1.0)
                )
                self.assertTrue(np.all(model.covars_ > 0))

    def test_training_rejects_missing_speaker_utterance(self):
        rng = np.random.default_rng(9)
        sequences = [
            (speaker, "VC001", rng.normal(size=(8, 39)))
            for speaker in ("A", "B")
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "exactly one utterance"):
                train_word_models(
                    sequences,
                    {"VC001": "one", "VC002": "two"},
                    temporary_directory,
                    n_states=2,
                    n_mixes=1,
                    max_iter=2,
                    expected_speakers=2,
                )


if __name__ == "__main__":
    unittest.main()
