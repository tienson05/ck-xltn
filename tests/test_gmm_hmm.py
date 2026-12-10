import itertools
import pickle
import unittest

import numpy as np
from scipy.special import logsumexp

from src.gmm_hmm import GaussianMixtureHMM


class GaussianMixtureHMMTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(23)

    def test_forward_matches_exhaustive_path_sum(self):
        model = GaussianMixtureHMM(
            n_states=2, n_mixes=1, n_features=2, max_iter=3, random_state=4
        )
        model.means_[:, 0, :] = [[-0.5, 0.2], [1.0, -0.3]]
        model.covars_[:, 0, :] = [[0.7, 0.9], [0.8, 0.6]]
        model.transmat_ = np.array([[0.65, 0.35], [0.0, 1.0]])
        observations = np.array([[0.1, 0.0], [0.8, -0.2], [1.2, -0.1]])

        log_emissions = model._log_emissions(observations)
        path_scores = []
        for path in itertools.product(range(2), repeat=len(observations)):
            if path[0] != 0:
                continue
            score = log_emissions[0, path[0]]
            valid = True
            for frame in range(1, len(path)):
                transition = model.transmat_[path[frame - 1], path[frame]]
                if transition == 0:
                    valid = False
                    break
                score += np.log(transition) + log_emissions[frame, path[frame]]
            if valid:
                path_scores.append(score)

        expected = logsumexp(path_scores)
        actual, alpha = model.forward(observations)
        self.assertAlmostEqual(actual, expected, places=10)
        self.assertEqual(alpha.shape, (3, 2))
        self.assertTrue(np.isfinite(actual))

    def test_viterbi_path_is_valid_left_to_right_path(self):
        model = GaussianMixtureHMM(
            n_states=3, n_mixes=1, n_features=2, max_iter=4, random_state=3
        )
        observations = np.vstack(
            (
                self.rng.normal(-3, 0.15, size=(5, 2)),
                self.rng.normal(0, 0.15, size=(5, 2)),
                self.rng.normal(3, 0.15, size=(5, 2)),
            )
        )
        model.fit([observations])
        states, score = model.decode(observations)

        self.assertEqual(states.shape, (len(observations),))
        self.assertEqual(states[0], 0)
        self.assertTrue(np.all((states >= 0) & (states < model.n_states)))
        self.assertTrue(np.all(np.diff(states) >= 0))
        self.assertTrue(np.all(np.diff(states) <= 1))
        self.assertTrue(np.isfinite(score))

    def test_terminal_state_only_requires_complete_word_state_path(self):
        observations = np.vstack(
            (
                self.rng.normal(-2, 0.2, size=(5, 2)),
                self.rng.normal(0, 0.2, size=(5, 2)),
                self.rng.normal(2, 0.2, size=(5, 2)),
            )
        )
        model = GaussianMixtureHMM(
            n_states=3,
            n_mixes=1,
            n_features=2,
            max_iter=5,
            random_state=8,
            terminal_state_only=True,
        ).fit([observations])
        states, _ = model.decode(observations)

        self.assertEqual(states[0], 0)
        self.assertEqual(states[-1], model.n_states - 1)
        self.assertTrue(np.all(np.diff(states) >= 0))
        self.assertTrue(np.all(np.diff(states) <= 1))
        self.assertTrue(np.isfinite(model.score(observations)))
        self.assertTrue(np.all(np.isfinite(model.monitor_.history)))

    def test_baum_welch_updates_valid_gmm_and_transitions(self):
        sequences = []
        for _ in range(5):
            sequences.append(
                np.vstack(
                    (
                        self.rng.normal(-2, 0.4, size=(12, 3)),
                        self.rng.normal(2, 0.4, size=(12, 3)),
                    )
                )
            )
        model = GaussianMixtureHMM(
            n_states=2,
            n_mixes=2,
            n_features=3,
            max_iter=12,
            tol=1e-5,
            random_state=5,
        ).fit(sequences)

        self.assertTrue(np.allclose(model.transmat_.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(model.weights_.sum(axis=1), 1.0))
        self.assertTrue(np.all(model.transmat_ >= 0))
        self.assertTrue(np.all(model.transmat_[1, 0] == 0))
        self.assertTrue(np.all(model.weights_ > 0))
        self.assertTrue(np.all(model.covars_ > 0))
        self.assertTrue(np.all(np.isfinite(model.monitor_.history)))
        self.assertTrue(
            np.all(np.diff(model.monitor_.history) >= -1e-5),
            msg=f"Baum-Welch log-likelihood decreased: {model.monitor_.history}",
        )
        self.assertTrue(np.isfinite(model.score(sequences[0])))

    def test_one_state_and_short_sequence_are_supported(self):
        observations = self.rng.normal(size=(1, 2))
        model = GaussianMixtureHMM(
            n_states=1, n_mixes=1, n_features=2, max_iter=2, random_state=9
        ).fit([observations])
        states = model.predict(observations)
        self.assertEqual(states.tolist(), [0])
        self.assertEqual(model.transmat_.tolist(), [[1.0]])
        self.assertTrue(np.isfinite(model.score(observations)))

    def test_legacy_pickle_defaults_to_any_state_termination(self):
        observations = self.rng.normal(size=(6, 2))
        model = GaussianMixtureHMM(
            n_states=2, n_mixes=1, n_features=2, max_iter=2, random_state=17
        ).fit([observations])
        del model.terminal_state_only

        restored = pickle.loads(pickle.dumps(model))

        self.assertFalse(restored.terminal_state_only)
        self.assertTrue(np.isfinite(restored.score(observations)))
        self.assertTrue(np.isfinite(restored.decode(observations)[1]))

    def test_non_finite_observations_are_rejected(self):
        model = GaussianMixtureHMM(n_states=1, n_mixes=1, n_features=2)
        with self.assertRaises(ValueError):
            model.forward(np.array([[np.nan, 0.0]]))


if __name__ == "__main__":
    unittest.main()
