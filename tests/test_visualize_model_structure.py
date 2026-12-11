import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.hmm import HiddenMarkovModel
from src.visualize_model_structure import (
    plot_state_emissions,
    utterance_descriptors,
)


class ModelStructureVisualizationTests(unittest.TestCase):
    def test_utterance_descriptors_are_finite_and_preserve_sample_mapping(self):
        features = np.arange(4 * 39, dtype=np.float64).reshape(4, 39)
        descriptors, records = utterance_descriptors(
            [("A", "VC001", features)],
            ["VC001"],
        )

        self.assertEqual(descriptors.shape, (1, 78))
        self.assertEqual(records, [("A", "VC001")])
        self.assertTrue(np.all(np.isfinite(descriptors)))
        np.testing.assert_allclose(descriptors[0, :39], features.mean(axis=0))
        np.testing.assert_allclose(descriptors[0, 39:], features.std(axis=0))

    def test_state_emission_visualization_writes_png(self):
        rng = np.random.default_rng(42)
        observations = [
            rng.normal(size=(12, 39)),
            rng.normal(loc=0.5, size=(11, 39)),
        ]
        model = HiddenMarkovModel(
            n_states=3,
            n_mixes=1,
            n_features=39,
            max_iter=2,
            random_state=42,
        ).fit(observations)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "emissions.png"
            plot_state_emissions(model, "VC001", "Chủ", output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
