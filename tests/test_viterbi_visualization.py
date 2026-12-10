import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.gmm_hmm import GaussianMixtureHMM
from src.viterbi_visualization import visualize_viterbi


class ViterbiVisualizationTests(unittest.TestCase):
    def test_saves_state_path_plot_and_frame_csv(self):
        rng = np.random.default_rng(51)
        observations = np.vstack(
            (
                rng.normal(-1.0, 0.2, size=(5, 39)),
                rng.normal(1.0, 0.2, size=(6, 39)),
            )
        )
        model = GaussianMixtureHMM(
            n_states=2,
            n_mixes=1,
            n_features=39,
            max_iter=3,
            random_state=4,
        ).fit([observations])
        waveform = np.sin(np.linspace(0, 12 * np.pi, 16000))

        with tempfile.TemporaryDirectory() as temporary_directory:
            png_path = Path(temporary_directory) / "validation_sample.png"
            csv_path = Path(temporary_directory) / "validation_sample.csv"
            result = visualize_viterbi(
                observations,
                model,
                png_path,
                csv_path=csv_path,
                waveform=waveform,
                label="validation",
                title="VALIDATION sample",
                show_mfcc=True,
            )

            self.assertTrue(png_path.is_file())
            self.assertGreater(png_path.stat().st_size, 0)
            self.assertEqual(result["states"].shape, (len(observations),))
            self.assertTrue(np.all((result["states"] >= 0) & (result["states"] < 2)))
            self.assertTrue(np.all(np.diff(result["states"]) >= 0))
            self.assertEqual(result["label"], "validation")
            with csv_path.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), len(observations))
            self.assertEqual(
                [int(row["frame"]) for row in rows],
                list(range(len(observations))),
            )
            self.assertEqual(
                [int(row["state"]) for row in rows],
                result["states"].tolist(),
            )

    def test_rejects_non_finite_features(self):
        model = GaussianMixtureHMM(
            n_states=1, n_mixes=1, n_features=2, max_iter=1
        ).fit([np.ones((2, 2))])
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "finite non-empty"):
                visualize_viterbi(
                    np.array([[np.nan, 0.0]]),
                    model,
                    Path(temporary_directory) / "invalid.png",
                )


if __name__ == "__main__":
    unittest.main()
