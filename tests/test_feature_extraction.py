import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio_preprocessing import (
    FRAME_LENGTH_MS,
    FRAME_STEP_MS,
    SILENCE_PADDING_MS,
    TARGET_SAMPLE_RATE,
    load_audio,
    pre_emphasis,
    trim_silence,
)
from src.feature_extraction import extract_components, extract_features


DATASET_SAMPLE = Path(
    "Dataset_Train/Dataset_NhanDangTuRoiRac/train/A/A01.wav"
)


class FeatureExtractionTests(unittest.TestCase):
    def test_dataset_sample_has_finite_39_dimensional_features(self):
        if not DATASET_SAMPLE.is_file():
            self.skipTest("Training dataset sample is not present")

        features = extract_features(DATASET_SAMPLE)
        self.assertEqual(features.ndim, 2)
        self.assertEqual(features.shape[1], 39)
        self.assertGreater(features.shape[0], 0)
        self.assertTrue(np.isfinite(features).all())

    def test_components_keep_frame_order_and_feature_groups(self):
        if not DATASET_SAMPLE.is_file():
            self.skipTest("Training dataset sample is not present")

        components = extract_components(DATASET_SAMPLE)
        frame_count = components["mfcc"].shape[0]
        self.assertEqual(components["mfcc"].shape, (frame_count, 13))
        self.assertEqual(components["delta"].shape, (frame_count, 13))
        self.assertEqual(components["delta_delta"].shape, (frame_count, 13))
        self.assertEqual(components["audio"].ndim, 1)
        self.assertEqual(components["sample_rate"], TARGET_SAMPLE_RATE)
        self.assertTrue(np.isfinite(components["mfcc"]).all())
        self.assertTrue(np.isfinite(components["delta"]).all())
        self.assertTrue(np.isfinite(components["delta_delta"]).all())

    def test_stereo_input_is_mono_and_resampled(self):
        source_rate = 8000
        time = np.arange(source_rate, dtype=np.float64) / source_rate
        signal = np.column_stack(
            (0.25 * np.sin(2 * np.pi * 440 * time),
             0.25 * np.sin(2 * np.pi * 660 * time))
        )
        signal[:800] = 0
        signal[-800:] = 0
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "stereo.wav"
            sf.write(path, signal, source_rate)
            audio, sample_rate = load_audio(path)
            features = extract_features(path)

        self.assertEqual(sample_rate, TARGET_SAMPLE_RATE)
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(features.shape[1], 39)
        self.assertTrue(np.isfinite(features).all())

    def test_frame_parameters_match_specification(self):
        self.assertEqual(round(TARGET_SAMPLE_RATE * FRAME_LENGTH_MS / 1000), 400)
        self.assertEqual(round(TARGET_SAMPLE_RATE * FRAME_STEP_MS / 1000), 160)

    def test_pre_emphasis_preserves_temporal_length(self):
        signal = np.array([0.1, 0.2, -0.1, 0.4])
        emphasized = pre_emphasis(signal)
        self.assertEqual(emphasized.shape, signal.shape)
        self.assertAlmostEqual(emphasized[0], signal[0])
        self.assertTrue(np.isfinite(emphasized).all())

    def test_energy_trim_keeps_context_before_and_after_voiced_region(self):
        sample_rate = TARGET_SAMPLE_RATE
        silence_before = np.zeros(round(0.20 * sample_rate))
        time = np.arange(round(0.30 * sample_rate)) / sample_rate
        voiced = 0.2 * np.sin(2 * np.pi * 220 * time)
        silence_after = np.zeros(round(0.20 * sample_rate))
        signal = np.concatenate((silence_before, voiced, silence_after))

        trimmed = trim_silence(signal, sample_rate)

        self.assertLess(len(trimmed), len(signal))
        self.assertLessEqual(len(trimmed), round(0.56 * sample_rate))
        self.assertGreaterEqual(
            len(trimmed),
            round((0.30 + 2 * SILENCE_PADDING_MS / 1000) * sample_rate),
        )
        self.assertTrue(np.isfinite(trimmed).all())

if __name__ == "__main__":
    unittest.main()
