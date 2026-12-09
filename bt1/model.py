"""Nearest-template classification and speaker-wise validation for BT1."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import FFT_SIZES, VOWELS, Recording, dataset_spectra

THRESHOLD_RATIOS = (0.12, 0.08, 0.18, 0.25)
NORMALIZATIONS = ("none", "l2", "l1")


@dataclass(frozen=True)
class Settings:
    threshold_ratio: float
    normalization: str


def normalize(vectors: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return vectors
    order = {"l1": 1, "l2": 2}[mode]
    norm = np.linalg.norm(vectors, ord=order, axis=-1, keepdims=True)
    return np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm > 0)


def distances(vectors: np.ndarray, templates: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectors[..., None, :] - templates, axis=-1)


def leave_one_speaker_out(vectors: np.ndarray) -> int:
    """Vectors are ordered by speaker, then by vowel, with one file per pair."""
    by_speaker = vectors.reshape(-1, len(VOWELS), vectors.shape[-1])
    templates = (by_speaker.sum(axis=0) - by_speaker) / (len(by_speaker) - 1)
    labels = distances(by_speaker, templates[:, None, :, :]).argmin(axis=-1)
    return int(np.sum(labels == np.arange(len(VOWELS))))


def select_settings(
    samples: list[np.ndarray], train: list[Recording], normalizations: tuple[str, ...]
) -> tuple[Settings, dict[int, np.ndarray], list[dict]]:
    best_correct = -1
    validation = []
    for ratio in THRESHOLD_RATIOS:
        spectra = dataset_spectra(samples, ratio, train)
        for normalization in normalizations:
            correct = {
                size: leave_one_speaker_out(normalize(matrix, normalization))
                for size, matrix in spectra.items()
            }
            score = sum(correct.values())
            validation.append({
                "threshold_ratio": ratio,
                "normalization": normalization,
                **{f"correct_{size}": count for size, count in correct.items()},
                "total_correct": score,
                "total_trials": len(train) * len(FFT_SIZES),
            })
            if score > best_correct:
                best_correct = score
                best_settings = Settings(ratio, normalization)
                best_spectra = spectra
    return best_settings, best_spectra, validation
