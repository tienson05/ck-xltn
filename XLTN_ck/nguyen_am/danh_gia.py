"""Chấm từng file kiểm thử, chọn K và lập ma trận nhầm lẫn."""

from dataclasses import dataclass

import numpy as np

from .cau_hinh import VOWELS
from .du_lieu import Recording
from .nhan_dang import predict_vowel


@dataclass
class Evaluation:
    predictions: dict[int, list[str]]
    correct: dict[int, int]
    best_k: int
    confusion: np.ndarray


def evaluate(test: list[Recording], models: dict[int, np.ndarray]) -> Evaluation:
    test_vectors = [recording.mfcc.mean(axis=0) for recording in test]
    predictions = {}
    correct = {}
    for k, centers in models.items():
        predictions[k] = [predict_vowel(vector, centers) for vector in test_vectors]
        correct[k] = sum(label == recording.vowel
                         for label, recording in zip(predictions[k], test))

    # Nếu đồng hạng, chọn cấu hình có ít tâm hơn.
    best_k = min(models, key=lambda k: (-correct[k], k))
    confusion = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
    for recording, predicted in zip(test, predictions[best_k]):
        confusion[VOWELS.index(recording.vowel), VOWELS.index(predicted)] += 1
    return Evaluation(predictions, correct, best_k, confusion)
