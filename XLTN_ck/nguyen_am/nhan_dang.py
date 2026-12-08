"""So khớp vector của file kiểm thử với toàn bộ các tâm đã học."""

import numpy as np

from .cau_hinh import VOWELS


def center_distances(vector: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Khoảng cách Euclidean từ vector file đến từng tâm, kích thước (5, K)."""
    differences = centers - vector
    return np.sqrt(np.sum(differences**2, axis=2))


def predict_vowel(vector: np.ndarray, centers: np.ndarray) -> str:
    """Tự tính đủ 5 × K khoảng cách Euclidean và lấy nhãn của tâm gần nhất."""
    distances = center_distances(vector, centers)
    vowel_index, _ = np.unravel_index(np.argmin(distances), distances.shape)
    return VOWELS[vowel_index]
