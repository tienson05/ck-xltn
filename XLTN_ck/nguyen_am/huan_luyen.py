"""Gom các khung theo nguyên âm và học K tâm từ tập huấn luyện."""

import numpy as np
from sklearn.cluster import KMeans

from .cau_hinh import VOWELS
from .du_lieu import Recording


def prepare_training_features(train: list[Recording]):
    """Tạo dữ liệu cấp khung cho K-means và năm vector trung bình để vẽ."""
    frames_by_vowel = {}
    plot_vectors = {}
    for vowel in VOWELS:
        recordings = [r.mfcc for r in train if r.vowel == vowel]
        frames_by_vowel[vowel] = np.vstack(recordings)
        # Hình MFCC cho mỗi người trọng số bằng nhau, kể cả khi số khung khác nhau.
        plot_vectors[vowel] = np.mean([frames.mean(axis=0) for frames in recordings], axis=0)
    return frames_by_vowel, plot_vectors


def fit_centers(frames_by_vowel: dict[str, np.ndarray], k: int) -> np.ndarray:
    """Mỗi nguyên âm học K tâm từ T hàng MFCC cấp khung, mỗi hàng 13 chiều."""
    centers = []
    for vowel in VOWELS:
        model = KMeans(n_clusters=k, init="k-means++", n_init=20,
                       random_state=42, algorithm="lloyd")
        model.fit(frames_by_vowel[vowel])
        centers.append(model.cluster_centers_)
    return np.stack(centers)  # (5, K, 13)
