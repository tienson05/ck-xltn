"""Đối chiếu quyết định đã chấm với các tâm huấn luyện và với một file nhận đúng."""

from dataclasses import dataclass, replace

import numpy as np

from .cau_hinh import HOP, VOWELS
from .du_lieu import Recording
from .mfcc import extract_mfcc
from .nhan_dang import center_distances, predict_vowel


@dataclass
class Match:
    recording: Recording
    predicted: str
    vector: np.ndarray
    distances: np.ndarray        # Một khoảng cách nhỏ nhất cho mỗi nguyên âm.
    nearest_centers: np.ndarray  # Một tâm 13 chiều tương ứng với mỗi khoảng cách.


@dataclass
class ErrorCase:
    match: Match
    peer: Match | None
    true_idx: int
    predicted_idx: int
    coefficients: np.ndarray    # Δ theo từng hệ số, d_thật² trừ d_đoán².
    frames: np.ndarray          # Δ theo từng khung, dùng cùng cặp tâm của file.
    shifted: tuple[str | None, str | None]


def shifted_label(recording, centers, offset):
    """Dời riêng cửa sổ ổn định một bước trượt và nhận dạng lại để kiểm tra độ nhạy."""
    seg = recording.segment
    start, end = seg.stable_start + offset, seg.stable_end + offset
    if start < seg.start or end > seg.end:
        return None
    shifted = replace(seg, stable_start=start, stable_end=end)
    try:
        vector = extract_mfcc(recording.audio, shifted).mean(axis=0)
    except ValueError:
        return None
    return predict_vowel(vector, centers)


def analyze(test, models, evaluation):
    vectors = [item.mfcc.mean(axis=0) for item in test]
    matches = []
    rows = []
    for k, centers in models.items():
        for item, x, predicted in zip(test, vectors, evaluation.predictions[k]):
            distances = center_distances(x, centers)
            indices = distances.argmin(axis=1)
            minima = distances[np.arange(len(VOWELS)), indices]
            rows.append([item.file, k, item.vowel, predicted,
                         "Đúng" if predicted == item.vowel else "Sai",
                         *minima.round(6)])
            if k == evaluation.best_k:
                matches.append(Match(item, predicted, x, minima,
                                     centers[np.arange(len(VOWELS)), indices]))

    cases = []
    best_centers = models[evaluation.best_k]
    for match in matches:
        item = match.recording
        if match.predicted == item.vowel:
            continue
        # Đối chứng chỉ dùng minh họa, chọn trong các file test đúng cùng nhãn.
        peers = [m for m in matches if m.predicted == m.recording.vowel == item.vowel]
        peer = min(peers, key=lambda m: np.linalg.norm(m.vector - match.vector), default=None)
        t, p = VOWELS.index(item.vowel), VOWELS.index(match.predicted)
        true_center, predicted_center = match.nearest_centers[[t, p]]
        coefficients = (match.vector - true_center)**2 - (match.vector - predicted_center)**2
        per_frame = ((item.mfcc - true_center)**2 - (item.mfcc - predicted_center)**2).sum(axis=1)
        shifted = (shifted_label(item, best_centers, -HOP), shifted_label(item, best_centers, HOP))
        cases.append(ErrorCase(match, peer, t, p, coefficients, per_frame, shifted))
    return cases, rows
