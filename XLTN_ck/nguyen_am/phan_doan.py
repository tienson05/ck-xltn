"""Phát hiện vùng phát âm và các mốc của một phần ba giữa."""

from dataclasses import dataclass

import numpy as np

from .cau_hinh import FRAME, HOP


@dataclass
class Segment:
    start: int
    end: int
    stable_start: int
    stable_end: int
    frame_db: np.ndarray
    threshold_db: float


def segment_vowel(audio: np.ndarray) -> Segment:
    """Các mốc là chỉ số mẫu, với mốc cuối nằm ngoài khoảng được chọn."""
    if len(audio) < FRAME:
        raise ValueError("Tín hiệu ngắn hơn một khung 25 ms.")
    windows = np.lib.stride_tricks.sliding_window_view(audio, FRAME)[::HOP]
    power = np.mean(windows**2, axis=1)
    frame_db = 10 * np.log10(np.maximum(power, 1e-20))

    # Bản ghi có hai khoảng lặng. Ước lượng nền từ 10% khung ở mỗi đầu.
    edge = max(1, len(frame_db) // 10)
    edges = np.concatenate((frame_db[:edge], frame_db[-edge:]))
    noise_db = np.percentile(edges, 20)
    threshold = max(noise_db + 8, frame_db.max() - 25)
    active = np.flatnonzero(frame_db >= threshold)
    if not len(active):
        raise ValueError("Không phát hiện vùng phát âm vượt ngưỡng năng lượng.")

    # Nối các nhóm cách nhau tối đa 3 khung hụt ngưỡng (30 ms).
    groups = np.split(active, np.flatnonzero(np.diff(active) > 4) + 1)
    main = max(groups, key=lambda indices: power[indices].sum())
    start = int(main[0]) * HOP
    end = int(main[-1]) * HOP + FRAME
    length = end - start
    return Segment(start, end, start + length // 3, start + (2 * length) // 3,
                   frame_db, float(threshold))
