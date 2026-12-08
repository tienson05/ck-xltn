"""
Phân đoạn tín hiệu thành nguyên âm và khoảng lặng (theo slide Chapter 6 -
Speech/Silence discrimination dùng Short-Time Energy).

Thuật toán:
  1. Chia tín hiệu thành các khung 25ms, bước dịch 10ms.
  2. Tính năng lượng ngắn hạn STE(n) = sum x^2(m) của mỗi khung, đổi sang dB.
  3. Ngưỡng tự động dựa trên phân bố STE của chính tín hiệu:
        noise = phân vị 10% (mức khoảng lặng), peak = phân vị 95% (mức nguyên âm)
        T = noise + ratio * (peak - noise)
  4. Khung có STE > T -> tiếng nói, ngược lại -> khoảng lặng.
  5. Bỏ các đoạn "tiếng nói" ngắn hơn 60ms (nhiễu xung, tiếng click).
  6. Ràng buộc: khoảng lặng ngắn hơn 300ms nằm giữa 2 đoạn tiếng nói được gộp
     vào tiếng nói. Giữ lại đoạn tiếng nói dài nhất (mỗi file chỉ có 1 nguyên âm).
"""
import numpy as np

import config


def frame_signal(y: np.ndarray, frame_len=config.FRAME_LEN, hop_len=config.HOP_LEN):
    if len(y) < frame_len:
        y = np.pad(y, (0, frame_len - len(y)))
    n_frames = 1 + (len(y) - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    return y[idx]


def short_time_energy(y: np.ndarray) -> np.ndarray:
    frames = frame_signal(y)
    return np.sum(frames ** 2, axis=1)


def find_threshold(ste_db: np.ndarray, ratio=config.SEG_THRESHOLD_RATIO) -> float:
    noise = np.percentile(ste_db, 10)
    peak = np.percentile(ste_db, 95)
    return noise + ratio * (peak - noise)


def _runs(mask: np.ndarray):
    """Các đoạn liên tiếp mask=True, dạng danh sách (start, end) theo chỉ số khung."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def segment_vowel(y: np.ndarray, sr: int = config.SR):
    """Trả về (start_sample, end_sample, info) của đoạn nguyên âm."""
    ste = short_time_energy(y)
    ste_db = 10 * np.log10(ste + 1e-10)
    thr = find_threshold(ste_db)
    is_speech = ste_db > thr

    min_sil_frames = int(config.MIN_SILENCE_MS / config.HOP_MS)
    min_sp_frames = int(config.MIN_SPEECH_MS / config.HOP_MS)

    # (a) Tách các đoạn tiếng nói liên tiếp, bỏ các xung quá ngắn (tiếng click)
    segments = _runs(is_speech)
    segments = [(s, e) for s, e in segments if e - s + 1 >= min_sp_frames]
    if not segments:                             # không tìm thấy -> lấy cả file
        return 0, len(y), dict(ste_db=ste_db, thr=thr, mask=is_speech)

    # (b) Gộp các khoảng lặng ngắn (< MIN_SILENCE_MS) nằm giữa 2 đoạn tiếng nói
    merged = [segments[0]]
    for s, e in segments[1:]:
        if s - merged[-1][1] - 1 < min_sil_frames:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    segments = merged

    # Mỗi file chỉ có 1 nguyên âm -> chọn đoạn dài nhất
    s_f, e_f = max(segments, key=lambda se: se[1] - se[0])
    mask = np.zeros_like(is_speech)
    mask[s_f:e_f + 1] = True

    start = s_f * config.HOP_LEN
    end = min(len(y), e_f * config.HOP_LEN + config.FRAME_LEN)
    return start, end, dict(ste_db=ste_db, thr=thr, mask=mask)
