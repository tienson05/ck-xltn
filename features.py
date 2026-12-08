"""
Trích xuất chuỗi vector đặc trưng MFCC cho HMM.

Khác với BT1-2 (lấy trung bình các khung ở 1/3 giữa thành 1 vector), ở BT3 HMM
mô hình hoá CẢ CHUỖI khung theo thời gian, nên ta giữ nguyên chuỗi MFCC của
toàn bộ đoạn nguyên âm (sau khi bỏ khoảng lặng 2 đầu).

    N_MFCC = 13 : 13 hệ số MFCC tĩnh (c0..c12)
    N_MFCC = 26 : 13 tĩnh + 13 delta (đặc trưng động bậc 1)
    N_MFCC = 39 : 13 tĩnh + 13 delta + 13 delta-delta (đặc trưng động bậc 2)
"""
import pickle

import librosa
import numpy as np

import config
from segmentation import segment_vowel


def load_wav(path):
    y, _ = librosa.load(path, sr=config.SR)
    return y


def mfcc_static(y: np.ndarray) -> np.ndarray:
    """MFCC 13 chiều, shape (T, 13)."""
    m = librosa.feature.mfcc(
        y=y, sr=config.SR, n_mfcc=13, n_fft=config.N_FFT,
        win_length=config.FRAME_LEN, hop_length=config.HOP_LEN,
        n_mels=config.N_MELS, center=False,
    )
    return m.T


def add_deltas(mfcc: np.ndarray, n_mfcc: int) -> np.ndarray:
    """Ghép thêm delta / delta-delta để được 13, 26 hoặc 39 chiều."""
    feats = [mfcc]
    if n_mfcc >= 26:
        feats.append(librosa.feature.delta(mfcc.T, order=1, width=5, mode="nearest").T)
    if n_mfcc >= 39:
        feats.append(librosa.feature.delta(mfcc.T, order=2, width=5, mode="nearest").T)
    return np.hstack(feats)


def extract(path, n_mfcc: int = 39) -> np.ndarray:
    """File wav -> chuỗi đặc trưng (T, n_mfcc) của đoạn nguyên âm."""
    y = load_wav(path)
    s, e, _ = segment_vowel(y)
    return add_deltas(mfcc_static(y[s:e]), n_mfcc)


def extract_dataset(samples, n_mfcc: int, cache_name: str | None = None):
    """Trích đặc trưng cho cả danh sách Sample, có cache để chạy lại nhanh."""
    if cache_name:
        cache_file = config.CACHE_DIR / f"{cache_name}_mfcc{n_mfcc}.pkl"
        if cache_file.exists():
            return pickle.loads(cache_file.read_bytes())
    feats = [extract(s.path, n_mfcc) for s in samples]
    if cache_name:
        cache_file.write_bytes(pickle.dumps(feats))
    return feats
