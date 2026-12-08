"""Trích 13 hệ số MFCC cho từng khung của vùng ổn định."""

import librosa
import numpy as np

from .cau_hinh import FRAME, HOP, N_MELS, N_MFCC, SAMPLE_RATE
from .phan_doan import Segment


def extract_mfcc(audio: np.ndarray, segment: Segment) -> np.ndarray:
    """Trả về ma trận (số khung ổn định, 13), một hàng cho mỗi khung."""
    stable = audio[segment.stable_start:segment.stable_end]
    rms = np.sqrt(np.mean(stable**2))
    if rms < 1e-10:
        raise ValueError("Vùng ổn định có năng lượng bằng hoặc gần bằng 0.")
    stable = stable * (0.1 / rms)  # Cùng mức RMS, giảm ảnh hưởng âm lượng thu.
    if len(stable) < FRAME:
        stable = np.pad(stable, (0, FRAME - len(stable)))
    coefficients = librosa.feature.mfcc(
        y=stable, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_mels=N_MELS,
        n_fft=FRAME, win_length=FRAME, hop_length=HOP, window="hamming",
        center=False, power=2.0, fmin=0.0, fmax=SAMPLE_RATE / 2,
        dct_type=2, norm="ortho", lifter=0,
    )
    return coefficients.T
