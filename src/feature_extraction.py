import numpy as np
from scipy.fft import dct

from src.audio_preprocessing import (
    FRAME_LENGTH_MS,
    FRAME_STEP_MS,
    TARGET_SAMPLE_RATE,
    frame_signal,
    preprocess_file,
)


N_STATIC_MFCC = 13
N_FEATURES = 39
N_MEL_FILTERS = 26
N_FFT = 512
DELTA_WINDOW_RADIUS = 2


def hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(sample_rate=TARGET_SAMPLE_RATE, n_fft=N_FFT,
                   n_filters=N_MEL_FILTERS):
    if sample_rate < 1 or n_fft < 2 or n_filters < 1:
        raise ValueError("Invalid sample rate, FFT size, or mel-filter count")

    mel_points = np.linspace(
        hz_to_mel(0.0),
        hz_to_mel(sample_rate / 2),
        n_filters + 2,
    )
    bin_points = np.floor((n_fft + 1) * mel_to_hz(mel_points) / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float64)

    for filter_index in range(n_filters):
        left, center, right = bin_points[filter_index:filter_index + 3]
        if center <= left or right <= center:
            raise ValueError("Mel filter has zero width; increase n_fft or reduce n_filters")
        filters[filter_index, left:center] = (
            np.arange(left, center) - left
        ) / (center - left)
        filters[filter_index, center:right] = (
            right - np.arange(center, right)
        ) / (right - center)
    return filters


def static_mfcc(windowed_frames, sample_rate=TARGET_SAMPLE_RATE,
                n_mfcc=N_STATIC_MFCC, n_fft=N_FFT,
                n_mel_filters=N_MEL_FILTERS):
    """Compute orthonormal-DCT MFCCs for every Hamming-windowed frame."""
    frames = np.asarray(windowed_frames, dtype=np.float64)
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError("Expected a non-empty (frames, samples) array")
    if n_mfcc < 1 or n_mfcc > n_mel_filters:
        raise ValueError("n_mfcc must be between 1 and the number of mel filters")
    if n_fft < frames.shape[1]:
        raise ValueError("n_fft must be at least as large as the frame length")
    if not np.all(np.isfinite(frames)):
        raise ValueError("Windowed frames contain NaN or Inf")

    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power_spectrum = np.square(np.abs(spectrum)) / n_fft
    energies = power_spectrum @ mel_filterbank(sample_rate, n_fft, n_mel_filters).T
    log_energies = np.log(np.maximum(energies, np.finfo(np.float64).eps))
    coefficients = dct(log_energies, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return coefficients


def delta(features, radius=DELTA_WINDOW_RADIUS):
    """Estimate time derivatives with a centered regression window."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("Expected a non-empty (frames, coefficients) array")
    if radius < 1:
        raise ValueError("Delta window radius must be positive")
    if values.shape[0] == 1:
        return np.zeros_like(values)

    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    denominator = 2 * sum(offset * offset for offset in range(1, radius + 1))
    result = np.zeros_like(values)
    for offset in range(1, radius + 1):
        result += offset * (
            padded[radius + offset:radius + offset + len(values)]
            - padded[radius - offset:radius - offset + len(values)]
        )
    return result / denominator


def extract_components(path, target_sample_rate=TARGET_SAMPLE_RATE):
    """Return MFCC, Delta, Delta-Delta, and preprocessed audio for one WAV."""
    signal, sample_rate = preprocess_file(
        path, target_sample_rate=target_sample_rate
    )
    windowed_frames = frame_signal(
        signal,
        sample_rate,
        frame_length_ms=FRAME_LENGTH_MS,
        frame_step_ms=FRAME_STEP_MS,
    )
    n_fft = max(N_FFT, 2 ** int(np.ceil(np.log2(windowed_frames.shape[1]))))
    mfcc = static_mfcc(
        windowed_frames,
        sample_rate=sample_rate,
        n_mfcc=N_STATIC_MFCC,
        n_fft=n_fft,
    )
    delta_mfcc = delta(mfcc)
    delta_delta_mfcc = delta(delta_mfcc)
    return {
        "audio": signal,
        "sample_rate": sample_rate,
        "frames": windowed_frames,
        "mfcc": mfcc,
        "delta": delta_mfcc,
        "delta_delta": delta_delta_mfcc,
    }


def extract_features(path, target_sample_rate=TARGET_SAMPLE_RATE):
    """Return chronological (T, 39) MFCC, Delta, and Delta-Delta features."""
    components = extract_components(path, target_sample_rate)
    features = np.concatenate(
        (components["mfcc"], components["delta"], components["delta_delta"]),
        axis=1,
    )
    if features.ndim != 2 or features.shape[1] != N_FEATURES:
        raise ValueError(f"Expected feature shape (T, {N_FEATURES}), got {features.shape}")
    if not np.all(np.isfinite(features)):
        raise ValueError(f"Non-finite MFCC features extracted from {path}")
    return features
