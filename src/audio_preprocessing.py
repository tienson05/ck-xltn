from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000
FRAME_LENGTH_MS = 25
FRAME_STEP_MS = 10
PRE_EMPHASIS_COEFFICIENT = 0.97
SILENCE_THRESHOLD_DB = 20.0
SILENCE_PADDING_MS = 100


def to_mono(audio):
    """Convert mono or channel-last audio samples to a mono float array."""
    signal = np.asarray(audio, dtype=np.float64)
    if signal.ndim == 2:
        if signal.shape[1] < 1:
            raise ValueError("Audio has no channels")
        signal = np.mean(signal, axis=1)
    elif signal.ndim != 1:
        raise ValueError("Audio must be a one- or two-dimensional array")
    if signal.size == 0:
        raise ValueError("Audio file is empty")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio contains NaN or Inf samples")
    return signal


def resample_audio(audio, source_sample_rate, target_sample_rate=TARGET_SAMPLE_RATE):
    """Resample mono audio with a polyphase anti-aliasing filter."""
    signal = to_mono(audio)
    if source_sample_rate < 1 or target_sample_rate < 1:
        raise ValueError("Sample rates must be positive")
    if source_sample_rate == target_sample_rate:
        return signal
    divisor = gcd(int(source_sample_rate), int(target_sample_rate))
    return resample_poly(
        signal,
        target_sample_rate // divisor,
        source_sample_rate // divisor,
    )


def trim_silence(
    audio,
    sample_rate,
    threshold_db=SILENCE_THRESHOLD_DB,
    padding_ms=SILENCE_PADDING_MS,
):
    """Trim edge silence using frame energy while retaining nearby speech context."""
    signal = to_mono(audio)
    if sample_rate < 1:
        raise ValueError("Sample rate must be positive")
    if threshold_db <= 0:
        raise ValueError("Silence threshold must be positive")
    if padding_ms < 0:
        raise ValueError("Silence padding must be non-negative")

    frame_length = max(1, round(sample_rate * FRAME_LENGTH_MS / 1000))
    hop_length = max(1, round(sample_rate * FRAME_STEP_MS / 1000))
    if signal.size < frame_length:
        analysis = np.pad(signal, (0, frame_length - signal.size))
    else:
        frame_count = 1 + int(np.ceil((signal.size - frame_length) / hop_length))
        padded_length = (frame_count - 1) * hop_length + frame_length
        analysis = np.pad(signal, (0, max(0, padded_length - signal.size)))

    frames = np.lib.stride_tricks.sliding_window_view(analysis, frame_length)[
        ::hop_length
    ]
    energy = np.mean(np.square(frames), axis=1)
    peak_energy = float(np.max(energy))
    if peak_energy <= 1e-12:
        return signal.copy()
    threshold = peak_energy * 10 ** (-threshold_db / 10)
    active = np.flatnonzero(energy >= threshold)
    if active.size == 0:
        return signal.copy()

    padding = round(sample_rate * padding_ms / 1000)
    start = max(0, int(active[0] * hop_length) - padding)
    end = min(
        signal.size,
        int(active[-1] * hop_length + frame_length) + padding,
    )
    return signal[start:end]


def pre_emphasis(audio, coefficient=PRE_EMPHASIS_COEFFICIENT):
    """Apply first-order pre-emphasis while preserving the first sample."""
    signal = to_mono(audio)
    if not 0 <= coefficient < 1:
        raise ValueError("Pre-emphasis coefficient must be in [0, 1)")
    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    emphasized[1:] = signal[1:] - coefficient * signal[:-1]
    return emphasized


def frame_signal(audio, sample_rate, frame_length_ms=FRAME_LENGTH_MS,
                 frame_step_ms=FRAME_STEP_MS):
    """Return chronological Hamming-windowed frames, padding only the final frame."""
    signal = to_mono(audio)
    if sample_rate < 1 or frame_length_ms <= 0 or frame_step_ms <= 0:
        raise ValueError("Sample rate and frame durations must be positive")

    frame_length = max(1, round(sample_rate * frame_length_ms / 1000))
    frame_step = max(1, round(sample_rate * frame_step_ms / 1000))
    frame_count = max(1, 1 + int(np.ceil(max(0, signal.size - frame_length) / frame_step)))
    required_length = (frame_count - 1) * frame_step + frame_length
    padded = np.pad(signal, (0, max(0, required_length - signal.size)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[
        ::frame_step
    ][:frame_count]
    return frames * np.hamming(frame_length)[None, :]


def load_audio(path, target_sample_rate=TARGET_SAMPLE_RATE,
               silence_threshold_db=SILENCE_THRESHOLD_DB,
               silence_padding_ms=SILENCE_PADDING_MS):
    """Load a WAV file, convert to mono, resample, and trim edge silence."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    audio, source_sample_rate = sf.read(audio_path, dtype="float64", always_2d=True)
    if source_sample_rate < 1:
        raise ValueError(f"Invalid sample rate in {audio_path}")
    mono = to_mono(audio)
    resampled = resample_audio(mono, source_sample_rate, target_sample_rate)
    trimmed = trim_silence(
        resampled,
        target_sample_rate,
        silence_threshold_db,
        silence_padding_ms,
    )
    return trimmed, target_sample_rate


def preprocess_audio(audio, sample_rate, target_sample_rate=TARGET_SAMPLE_RATE,
                     silence_threshold_db=SILENCE_THRESHOLD_DB,
                     pre_emphasis_coefficient=PRE_EMPHASIS_COEFFICIENT,
                     silence_padding_ms=SILENCE_PADDING_MS):
    """Apply the shared mono, resampling, silence-trimming, and pre-emphasis pipeline."""
    mono = to_mono(audio)
    resampled = resample_audio(mono, sample_rate, target_sample_rate)
    trimmed = trim_silence(
        resampled,
        target_sample_rate,
        silence_threshold_db,
        silence_padding_ms,
    )
    return pre_emphasis(trimmed, pre_emphasis_coefficient), target_sample_rate


def preprocess_file(path, target_sample_rate=TARGET_SAMPLE_RATE,
                    silence_threshold_db=SILENCE_THRESHOLD_DB,
                    pre_emphasis_coefficient=PRE_EMPHASIS_COEFFICIENT,
                    silence_padding_ms=SILENCE_PADDING_MS):
    """Load and preprocess a file using the same operations as training/inference."""
    audio, sample_rate = load_audio(
        path,
        target_sample_rate=target_sample_rate,
        silence_threshold_db=silence_threshold_db,
        silence_padding_ms=silence_padding_ms,
    )
    return pre_emphasis(audio, pre_emphasis_coefficient), sample_rate
