"""WAV input, short-time segmentation and FFT features for BT1."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import numpy as np

VOWELS = ("a", "e", "i", "o", "u")
FFT_SIZES = (512, 1024, 2048)
SAMPLE_RATE = 16000
FRAME_SIZE = 400
HOP_SIZE = 160
WINDOW = np.hamming(FRAME_SIZE)
TRAIN_DIR = "NguyenAmHuanLuyen-16k"
TEST_DIR = "NguyenAmKiemThu-16k"


@dataclass(frozen=True)
class Recording:
    path: Path
    speaker: str
    label: int


@dataclass(frozen=True)
class Segmentation:
    start: int
    end: int
    stable_start: int
    stable_end: int
    starts: np.ndarray
    rms: np.ndarray
    threshold: float


def read_wave(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
            SAMPLE_RATE, 1, 2
        ) or audio.getcomptype() != "NONE":
            raise ValueError(f"{path}: yêu cầu WAV PCM 16-bit, mono, 16 kHz")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    if samples.size < FRAME_SIZE:
        raise ValueError(f"{path}: cần ít nhất {FRAME_SIZE} mẫu")
    return samples.astype(np.float64) / 32768


def recordings(folder: Path, expected_speakers: int) -> list[Recording]:
    if not folder.is_dir():
        raise ValueError(f"Không tìm thấy thư mục dữ liệu: {folder}")
    speakers = sorted(path for path in folder.iterdir() if path.is_dir())
    if len(speakers) != expected_speakers:
        raise ValueError(f"{folder}: cần {expected_speakers} người, có {len(speakers)}")
    result = []
    for speaker in speakers:
        wavs = {path.stem: path for path in speaker.glob("*.wav")}
        if wavs.keys() != set(VOWELS):
            raise ValueError(f"{speaker}: yêu cầu đúng năm file a/e/i/o/u.wav")
        result.extend(Recording(wavs[vowel], speaker.name, label)
                      for label, vowel in enumerate(VOWELS))
    return result


def load_splits(root: Path) -> tuple[list[Recording], list[Recording]]:
    train = recordings(root / TRAIN_DIR, 28)
    test = recordings(root / TEST_DIR, 14)
    overlap = {record.speaker for record in train} & {record.speaker for record in test}
    if overlap:
        raise ValueError(f"Hai tập trùng mã người nói: {', '.join(sorted(overlap))}")
    return train, test


def frames(samples: np.ndarray) -> np.ndarray:
    """Use complete frames, with a zero-padded frame for a very short segment."""
    if samples.size < FRAME_SIZE:
        samples = np.pad(samples, (0, FRAME_SIZE - samples.size))
    return np.lib.stride_tricks.sliding_window_view(samples, FRAME_SIZE)[::HOP_SIZE]


def segment(samples: np.ndarray, threshold_ratio: float) -> Segmentation:
    signal_frames = frames(samples)
    rms = np.sqrt(np.mean(signal_frames ** 2, axis=1))
    starts = np.arange(len(rms)) * HOP_SIZE
    peak = int(np.argmax(rms))
    if rms[peak] < 1e-5:
        raise ValueError("tín hiệu hầu như im lặng")
    noise_floor = float(np.quantile(rms, 0.20))
    threshold = noise_floor + threshold_ratio * (rms[peak] - noise_floor)
    active = np.flatnonzero(rms >= threshold)

    # Join brief dips of up to three inactive frames and keep the region
    # containing the maximum RMS. This excludes isolated noise at either end.
    runs = np.split(active, np.flatnonzero(np.diff(active) > 4) + 1)
    run = next(group for group in runs if group[0] <= peak <= group[-1])
    start = int(starts[run[0]])
    end = min(int(starts[run[-1]]) + FRAME_SIZE, samples.size)
    first_third = start + (end - start) // 3
    second_third = start + 2 * (end - start) // 3
    return Segmentation(start, end, first_third, second_third, starts, rms, threshold)


def spectrum_frames(samples: np.ndarray, region: Segmentation) -> np.ndarray:
    selected = frames(samples[region.stable_start:region.stable_end])
    return (selected - selected.mean(axis=1, keepdims=True)) * WINDOW


def mean_spectrum(windowed: np.ndarray, n_fft: int) -> np.ndarray:
    return np.abs(np.fft.fft(windowed, n=n_fft, axis=1)).mean(axis=0)


def dataset_spectra(
    samples: list[np.ndarray], ratio: float, entries: list[Recording]
) -> dict[int, np.ndarray]:
    windowed = []
    for signal, entry in zip(samples, entries, strict=True):
        try:
            windowed.append(spectrum_frames(signal, segment(signal, ratio)))
        except ValueError as error:
            raise ValueError(f"{entry.path}: {error}") from error
    return {
        size: np.stack([mean_spectrum(data, size) for data in windowed])
        for size in FFT_SIZES
    }
