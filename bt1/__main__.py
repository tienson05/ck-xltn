"""Train, evaluate, and run the vowel classifier."""
from __future__ import annotations

import argparse
import csv
import json
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

VOWELS = ("a", "e", "i", "o", "u")
FFT_SIZES = (512, 1024, 2048)
SAMPLE_RATE = 16000
FRAME_SIZE = 400
HOP_SIZE = 160
WINDOW = np.hamming(FRAME_SIZE)
THRESHOLD_RATIOS = (0.12, 0.08, 0.18, 0.25)
NORMALIZATIONS = ("none", "l2", "l1")
TRAIN_DIR = "NguyenAmHuanLuyen-16k"
TEST_DIR = "NguyenAmKiemThu-16k"


@dataclass(frozen=True)
class Settings:
    threshold_ratio: float
    normalization: str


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


def normalize(vectors: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return vectors
    order = {"l1": 1, "l2": 2}[mode]
    norm = np.linalg.norm(vectors, ord=order, axis=-1, keepdims=True)
    return np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm > 0)


def distances(vectors: np.ndarray, templates: np.ndarray) -> np.ndarray:
    return np.linalg.norm(vectors[..., None, :] - templates, axis=-1)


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


def leave_one_speaker_out(vectors: np.ndarray) -> int:
    """Vectors are ordered by speaker, then by vowel, with one file per pair."""
    by_speaker = vectors.reshape(-1, len(VOWELS), vectors.shape[-1])
    templates = (by_speaker.sum(axis=0) - by_speaker) / (len(by_speaker) - 1)
    labels = distances(by_speaker, templates[:, None, :, :]).argmin(axis=-1)
    return int(np.sum(labels == np.arange(len(VOWELS))))


def select_settings(
    samples: list[np.ndarray], train: list[Recording], normalizations: tuple[str, ...]
) -> tuple[Settings, dict[int, np.ndarray], list[dict]]:
    best_correct = -1
    validation = []
    for ratio in THRESHOLD_RATIOS:
        spectra = dataset_spectra(samples, ratio, train)
        for normalization in normalizations:
            correct = {
                size: leave_one_speaker_out(normalize(matrix, normalization))
                for size, matrix in spectra.items()
            }
            score = sum(correct.values())
            validation.append({
                "threshold_ratio": ratio,
                "normalization": normalization,
                **{f"correct_{size}": count for size, count in correct.items()},
                "total_correct": score,
                "total_trials": len(train) * len(FFT_SIZES),
            })
            if score > best_correct:
                best_correct = score
                best_settings = Settings(ratio, normalization)
                best_spectra = spectra
    return best_settings, best_spectra, validation


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def matrix_summary(matrix: np.ndarray) -> dict:
    correct = matrix.diagonal()
    errors = matrix.sum(axis=1) - correct
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    max_error = int(off_diagonal.max())
    return {
        "most_correct": [VOWELS[i] for i in np.flatnonzero(correct == correct.max())],
        "most_correct_count": int(correct.max()),
        "most_errors": [VOWELS[i] for i in np.flatnonzero(errors == errors.max())],
        "most_errors_count": int(errors.max()),
        "most_confused": [
            {"actual": VOWELS[i], "predicted": VOWELS[j], "count": max_error}
            for i, j in np.argwhere(off_diagonal == max_error) if max_error
        ],
    }


def evaluate(root: Path, output: Path, normalizations: tuple[str, ...]) -> None:
    train = recordings(root / TRAIN_DIR, 28)
    test = recordings(root / TEST_DIR, 14)
    overlap = {record.speaker for record in train} & {record.speaker for record in test}
    if overlap:
        raise ValueError(f"Hai tập trùng mã người nói: {', '.join(sorted(overlap))}")

    train_samples = [read_wave(record.path) for record in train]
    settings, train_spectra, validation = select_settings(train_samples, train, normalizations)
    print(f"Tham số từ train: ngưỡng tương đối {settings.threshold_ratio:g}, "
          f"chuẩn hóa {settings.normalization}", flush=True)
    test_samples = [read_wave(record.path) for record in test]
    test_spectra = dataset_spectra(test_samples, settings.threshold_ratio, test)
    truth = np.array([record.label for record in test])
    predictions = []
    scores = []
    templates_by_size = {}
    matrices = {}
    for size in FFT_SIZES:
        train_vectors = normalize(train_spectra[size], settings.normalization)
        templates = train_vectors.reshape(28, len(VOWELS), size).mean(axis=0)
        templates_by_size[size] = templates
        test_vectors = normalize(test_spectra[size], settings.normalization)
        all_distances = distances(test_vectors, templates)
        labels = all_distances.argmin(axis=1)
        matrix = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
        np.add.at(matrix, (truth, labels), 1)
        matrices[size] = matrix
        correct = int(np.trace(matrix))
        scores.append({
            "n_fft": size,
            "correct": correct,
            "total": len(test),
            "accuracy_percent": round(100 * correct / len(test), 6),
        })
        for record, label, row in zip(test, labels, all_distances, strict=True):
            predictions.append({
                "n_fft": size,
                "file": record.path.relative_to(root).as_posix(),
                "speaker": record.speaker,
                "actual": VOWELS[record.label],
                "predicted": VOWELS[label],
                "result": "Đúng" if record.label == label else "Sai",
                **{f"distance_{vowel}": float(value) for vowel, value in zip(VOWELS, row)},
            })

    # Smaller FFT wins a tie for the matrix and the single-file preset.
    best = max(scores, key=lambda row: (row["correct"], -row["n_fft"]))
    best_size = best["n_fft"]
    matrix = matrices[best_size]
    confusion = matrix_summary(matrix)
    tests_wrong = [row for row in predictions
                   if row["n_fft"] == best_size and row["result"] == "Sai"]
    example = None
    if tests_wrong:
        pair = confusion["most_confused"][0]
        example = next(row for row in tests_wrong
                       if (row["actual"], row["predicted"]) == (pair["actual"], pair["predicted"]))
    summary = {
        "settings": asdict(settings),
        "sample_rate": SAMPLE_RATE,
        "frame_samples": FRAME_SIZE,
        "hop_samples": HOP_SIZE,
        "train_speakers": 28,
        "test_speakers": 14,
        "scores": scores,
        "best_n_fft": best_size,
        "tied_best_n_fft": [row["n_fft"] for row in scores if row["correct"] == best["correct"]],
        "vowels": VOWELS,
        "confusion_matrix": matrix.tolist(),
        **confusion,
        "error_example": example,
    }

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation.csv", validation)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "accuracy.csv", scores)
    write_csv(output / "confusion_matrix.csv", [
        {"actual": vowel, **dict(zip(VOWELS, row))}
        for vowel, row in zip(VOWELS, matrix.tolist(), strict=True)
    ])
    np.savez_compressed(
        output / "model.npz",
        best_n_fft=best_size,
        threshold_ratio=settings.threshold_ratio,
        normalization=settings.normalization,
        **{f"templates_{size}": data for size, data in templates_by_size.items()},
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_figures(
        output, train[0], train_samples[0], settings, templates_by_size,
        normalize(test_spectra[best_size], settings.normalization),
        truth, best_size, matrix, example, root,
    )
    for row in scores:
        print(f"N_FFT={row['n_fft']:4d}  {row['correct']:2d}/{row['total']}  "
              f"{row['accuracy_percent']:.2f}%")
    print(f"Ma trận: N_FFT={best_size}. Kết quả: {output.resolve()}")


def write_figures(
    output, demo, demo_signal, settings, templates, test_vectors, truth, best_size,
    matrix, example, root,
) -> None:
    from . import plots

    plots.spectra(output, templates, SAMPLE_RATE, VOWELS, settings.normalization)
    plots.confusion(output, matrix, best_size, VOWELS)
    plots.scatter(output, test_vectors, truth, best_size, SAMPLE_RATE, VOWELS)
    plots.segmentation(output / "segmentation.svg", demo_signal,
                       segment(demo_signal, settings.threshold_ratio),
                       SAMPLE_RATE, f"{demo.speaker}/{demo.path.name}")
    if example:
        signal = read_wave(root / example["file"])
        plots.segmentation(output / "error_segmentation.svg", signal,
                           segment(signal, settings.threshold_ratio), SAMPLE_RATE,
                           f"{example['speaker']}/{Path(example['file']).name}")
    else:
        (output / "error_segmentation.svg").unlink(missing_ok=True)


def predict(path: Path, model: Path, n_fft: int | None) -> None:
    with np.load(model, allow_pickle=False) as saved:
        size = n_fft if n_fft is not None else int(saved["best_n_fft"])
        ratio = float(saved["threshold_ratio"])
        normalization = str(saved["normalization"])
        templates = saved[f"templates_{size}"]
    signal = read_wave(path)
    region = segment(signal, ratio)
    vector = normalize(mean_spectrum(spectrum_frames(signal, region), size), normalization)
    values = distances(vector[None, :], templates)[0]
    print(f"Dự đoán: /{VOWELS[values.argmin()]}/  (N_FFT={size})")
    print("  ".join(f"/{vowel}/={value:.6f}" for vowel, value in zip(VOWELS, values)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="huấn luyện và kiểm thử ba cấu hình")
    evaluation.add_argument("--dataset", type=Path, required=True, help="thư mục Dataset_vowels")
    evaluation.add_argument("--output", type=Path, help="thư mục lưu kết quả")
    evaluation.add_argument("--baseline", action="store_true", help="dùng phổ FFT chưa chuẩn hóa")
    single = commands.add_parser("predict", help="nhận dạng một file WAV")
    single.add_argument("file", type=Path)
    single.add_argument("--model", type=Path, default=Path("results/bt1/model.npz"))
    single.add_argument("--n-fft", type=int, choices=FFT_SIZES)
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            modes = ("none",) if args.baseline else NORMALIZATIONS
            default_output = Path("results/bt1-baseline" if args.baseline else "results/bt1")
            evaluate(args.dataset, args.output or default_output, modes)
        else:
            predict(args.file, args.model, args.n_fft)
    except (OSError, ValueError, wave.Error) as error:
        parser.exit(1, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
