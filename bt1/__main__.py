"""Train, evaluate, and run the vowel classifier."""
from __future__ import annotations

import argparse
import csv
import json
import wave
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .audio import (
    FFT_SIZES,
    FRAME_SIZE,
    HOP_SIZE,
    SAMPLE_RATE,
    TRAIN_DIR,
    VOWELS,
    dataset_spectra,
    load_splits,
    mean_spectrum,
    read_wave,
    recordings,
    segment,
    spectrum_frames,
)
from .model import NORMALIZATIONS, THRESHOLD_RATIOS, distances, normalize, select_settings
from .verification import verify_results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def preprocess(root: Path, output: Path, ratio: float) -> None:
    from . import plots

    train, test = load_splits(root)
    rows = []
    for split, entries in (("train", train), ("test", test)):
        for record in entries:
            signal = read_wave(record.path)
            try:
                region = segment(signal, ratio)
            except ValueError as error:
                raise ValueError(f"{record.path}: {error}") from error
            rows.append({
                "split": split,
                "file": record.path.relative_to(root).as_posix(),
                "speaker": record.speaker,
                "vowel": VOWELS[record.label],
                "duration_s": len(signal) / SAMPLE_RATE,
                "start_s": region.start / SAMPLE_RATE,
                "end_s": region.end / SAMPLE_RATE,
                "stable_start_s": region.stable_start / SAMPLE_RATE,
                "stable_end_s": region.stable_end / SAMPLE_RATE,
                "threshold_rms": region.threshold,
            })
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "segment_stats.csv", rows)
    demo = train[0]
    signal = read_wave(demo.path)
    plots.segmentation(output / "segmentation.svg", signal, segment(signal, ratio),
                       SAMPLE_RATE, f"{demo.speaker}/{demo.path.name}")
    print(f"Phân đoạn {len(train)} file train và {len(test)} file test. Kết quả: {output.resolve()}")


def validate(root: Path, output: Path) -> None:
    train = recordings(root / TRAIN_DIR, 28)
    settings, _, trials = select_settings(
        [read_wave(record.path) for record in train], train, NORMALIZATIONS
    )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation.csv", trials)
    (output / "validation_settings.json").write_text(
        json.dumps(asdict(settings), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Ngưỡng tương đối {settings.threshold_ratio:g}, chuẩn hóa {settings.normalization}. "
          f"Kết quả: {output.resolve()}")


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


def evaluate(root: Path, output: Path, model_output: Path, normalizations: tuple[str, ...]) -> None:
    train, test = load_splits(root)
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
    model_output.parent.mkdir(parents=True, exist_ok=True)
    with model_output.open("wb") as model_file:
        np.savez_compressed(
            model_file,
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
    preparation = commands.add_parser("preprocess", help="kiểm tra dữ liệu và xuất phân đoạn")
    preparation.add_argument("--dataset", type=Path, required=True)
    preparation.add_argument("--output", type=Path, default=Path("results/bt1/preprocess"))
    preparation.add_argument("--threshold-ratio", type=float, choices=THRESHOLD_RATIOS,
                             default=THRESHOLD_RATIOS[0])
    validation = commands.add_parser("validate", help="chọn thông số trên tập huấn luyện")
    validation.add_argument("--dataset", type=Path, required=True)
    validation.add_argument("--output", type=Path, default=Path("results/bt1/validation"))
    evaluation = commands.add_parser("evaluate", help="huấn luyện và kiểm thử ba cấu hình")
    evaluation.add_argument("--dataset", type=Path, required=True, help="thư mục Dataset_vowels")
    evaluation.add_argument("--output", type=Path, help="thư mục lưu kết quả")
    evaluation.add_argument("--model-output", type=Path, help="đường dẫn lưu mô hình NPZ")
    evaluation.add_argument("--baseline", action="store_true", help="dùng phổ FFT chưa chuẩn hóa")
    verification = commands.add_parser("verify", help="đối chiếu các file kết quả đã xuất")
    verification.add_argument("--dataset", type=Path, required=True)
    verification.add_argument("--output", type=Path, default=Path("results/bt1"))
    single = commands.add_parser("predict", help="nhận dạng một file WAV")
    single.add_argument("file", type=Path)
    single.add_argument("--model", type=Path, default=Path("results/bt1/model.npz"))
    single.add_argument("--n-fft", type=int, choices=FFT_SIZES)
    args = parser.parse_args()
    try:
        if args.command == "preprocess":
            preprocess(args.dataset, args.output, args.threshold_ratio)
        elif args.command == "validate":
            validate(args.dataset, args.output)
        elif args.command == "evaluate":
            modes = ("none",) if args.baseline else NORMALIZATIONS
            default_output = Path("results/bt1-baseline" if args.baseline else "results/bt1")
            output = args.output or default_output
            evaluate(args.dataset, output, args.model_output or output / "model.npz", modes)
        elif args.command == "verify":
            verify_results(args.dataset, args.output)
        else:
            predict(args.file, args.model, args.n_fft)
    except (OSError, ValueError, wave.Error) as error:
        parser.exit(1, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
