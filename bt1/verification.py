"""Verify that the published BT1 result files agree with the test split."""
from collections import Counter
import csv
from pathlib import Path

from .audio import FFT_SIZES, TEST_DIR, VOWELS, recordings


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: thiếu cột bắt buộc")
        rows = list(reader)
    if any(row.get(field) in (None, "") for row in rows for field in required):
        raise ValueError(f"{path}: có ô dữ liệu trống")
    return rows


def verify_results(dataset: Path, output: Path) -> None:
    expected = {
        record.path.relative_to(dataset).as_posix(): VOWELS[record.label]
        for record in recordings(dataset / TEST_DIR, 14)
    }
    seen: dict[int, set[str]] = {size: set() for size in FFT_SIZES}
    pairs = Counter()
    predictions = read_rows(output / "predictions.csv", {"n_fft", "file", "actual", "predicted", "result"})
    for row in predictions:
        size = int(row["n_fft"])
        file, actual, predicted = row["file"], row["actual"], row["predicted"]
        if size not in seen or file not in expected or file in seen[size]:
            raise ValueError(f"Dự đoán ngoài tập test hoặc bị trùng: N_FFT={size}, {file}")
        if actual != expected[file] or predicted not in VOWELS:
            raise ValueError(f"Nhãn không hợp lệ: N_FFT={size}, {file}")
        if row["result"] != ("Đúng" if actual == predicted else "Sai"):
            raise ValueError(f"Cột Đúng/Sai không khớp: N_FFT={size}, {file}")
        seen[size].add(file)
        pairs[size, actual, predicted] += 1

    total = len(expected)
    for size, files in seen.items():
        if files != expected.keys():
            raise ValueError(f"N_FFT={size}: có {len(files)}/{total} dự đoán")

    correct = {size: sum(pairs[size, vowel, vowel] for vowel in VOWELS) for size in FFT_SIZES}
    scores = read_rows(output / "accuracy.csv", {"n_fft", "correct", "total", "accuracy_percent"})
    if sorted(int(row["n_fft"]) for row in scores) != list(FFT_SIZES):
        raise ValueError("Bảng độ chính xác cần đúng một dòng cho mỗi N_FFT")
    for row in scores:
        size = int(row["n_fft"])
        accuracy = round(100 * correct[size] / total, 6)
        if (int(row["correct"]), int(row["total"]), float(row["accuracy_percent"])) != (
            correct[size], total, accuracy
        ):
            raise ValueError(f"Bảng độ chính xác không khớp dự đoán ở N_FFT={size}")

    best_size = max(FFT_SIZES, key=lambda size: (correct[size], -size))
    matrix = read_rows(output / "confusion_matrix.csv", {"actual", *VOWELS})
    if [row["actual"] for row in matrix] != list(VOWELS):
        raise ValueError("Nhãn thật trong ma trận phải theo thứ tự a, e, i, o, u")
    for row in matrix:
        actual = row["actual"]
        if any(int(row[vowel]) != pairs[best_size, actual, vowel] for vowel in VOWELS):
            raise ValueError(f"Hàng /{actual}/ trong ma trận không khớp dự đoán ở N_FFT={best_size}")

    print(f"Đủ {total} dự đoán mỗi FFT. Bảng độ chính xác và ma trận N_FFT={best_size} khớp.")
