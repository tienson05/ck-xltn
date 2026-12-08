"""Chạy toàn bộ bài nhận dạng nguyên âm bằng MFCC và K-means."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from nguyen_am.cau_hinh import K_VALUES
from nguyen_am.danh_gia import evaluate
from nguyen_am.du_lieu import read_dataset
from nguyen_am.huan_luyen import fit_centers, prepare_training_features
from nguyen_am.xuat_ket_qua import export_results


ROOT = Path(__file__).resolve().parent


def run(train_path: Path, test_path: Path, output: Path) -> None:
    # Đọc WAV, tách khoảng lặng và trích MFCC cho cả hai tập.
    train = read_dataset(train_path)
    test = read_dataset(test_path, keep_wav=True)
    train_speakers = {r.speaker for r in train}
    test_speakers = {r.speaker for r in test}
    overlap = train_speakers & test_speakers
    if overlap:
        raise ValueError(f"Hai tập có mã người nói trùng nhau: {sorted(overlap)}")

    # Học tâm chỉ từ các khung ổn định trong tập huấn luyện.
    frames_by_vowel, plot_vectors = prepare_training_features(train)
    models = {k: fit_centers(frames_by_vowel, k) for k in K_VALUES}

    # Nhận dạng và chấm điểm trên tập kiểm thử.
    evaluation = evaluate(test, models)
    for k, correct in evaluation.correct.items():
        print(f"K={k}   {correct}/{len(test)}   {100 * correct / len(test):.2f}%")
    export_results(output, train, test, plot_vectors, evaluation, frames_by_vowel["a"], models)
    print(f"K = {evaluation.best_k} | {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "du_lieu" / "NguyenAmHuanLuyen-16k",
                        help="Thư mục hoặc ZIP huấn luyện")
    parser.add_argument("--test", type=Path, default=ROOT / "du_lieu" / "NguyenAmKiemThu-16k",
                        help="Thư mục hoặc ZIP kiểm thử")
    parser.add_argument("--out", type=Path, default=ROOT / "ket_qua",
                        help="Thư mục lưu CSV, hình PNG và báo cáo")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.train, args.test, args.out)


if __name__ == "__main__":
    main()
