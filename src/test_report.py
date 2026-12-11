"""Run the complete isolated-word test workflow and export its reports."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.final_recognition import recognize_wav_files
from src.final_training import DEFAULT_FINAL_MODEL_DIR
from src.speech_hmm import label_id_for_file, load_labels
from src.viterbi_visualization import visualize_test_samples


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_wavs(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    if root.is_file():
        files = [root] if root.suffix.lower() == ".wav" else []
    elif root.is_dir():
        files = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )
    else:
        raise ValueError(f"Dataset path is neither a file nor a directory: {root}")
    if not files:
        raise ValueError(f"No WAV files found under {root}")
    return files


def assess_overlap(test_dir, train_dir):
    test_files = collect_wavs(test_dir)
    train_files = collect_wavs(train_dir)
    speaker_pattern = re.compile(r"^([A-Z])\d+$", re.IGNORECASE)

    def dataset_speakers(files, dataset_name):
        speakers = set()
        for path in files:
            match = speaker_pattern.fullmatch(path.stem)
            if not match:
                raise ValueError(
                    f"Cannot determine speaker from {dataset_name} WAV filename "
                    f"{path.name}; expected a name such as A01.wav"
                )
            speakers.add(match.group(1).upper())
        return speakers

    stem_overlap = sorted(
        {path.stem.upper() for path in test_files}
        & {path.stem.upper() for path in train_files}
    )
    train_hashes = {file_hash(path): path for path in train_files}
    exact_duplicates = []
    for test_path in test_files:
        duplicate = train_hashes.get(file_hash(test_path))
        if duplicate is not None:
            exact_duplicates.append((test_path.resolve(), duplicate))
    test_speakers = sorted(dataset_speakers(test_files, "test"))
    train_speakers = sorted(dataset_speakers(train_files, "train"))
    return {
        "test_files": len(test_files),
        "train_files": len(train_files),
        "stem_overlap_count": len(stem_overlap),
        "stem_overlap_examples": stem_overlap[:20],
        "exact_duplicate_count": len(exact_duplicates),
        "exact_duplicate_examples": [
            [str(test), str(train)] for test, train in exact_duplicates[:20]
        ],
        "test_speakers": test_speakers,
        "train_speakers": train_speakers,
        "speaker_overlap": sorted(set(test_speakers) & set(train_speakers)),
    }


def load_best_config(path):
    with Path(path).open("r", encoding="utf-8") as source:
        config = json.load(source)
    required = ("N_MFCC", "nStates", "nMixes", "accuracy_mean_percent", "folds")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(
            f"Best CV config is missing required fields: {', '.join(missing)}"
        )
    return config


def validate_model_selection(model_config, best_config):
    """Reject final models that do not match the currently selected CV model."""
    for key in ("N_MFCC", "nStates", "nMixes"):
        if model_config.get(key) != best_config[key]:
            raise ValueError(
                f"Final model {key}={model_config.get(key)!r} does not match "
                f"the selected CV config ({best_config[key]!r}); retrain final models"
            )
    model_cv = model_config.get("cross_validation_selection", {})
    if model_cv.get("accuracy_mean_percent") != best_config["accuracy_mean_percent"]:
        raise ValueError(
            "Final model metadata does not match the current best CV result; "
            "retrain final models"
        )


def evaluate_records(records, labels, output_dir):
    """Build per-file metrics from saved 52-model log-likelihood predictions."""
    label_ids = list(labels)
    label_index = {label_id: index for index, label_id in enumerate(label_ids)}
    if not records:
        raise ValueError("Cannot evaluate an empty test set")

    true_ids = []
    predicted_ids = []
    evaluation_rows = []
    for record in records:
        file_path = Path(record["file"])
        true_label_id = label_id_for_file(file_path, label_index)
        predicted_label_id = record["predicted_label_id"]
        if predicted_label_id not in label_index:
            raise ValueError(
                f"Unknown predicted label {predicted_label_id} for {file_path}"
            )
        scores = record.get("scores", {})
        if set(scores) != set(label_ids) or not np.all(
            np.isfinite(list(scores.values()))
        ):
            raise ValueError(
                f"Expected finite scores for all {len(label_ids)} models: {file_path}"
            )

        true_ids.append(true_label_id)
        predicted_ids.append(predicted_label_id)
        evaluation_rows.append(
            {
                "file": str(file_path.resolve()),
                "true_label_id": true_label_id,
                "true_label": labels[true_label_id],
                "predicted_label_id": predicted_label_id,
                "predicted_label": labels[predicted_label_id],
                "correct": true_label_id == predicted_label_id,
                "best_log_likelihood": record["best_log_likelihood"],
                "frames": record["frames"],
            }
        )

    matrix = confusion_matrix(
        true_ids,
        predicted_ids,
        labels=label_ids,
    )
    correct = int(np.trace(matrix))
    total = int(matrix.sum())
    report = classification_report(
        true_ids,
        predicted_ids,
        labels=label_ids,
        target_names=[f"{label_id} {labels[label_id]}" for label_id in label_ids],
        output_dict=True,
        zero_division=0,
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "evaluation_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(evaluation_rows[0]))
        writer.writeheader()
        writer.writerows(evaluation_rows)

    names = [f"{label_id} {labels[label_id]}" for label_id in label_ids]
    with (destination / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(("true/predicted", *names))
        for name, row in zip(names, matrix):
            writer.writerow((name, *row.tolist()))

    with (destination / "classification_report.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        columns = ("label_id", "label", "precision", "recall", "f1_score", "support")
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for label_id in label_ids:
            values = report[f"{label_id} {labels[label_id]}"]
            writer.writerow(
                {
                    "label_id": label_id,
                    "label": labels[label_id],
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1_score": values["f1-score"],
                    "support": int(values["support"]),
                }
            )
        for average in ("macro avg", "weighted avg"):
            values = report[average]
            writer.writerow(
                {
                    "label_id": "",
                    "label": average,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1_score": values["f1-score"],
                    "support": int(values["support"]),
                }
            )

    report_lines = _classification_report_text(report, labels)
    with (destination / "classification_report.txt").open(
        "w", encoding="utf-8"
    ) as output:
        output.write(report_lines + "\n")

    confusion_pairs = [
        {
            "true_label_id": label_ids[row],
            "true_label": labels[label_ids[row]],
            "predicted_label_id": label_ids[column],
            "predicted_label": labels[label_ids[column]],
            "count": int(matrix[row, column]),
        }
        for row in range(len(label_ids))
        for column in range(len(label_ids))
        if row != column and matrix[row, column] > 0
    ]
    confusion_pairs.sort(key=lambda item: (-item["count"], item["true_label_id"], item["predicted_label_id"]))
    with (destination / "frequent_confusions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        columns = (
            "true_label_id",
            "true_label",
            "predicted_label_id",
            "predicted_label",
            "count",
        )
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(confusion_pairs)

    return {
        "utterances": total,
        "correct": correct,
        "accuracy_percent": 100.0 * correct / total,
        "confusion_matrix": matrix,
        "classification_report": report,
        "classification_report_text": report_lines,
        "confusion_pairs": confusion_pairs,
        "evaluation_csv": str(destination / "evaluation_predictions.csv"),
        "confusion_matrix_csv": str(destination / "confusion_matrix.csv"),
        "classification_report_csv": str(destination / "classification_report.csv"),
        "classification_report_txt": str(destination / "classification_report.txt"),
        "frequent_confusions_csv": str(destination / "frequent_confusions.csv"),
    }


def plot_confusion_matrix(matrix, labels, output_path):
    label_ids = list(labels)
    names = [f"{label_id} {labels[label_id]}" for label_id in label_ids]
    figure, axis = plt.subplots(figsize=(17, 15))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Số mẫu")
    axis.set(
        title="Confusion Matrix — tập Test",
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thật",
    )
    axis.set_xticks(np.arange(len(names)))
    axis.set_yticks(np.arange(len(names)))
    axis.set_xticklabels(names, rotation=90, fontsize=6)
    axis.set_yticklabels(names, fontsize=6)
    axis.set_xticks(np.arange(-0.5, len(names), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.25)
    axis.tick_params(which="minor", bottom=False, left=False)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _classification_report_text(report, labels):
    header = f"{'label':<22} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}"
    lines = [header, "-" * len(header)]
    for label_id, label in labels.items():
        values = report[f"{label_id} {label}"]
        lines.append(
            f"{label_id + ' ' + label:<22} "
            f"{values['precision']:>10.3f} {values['recall']:>10.3f} "
            f"{values['f1-score']:>10.3f} {int(values['support']):>10}"
        )
    for average in ("macro avg", "weighted avg"):
        values = report[average]
        lines.append(
            f"{average:<22} {values['precision']:>10.3f} "
            f"{values['recall']:>10.3f} {values['f1-score']:>10.3f} "
            f"{int(values['support']):>10}"
        )
    return "\n".join(lines)


def write_report(
    output_dir,
    test_dir,
    summary,
    overlap,
    best_config_path="outputs/reports/cross_validation/best_config.json",
):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    speakers = overlap["speaker_overlap"]
    is_independent = (
        overlap["exact_duplicate_count"] == 0
        and overlap["stem_overlap_count"] == 0
        and not speakers
    )
    best_config = load_best_config(best_config_path)
    oof_accuracy = float(best_config["accuracy_mean_percent"])
    oof_total = 20 * 52
    oof_correct = round(oof_accuracy * oof_total / 100)
    status = (
        "Tập test độc lập — không phát hiện trùng file, tên WAV hoặc speaker với tập train."
        if is_independent
        else "Chưa chứng minh độc lập — phát hiện trùng file/tên WAV/speaker với tập train. Không dùng kết quả làm đánh giá độc lập."
    )
    viterbi_samples = summary.get("viterbi_samples", [])
    output_paths = {
        key: str(value)
        for key, value in summary.items()
        if key.endswith("_csv") or key.endswith("_png")
    }
    report = {
        "test_directory": str(Path(test_dir).resolve()),
        "utterances": summary["utterances"],
        "correct": summary["correct"],
        "accuracy_percent": summary["accuracy_percent"],
        "independence_status": status,
        "overlap": overlap,
        "oof_accuracy_percent": oof_accuracy,
        "oof_correct": oof_correct,
        "oof_total": oof_total,
        "classification_report": summary.get("classification_report", {}),
        "most_confused_pairs": summary.get("confusion_pairs", [])[:10],
        "viterbi_samples": viterbi_samples,
        "outputs": output_paths,
    }
    with (destination / "test_report.json").open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)

    lines = [
        "BÁO CÁO ĐÁNH GIÁ TẬP TEST",
        "=" * 32,
        "",
        f"Tập test: {Path(test_dir).resolve()}",
        f"Số phát ngôn: {summary['utterances']}",
        f"Số dự đoán đúng: {summary['correct']}",
        f"Accuracy tập test: {summary['accuracy_percent']:.2f}%",
        "",
        "ĐÁNH GIÁ TÍNH ĐỘC LẬP",
        "-" * 24,
        status,
        f"- Trùng file theo SHA-256: {overlap['exact_duplicate_count']}",
        f"- Trùng tên stem WAV: {overlap['stem_overlap_count']}",
        f"- Speaker trùng train/test: {', '.join(speakers) if speakers else 'Không có'}",
        "",
        "CLASSIFICATION REPORT",
        "-" * 22,
        summary.get("classification_report_text", "Chưa có classification report."),
        "",
        "CÁC NHẦM LẪN THƯỜNG GẶP",
        "-" * 26,
    ]
    if summary.get("confusion_pairs"):
        lines.extend(
            f"- {item['true_label_id']} {item['true_label']} → "
            f"{item['predicted_label_id']} {item['predicted_label']}: {item['count']}"
            for item in summary["confusion_pairs"][:10]
        )
    else:
        lines.append("- Không có mẫu bị nhầm.")
    lines.extend(
        [
            "",
            "SO VỚI CROSS-VALIDATION",
            "-" * 24,
            (
                f"Accuracy speaker-grouped {best_config['folds']}-fold OOF: "
                f"{oof_correct}/{oof_total} = {oof_accuracy:.2f}%"
            ),
            "Kết quả test chỉ khách quan khi tập test không chứa WAV hoặc speaker đã dùng để huấn luyện.",
            "",
            "VITERBI",
            "-" * 10,
        ]
    )
    if viterbi_samples:
        lines.extend(
            f"- {item['file']}: dự đoán {item['predicted_label_id']} "
            f"{item['predicted_label']}; hình {item['png_path']}"
            for item in viterbi_samples
        )
    else:
        lines.append("- Chưa tạo hình Viterbi.")
    lines.extend(["", "ĐẦU RA", "-" * 10])
    lines.extend(f"- {key}: {value}" for key, value in output_paths.items())
    with (destination / "test_report.txt").open("w", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")

    markdown = [
        "# Báo cáo đánh giá tập test",
        "",
        f"- **Số mẫu:** {summary['utterances']}",
        f"- **Đúng:** {summary['correct']}",
        f"- **Accuracy:** **{summary['accuracy_percent']:.2f}%**",
        f"- **Tính độc lập:** {status}",
        "",
        "## Classification report",
        "",
        "```text",
        summary.get("classification_report_text", ""),
        "```",
        "",
        "## Các nhầm lẫn thường gặp",
        "",
    ]
    if summary.get("confusion_pairs"):
        markdown.extend(
            f"- {item['true_label']} → {item['predicted_label']}: {item['count']}"
            for item in summary["confusion_pairs"][:10]
        )
    else:
        markdown.append("- Không có mẫu bị nhầm.")
    markdown.extend(
        [
            "",
            "## Confusion matrix",
            "",
            f"![Confusion matrix]({Path(summary['confusion_matrix_png']).name})",
            "",
            "## Viterbi examples",
            "",
        ]
    )
    markdown.extend(
        f"- `{item['file']}` → `{item['predicted_label_id']} "
        f"{item['predicted_label']}`: [{Path(item['png_path']).name}]"
        f"({(Path('viterbi') / Path(item['png_path']).name).as_posix()})"
        for item in viterbi_samples
    )
    markdown.extend(
        [
            "",
            "## OOF validation reference",
            "",
            f"Speaker-grouped {best_config['folds']}-fold OOF: "
            f"**{oof_correct}/{oof_total} = {oof_accuracy:.2f}%**.",
            "Đây là validation trên Dataset_Train, không phải kết quả test.",
        ]
    )
    with (destination / "test_report.md").open("w", encoding="utf-8") as output:
        output.write("\n".join(markdown) + "\n")
    return report


def run_test_workflow(
    test_dir,
    train_dir,
    labels_path,
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/test",
    best_config_path="outputs/reports/cross_validation/best_config.json",
    sample_count=5,
    seed=42,
):
    """Execute test loading, scoring, evaluation, Viterbi, then report export."""
    print("1/7 Reading test WAVs, TextLabels, and filename labels...", flush=True)
    test_files = collect_wavs(test_dir)
    labels = load_labels(labels_path)
    with (Path(model_dir) / "model_config.json").open(
        "r", encoding="utf-8"
    ) as source:
        model_config = json.load(source)
    if model_config.get("labels") != labels:
        raise ValueError("TextLabels do not match labels in the final model bundle")
    best_config = load_best_config(best_config_path)
    validate_model_selection(model_config, best_config)
    for path in test_files:
        label_id_for_file(path, labels)
    overlap = assess_overlap(test_dir, train_dir)

    print("2-3/7 Extracting MFCC and scoring all 52 word models...", flush=True)
    destination = Path(output_dir)
    records, prediction_path = recognize_wav_files(
        test_dir,
        model_dir=model_dir,
        output_csv=destination / "final_predictions.csv",
        expected_model_count=len(labels),
    )
    if len(records) != len(test_files):
        raise RuntimeError(
            f"Recognized {len(records)} files, but discovered {len(test_files)}"
        )

    print("4-5/7 Comparing labels and writing evaluation outputs...", flush=True)
    summary = evaluate_records(records, labels, destination)
    summary["prediction_csv"] = str(prediction_path)
    summary["confusion_matrix_png"] = str(
        plot_confusion_matrix(
            summary["confusion_matrix"],
            labels,
            destination / "confusion_matrix.png",
        )
    )
    summary["accuracy_json"] = str(destination / "accuracy.json")
    summary["accuracy_txt"] = str(destination / "accuracy.txt")
    with Path(summary["accuracy_json"]).open("w", encoding="utf-8") as output:
        json.dump(
            {
                key: value
                for key, value in summary.items()
                if key not in ("confusion_matrix", "classification_report_text")
            },
            output,
            ensure_ascii=False,
            indent=2,
        )
    with Path(summary["accuracy_txt"]).open("w", encoding="utf-8") as output:
        output.write(
            f"Test utterances: {summary['utterances']}\n"
            f"Correct: {summary['correct']}\n"
            f"Accuracy: {summary['accuracy_percent']:.2f}%\n"
            "Ground truth: word number in WAV filename, checked against TextLabels\n"
        )

    print(f"6/7 Creating Viterbi plots for up to {sample_count} random WAVs...", flush=True)
    viterbi_dir = destination / "viterbi"
    viterbi_results = visualize_test_samples(
        test_dir,
        model_dir=model_dir,
        output_dir=viterbi_dir,
        sample_count=sample_count,
        seed=seed,
    )
    file_to_true_id = {
        str(Path(record["file"]).resolve()): label_id_for_file(record["file"], labels)
        for record in records
    }
    summary["viterbi_samples"] = [
        {
            "file": item["file"],
            "true_label_id": file_to_true_id[str(Path(item["file"]).resolve())],
            "true_label": labels[
                file_to_true_id[str(Path(item["file"]).resolve())]
            ],
            "predicted_label_id": item["predicted_label_id"],
            "predicted_label": item["predicted_label"],
            "path_log_probability": item["path_log_probability"],
            "png_path": str(item["png_path"]),
            "csv_path": str(item["csv_path"]),
        }
        for item in viterbi_results
    ]

    print("7/7 Writing CSV, PNG, TXT, and JSON reports...", flush=True)
    report = write_report(
        destination,
        test_dir,
        summary,
        overlap,
        best_config_path=best_config_path,
    )
    return summary, report


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete test workflow: MFCC, GMM-HMM, metrics, and Viterbi."
    )
    parser.add_argument("--test-dir", required=True, help="Test WAV file or directory")
    parser.add_argument(
        "--train-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    )
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument("--output-dir", default="outputs/reports/test")
    parser.add_argument(
        "--best-config",
        default="outputs/reports/cross_validation/best_config.json",
    )
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    summary, report = run_test_workflow(
        args.test_dir,
        train_dir=args.train_dir,
        labels_path=args.labels,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        best_config_path=args.best_config,
        sample_count=args.samples,
        seed=args.seed,
    )
    print(
        f"Accuracy: {summary['correct']}/{summary['utterances']} "
        f"= {summary['accuracy_percent']:.2f}%"
    )
    print(report["independence_status"])
    print(f"Report: {Path(args.output_dir) / 'test_report.md'}")


if __name__ == "__main__":
    main()
