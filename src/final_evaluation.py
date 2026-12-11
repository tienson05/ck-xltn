"""Evaluate final GMM-HMM models when WAV filenames provide reference labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.final_recognition import recognize_wav_files
from src.final_training import DEFAULT_FINAL_MODEL_DIR
from src.speech_hmm import label_id_for_file


def evaluate_wav_files(
    input_path,
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/test",
    expected_model_count=52,
):
    """Write predictions, confusion matrix, and accuracy using filename labels."""

    with (Path(model_dir) / "model_config.json").open(
        "r", encoding="utf-8"
    ) as source:
        config = json.load(source)
    labels = config.get("labels")
    if not labels or len(labels) != config.get("word_count"):
        raise ValueError(f"Invalid labels in {Path(model_dir) / 'model_config.json'}")
    label_ids = list(labels)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    records, prediction_path = recognize_wav_files(
        input_path,
        model_dir=model_dir,
        output_csv=destination / "final_predictions.csv",
        expected_model_count=expected_model_count,
    )
    label_index = {label_id: index for index, label_id in enumerate(label_ids)}
    matrix = np.zeros((len(label_ids), len(label_ids)), dtype=np.int64)
    correct = 0
    evaluation_rows = []
    for record in records:
        true_label_id = label_id_for_file(record["file"], label_index)
        predicted_label_id = record["predicted_label_id"]
        is_correct = true_label_id == predicted_label_id
        correct += int(is_correct)
        matrix[label_index[true_label_id], label_index[predicted_label_id]] += 1
        evaluation_rows.append(
            {
                "file": record["file"],
                "true_label_id": true_label_id,
                "true_label": labels[true_label_id],
                "predicted_label_id": predicted_label_id,
                "predicted_label": labels[predicted_label_id],
                "correct": is_correct,
                "best_log_likelihood": record["best_log_likelihood"],
                "frames": record["frames"],
            }
        )

    accuracy_percent = 100.0 * correct / len(evaluation_rows)
    with (destination / "evaluation_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        columns = list(evaluation_rows[0])
        writer = csv.DictWriter(output, fieldnames=columns)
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

    summary = {
        "model_dir": str(Path(model_dir)),
        "input_path": str(Path(input_path)),
        "utterances": len(evaluation_rows),
        "correct": correct,
        "accuracy_percent": accuracy_percent,
        "label_source": "word number in WAV filename",
        "prediction_csv": str(prediction_path),
        "evaluation_csv": str(destination / "evaluation_predictions.csv"),
        "confusion_matrix_csv": str(destination / "confusion_matrix.csv"),
    }
    with (destination / "accuracy.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
    with (destination / "accuracy.txt").open("w", encoding="utf-8") as output:
        output.write(f"Test utterances: {summary['utterances']}\n")
        output.write(f"Correct: {correct}\n")
        output.write(f"Accuracy: {accuracy_percent:.2f}%\n")
        output.write("Ground truth: word number in WAV filename\n")

    return summary, matrix


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the final 52 GMM-HMMs using reference labels encoded "
            "in test WAV filenames."
        )
    )
    parser.add_argument("--test-dir", required=True, help="Test WAV file or directory")
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument("--output-dir", default="outputs/reports/test")
    args = parser.parse_args()

    summary, _ = evaluate_wav_files(
        args.test_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
    )
    print(
        f"Final-model test accuracy: {summary['accuracy_percent']:.2f}% "
        f"({summary['correct']}/{summary['utterances']})"
    )
    print(f"Predictions: {summary['prediction_csv']}")
    print(f"Evaluation details: {summary['evaluation_csv']}")
    print(f"Confusion matrix: {summary['confusion_matrix_csv']}")


if __name__ == "__main__":
    main()
