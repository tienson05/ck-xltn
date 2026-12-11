"""Build a clearly labeled validation report from saved speaker-CV predictions."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _write_fold_accuracy_chart(fold_summaries, accuracy_percent, destination):
    """Create a slide-ready chart for the selected configuration's CV folds."""
    fold_summaries = sorted(fold_summaries, key=lambda fold: fold["fold"])
    labels = [
        f"Fold {fold['fold']} — {', '.join(fold['validation_speakers'])}"
        for fold in fold_summaries
    ]
    values = [fold["accuracy_percent"] for fold in fold_summaries]
    colors = ["#075985", "#0878B9", "#138BD0", "#2D9FE0", "#55B4E9"]

    figure, axis = plt.subplots(figsize=(10.5, 5.2))
    positions = np.arange(len(fold_summaries))
    bars = axis.barh(positions, values, color=colors, height=0.66)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xlabel("Accuracy (%)")
    axis.set_title(
        "Speaker-grouped 5-fold OOF accuracy",
        loc="left",
        fontsize=17,
        fontweight="bold",
        pad=22,
    )
    axis.text(
        0,
        1.015,
        (
            f"Overall OOF: {accuracy_percent:.2f}%  |  "
            "N_MFCC=39, nStates=11, nMixes=1"
        ),
        transform=axis.transAxes,
        fontsize=11,
        color="#475569",
    )
    axis.set_axisbelow(True)
    axis.xaxis.grid(True, color="#DCE4EA", linewidth=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#CBD5E1")
    axis.tick_params(axis="y", length=0, labelsize=10)
    axis.tick_params(axis="x", colors="#475569")
    for bar, value in zip(bars, values):
        axis.text(
            min(value + 1.2, 95),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )
    figure.text(
        0.01,
        0.015,
        "Validation on Dataset_Train; not an independent test result.",
        fontsize=9,
        color="#64748B",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.92))
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def build_validation_report(
    checkpoint_path="outputs/reports/cross_validation/cv_checkpoint.pkl",
    results_path="outputs/reports/cross_validation/cv_results.csv",
    best_config_path="outputs/reports/cross_validation/best_config.json",
    output_dir="outputs/reports/submission",
):
    """Export OOF validation predictions and a 52-class confusion matrix."""
    with Path(checkpoint_path).open("rb") as source:
        checkpoint = pickle.load(source)
    with Path(best_config_path).open("r", encoding="utf-8") as source:
        best = json.load(source)
    with Path(results_path).open(
        "r", newline="", encoding="utf-8-sig"
    ) as source:
        result_rows = list(csv.DictReader(source))

    labels = checkpoint["signature"]["labels"]
    label_ids = list(labels)
    configuration_key = f"states_{best['nStates']}_mixes_{best['nMixes']}"
    if len(label_ids) != 52 or best["N_MFCC"] != 39:
        raise ValueError("Submission report expects 52 labels and N_MFCC=39")
    if not result_rows:
        raise ValueError("Cross-validation results table is empty")
    selected_row = next(
        (
            row
            for row in result_rows
            if int(row["nStates"]) == int(best["nStates"])
            and int(row["nMixes"]) == int(best["nMixes"])
        ),
        None,
    )
    if selected_row is None:
        raise ValueError("Best configuration is not present in the CV results table")
    if not np.isclose(
        float(selected_row["accuracy_mean_percent"]),
        float(best["accuracy_mean_percent"]),
        rtol=0.0,
        atol=1e-8,
    ):
        raise ValueError("Best-config accuracy does not match the CV results table")

    folds = checkpoint.get("configurations", {}).get(configuration_key, {}).get(
        "folds", {}
    )
    expected_fold_count = int(best.get("folds", 0))
    if len(folds) != expected_fold_count or expected_fold_count != 5:
        raise ValueError(
            f"Expected exactly 5 saved CV folds, found {len(folds)}"
        )

    matrix = np.zeros((len(label_ids), len(label_ids)), dtype=np.int64)
    label_index = {label_id: index for index, label_id in enumerate(label_ids)}
    seen_samples = set()
    prediction_rows = []
    fold_summaries = []
    for fold_number, fold in sorted(folds.items(), key=lambda item: int(item[0])):
        validation_speakers = set(fold["validation_speakers"])
        train_speakers = set(fold["train_speakers"])
        if len(validation_speakers) != 4 or len(train_speakers) != 16:
            raise ValueError(f"Invalid speaker split in fold {fold_number}")
        if validation_speakers & train_speakers:
            raise ValueError(f"Speaker leakage detected in fold {fold_number}")
        fold_predictions = fold["predictions"]
        if len(fold_predictions) != 4 * len(label_ids):
            raise ValueError(
                f"Fold {fold_number} should have {4 * len(label_ids)} predictions"
            )
        correct = 0
        for prediction in fold_predictions:
            speaker = prediction["speaker"]
            true_label_id = prediction["true_label_id"]
            predicted_label_id = prediction["predicted_label_id"]
            if (
                speaker not in validation_speakers
                or true_label_id not in label_index
                or predicted_label_id not in label_index
            ):
                raise ValueError(f"Invalid prediction in fold {fold_number}")
            sample_key = (speaker, true_label_id)
            if sample_key in seen_samples:
                raise ValueError(f"Duplicate validation sample: {sample_key}")
            seen_samples.add(sample_key)
            is_correct = true_label_id == predicted_label_id
            if is_correct != bool(prediction["correct"]):
                raise ValueError(
                    f"Stored correctness does not match labels in fold {fold_number}"
                )
            correct += int(is_correct)
            matrix[
                label_index[true_label_id], label_index[predicted_label_id]
            ] += 1
            word_number = int(true_label_id[-3:])
            prediction_rows.append(
                {
                    "fold": int(fold_number),
                    "speaker": speaker,
                    "file": f"{speaker}{word_number:02d}.wav",
                    "true_label_id": true_label_id,
                    "true_label": labels[true_label_id],
                    "predicted_label_id": predicted_label_id,
                    "predicted_label": labels[predicted_label_id],
                    "correct": is_correct,
                }
            )
        if correct != int(fold["correct"]) or len(fold_predictions) != int(
            fold["total"]
        ):
            raise ValueError(f"Stored summary does not match fold {fold_number} rows")
        fold_summaries.append(
            {
                "fold": int(fold_number),
                "validation_speakers": sorted(validation_speakers),
                "correct": correct,
                "total": len(fold_predictions),
                "accuracy_percent": 100.0 * correct / len(fold_predictions),
            }
        )

    expected_samples = 20 * len(label_ids)
    if len(seen_samples) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} unique validation samples, "
            f"found {len(seen_samples)}"
        )
    total_correct = int(np.trace(matrix))
    total = int(matrix.sum())
    accuracy_percent = 100.0 * total_correct / total
    if not np.isclose(
        accuracy_percent, float(best["accuracy_mean_percent"]), atol=1e-8
    ):
        raise ValueError("OOF confusion-matrix accuracy differs from best config")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    prediction_rows.sort(
        key=lambda row: (row["fold"], row["speaker"], row["true_label_id"])
    )
    with (destination / "validation_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    display_names = [f"{label_id} {labels[label_id]}" for label_id in label_ids]
    with (destination / "validation_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(("true/predicted", *display_names))
        for name, row in zip(display_names, matrix):
            writer.writerow((name, *row.tolist()))

    summary = {
        "evaluation_type": "speaker-grouped 5-fold cross-validation (out-of-fold)",
        "is_test_result": False,
        "validation_samples": total,
        "correct": total_correct,
        "incorrect": total - total_correct,
        "accuracy_mean_percent": accuracy_percent,
        "accuracy_std_percent": float(best["accuracy_std_percent"]),
        "N_MFCC": int(best["N_MFCC"]),
        "nStates": int(best["nStates"]),
        "nMixes": int(best["nMixes"]),
        "folds": fold_summaries,
        "confusion_matrix_csv": "validation_confusion_matrix.csv",
        "predictions_csv": "validation_predictions.csv",
        "fold_accuracy_chart": "validation_fold_accuracy.png",
        "test_dataset_available": any(
            path.is_dir()
            for path in (
                Path("Dataset_Test"),
                Path("Dataset_Train/Dataset_NhanDangTuRoiRac/test"),
            )
        ),
    }
    with (destination / "validation_summary.json").open(
        "w", encoding="utf-8"
    ) as output:
        json.dump(summary, output, ensure_ascii=False, indent=2)
    with (destination / "validation_summary.txt").open(
        "w", encoding="utf-8"
    ) as output:
        output.write("BT4 — VALIDATION RESULTS (NOT TEST RESULTS)\n")
        output.write("=" * 48 + "\n")
        output.write(
            f"Features: N_MFCC={summary['N_MFCC']} "
            "(13 static + 13 Delta + 13 Delta-Delta)\n"
        )
        output.write(
            f"Selected model: nStates={summary['nStates']}, "
            f"nMixes={summary['nMixes']}\n"
        )
        output.write(
            f"Speaker-grouped folds: {len(summary['folds'])}\n"
        )
        output.write(
            f"Out-of-fold accuracy: {total_correct}/{total} "
            f"= {accuracy_percent:.2f}% "
            f"(std {summary['accuracy_std_percent']:.2f} percentage points)\n"
        )
        output.write(f"Misclassified: {total - total_correct}\n\n")
        output.write("Fold results:\n")
        for fold in fold_summaries:
            output.write(
                f"  Fold {fold['fold']}: {fold['accuracy_percent']:.2f}% "
                f"({fold['correct']}/{fold['total']}), validation speakers "
                f"{', '.join(fold['validation_speakers'])}\n"
            )
        output.write("\nThese are validation results, not Dataset_Test results.\n")
        output.write(
            "No independent test result is certified by this report. Any local "
            "test directory must be checked for speaker and file overlap with "
            "training before interpreting its accuracy.\n"
        )
        output.write(
            "After the teacher provides test WAVs, run:\n"
            "  py -3.11 -m src.test_report --test-dir path/to/Dataset_Test\n"
        )
    _write_fold_accuracy_chart(
        fold_summaries,
        accuracy_percent,
        destination / summary["fold_accuracy_chart"],
    )
    return summary, matrix


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a submission-ready validation confusion matrix and "
            "out-of-fold prediction report."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/reports/cross_validation/cv_checkpoint.pkl",
    )
    parser.add_argument(
        "--results",
        default="outputs/reports/cross_validation/cv_results.csv",
    )
    parser.add_argument(
        "--best-config",
        default="outputs/reports/cross_validation/best_config.json",
    )
    parser.add_argument("--output-dir", default="outputs/reports/submission")
    args = parser.parse_args()
    summary, _ = build_validation_report(
        args.checkpoint,
        args.results,
        args.best_config,
        args.output_dir,
    )
    print(
        f"Validation report: {summary['correct']}/{summary['validation_samples']} "
        f"correct, {summary['accuracy_mean_percent']:.2f}% "
        f"(not test accuracy)"
    )
    print(f"Files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
