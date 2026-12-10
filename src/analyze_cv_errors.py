"""Summarize speaker and word errors from saved cross-validation predictions."""

import argparse
import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path


def summarize_predictions(predictions, labels):
    """Aggregate saved CV predictions without retraining or using test data."""
    speaker_counts = defaultdict(lambda: [0, 0])
    word_counts = defaultdict(lambda: [0, 0])
    confusions = Counter()
    seen = set()
    for prediction in predictions:
        speaker = prediction["speaker"]
        true_label = prediction["true_label_id"]
        predicted_label = prediction["predicted_label_id"]
        if true_label not in labels or predicted_label not in labels:
            raise ValueError(f"Unknown label in cross-validation prediction: {prediction}")
        key = (speaker, true_label)
        if key in seen:
            raise ValueError(f"Duplicate validation prediction: {key}")
        seen.add(key)
        is_correct = bool(prediction["correct"])
        speaker_counts[speaker][1] += 1
        speaker_counts[speaker][0] += int(is_correct)
        word_counts[true_label][1] += 1
        word_counts[true_label][0] += int(is_correct)
        if not is_correct:
            confusions[(true_label, predicted_label)] += 1

    speaker_rows = [
        {
            "speaker": speaker,
            "correct": correct,
            "total": total,
            "accuracy_percent": 100.0 * correct / total,
        }
        for speaker, (correct, total) in sorted(speaker_counts.items())
    ]
    word_rows = [
        {
            "label_id": label_id,
            "label": labels[label_id],
            "correct": correct,
            "total": total,
            "accuracy_percent": 100.0 * correct / total,
        }
        for label_id, (correct, total) in sorted(word_counts.items())
    ]
    confusion_rows = [
        {
            "true_label_id": true_label,
            "true_label": labels[true_label],
            "predicted_label_id": predicted_label,
            "predicted_label": labels[predicted_label],
            "count": count,
        }
        for (true_label, predicted_label), count in confusions.most_common()
    ]
    return speaker_rows, word_rows, confusion_rows


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis report: {path}")
    with Path(path).open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_checkpoint(
    checkpoint_path="outputs/reports/cross_validation/cv_checkpoint.pkl",
    best_config_path="outputs/reports/cross_validation/best_config.json",
    output_dir="outputs/reports/model_improvement/baseline_diagnostics",
    feature_cache_path="outputs/reports/cross_validation/mfcc_features.pkl",
):
    """Write detailed validation error reports for the selected CV configuration."""
    with Path(checkpoint_path).open("rb") as source:
        checkpoint = pickle.load(source)
    with Path(best_config_path).open("r", encoding="utf-8") as source:
        best = json.load(source)
    config_key = f"states_{best['nStates']}_mixes_{best['nMixes']}"
    config = checkpoint.get("configurations", {}).get(config_key)
    if config is None:
        raise ValueError(f"Missing CV predictions for {config_key}")
    folds = config.get("folds", {})
    if len(folds) != best["folds"]:
        raise ValueError(
            f"Expected predictions for {best['folds']} folds, found {len(folds)}"
        )
    predictions = [
        prediction
        for fold in folds.values()
        for prediction in fold["predictions"]
    ]
    labels = checkpoint["signature"]["labels"]
    if len(predictions) != len(labels) * 20:
        raise ValueError(
            f"Expected {len(labels) * 20} unique validation predictions, "
            f"found {len(predictions)}"
        )
    speaker_rows, word_rows, confusion_rows = summarize_predictions(
        predictions, labels
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_csv(destination / "speaker_accuracy.csv", speaker_rows)
    _write_csv(destination / "word_accuracy.csv", word_rows)
    _write_csv(destination / "confusion_pairs.csv", confusion_rows)
    with Path(feature_cache_path).open("rb") as source:
        feature_cache = pickle.load(source)
    sequences = feature_cache.get("sequences")
    if not sequences or len(sequences) != len(predictions):
        raise ValueError(
            "MFCC cache and CV prediction counts do not match; cannot attach "
            "utterance lengths to error examples"
        )
    sequence_lengths = {
        (speaker, label_id): len(features)
        for speaker, label_id, features in sequences
    }
    incorrect_rows = []
    for prediction in predictions:
        if prediction["correct"]:
            continue
        speaker = prediction["speaker"]
        true_label_id = prediction["true_label_id"]
        incorrect_rows.append(
            {
                "speaker": speaker,
                "file": f"{speaker}{int(true_label_id[-3:]):02d}.wav",
                "true_label_id": true_label_id,
                "true_label": labels[true_label_id],
                "predicted_label_id": prediction["predicted_label_id"],
                "predicted_label": labels[prediction["predicted_label_id"]],
                "mfcc_frames": sequence_lengths[(speaker, true_label_id)],
            }
        )
    incorrect_rows.sort(
        key=lambda row: (
            row["speaker"],
            row["true_label_id"],
        )
    )
    _write_csv(destination / "incorrect_examples.csv", incorrect_rows)
    with (destination / "fold_accuracy.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "fold",
                "validation_speakers",
                "correct",
                "total",
                "accuracy_percent",
            ),
        )
        writer.writeheader()
        for fold_number, fold in sorted(folds.items(), key=lambda item: int(item[0])):
            writer.writerow(
                {
                    "fold": fold_number,
                    "validation_speakers": ",".join(fold["validation_speakers"]),
                    "correct": fold["correct"],
                    "total": fold["total"],
                    "accuracy_percent": fold["accuracy"] * 100.0,
                }
            )
    return speaker_rows, word_rows, confusion_rows, destination


def main():
    parser = argparse.ArgumentParser(
        description="Analyze per-speaker and per-word CV errors for the best model."
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/reports/cross_validation/cv_checkpoint.pkl",
    )
    parser.add_argument(
        "--best-config",
        default="outputs/reports/cross_validation/best_config.json",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/reports/model_improvement/baseline_diagnostics",
    )
    parser.add_argument(
        "--feature-cache",
        default="outputs/reports/cross_validation/mfcc_features.pkl",
    )
    args = parser.parse_args()
    speakers, words, confusions, output_dir = analyze_checkpoint(
        args.checkpoint,
        args.best_config,
        args.output_dir,
        args.feature_cache,
    )
    print(f"Analyzed {len(speakers)} speakers and {len(words)} words.")
    print("Lowest speaker accuracies:")
    for row in sorted(speakers, key=lambda item: item["accuracy_percent"])[:5]:
        print(
            f"  {row['speaker']}: {row['accuracy_percent']:.2f}% "
            f"({row['correct']}/{row['total']})"
        )
    print("Lowest word accuracies:")
    for row in sorted(words, key=lambda item: item["accuracy_percent"])[:5]:
        print(
            f"  {row['label_id']} {row['label']}: "
            f"{row['accuracy_percent']:.2f}% ({row['correct']}/{row['total']})"
        )
    print("Most frequent confusions:")
    for row in confusions[:5]:
        print(
            f"  {row['true_label_id']} {row['true_label']} -> "
            f"{row['predicted_label_id']} {row['predicted_label']}: {row['count']}"
        )
    print(f"Reports: {output_dir}")


if __name__ == "__main__":
    main()
