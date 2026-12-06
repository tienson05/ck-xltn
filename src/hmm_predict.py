import argparse
import csv
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import preprocessing
from src.model_training import load_word_models
from src.speech_hmm import find_audio_files, label_id_for_file, predict_features


def main():
    parser = argparse.ArgumentParser(
        description="Recognize isolated words in a test directory using saved word HMMs."
    )
    parser.add_argument("--test-dir", required=True, help="Test WAV directory")
    parser.add_argument("--model", default="outputs/models/word_models")
    parser.add_argument("--output-dir", default="outputs/reports/test")
    parser.add_argument("--viterbi-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.viterbi_samples < 0:
        parser.error("--viterbi-samples cannot be negative")

    model_path = Path(args.model)
    if model_path.is_dir():
        models, labels, config = load_word_models(model_path)
        label_ids = list(labels)
        feature_count = config["n_features"]
    else:
        with model_path.open("rb") as source:
            saved = pickle.load(source)
        models = saved["models"]
        label_ids = saved["label_ids"]
        labels = saved["labels"]
        feature_count = saved["config"]["N_MFCC"]
    if feature_count != preprocessing.N_MFCC:
        parser.error("The saved model and current MFCC feature dimensions do not match")

    files = find_audio_files(args.test_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    feature_cache = {}
    for path in files:
        features = preprocessing.get_mfcc(str(path))
        true_label = label_id_for_file(path, label_ids)
        predicted_label, scores = predict_features(models, label_ids, features)
        feature_cache[path] = features
        predictions.append(
            (path, true_label, predicted_label, float(max(scores)), len(features))
        )

    prediction_path = output_dir / "predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(
            ("file", "true_label_id", "true_label", "predicted_label_id",
             "predicted_label", "correct", "best_log_likelihood", "frames")
        )
        for path, true_label, predicted_label, score, frames in predictions:
            writer.writerow(
                (
                    str(path),
                    true_label,
                    labels[true_label],
                    predicted_label,
                    labels[predicted_label],
                    true_label == predicted_label,
                    score,
                    frames,
                )
            )

    label_index = {label_id: index for index, label_id in enumerate(label_ids)}
    matrix = np.zeros((len(label_ids), len(label_ids)), dtype=np.int64)
    for _, true_label, predicted_label, _, _ in predictions:
        matrix[label_index[true_label], label_index[predicted_label]] += 1
    with (output_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        names = [f"{label_id} {labels[label_id]}" for label_id in label_ids]
        writer.writerow(("true/predicted", *names))
        for name, row in zip(names, matrix):
            writer.writerow((name, *row.tolist()))

    accuracy = sum(
        true_label == predicted_label
        for _, true_label, predicted_label, _, _ in predictions
    ) / len(predictions)
    with (output_dir / "accuracy.txt").open("w", encoding="utf-8") as output:
        output.write(f"Test utterances: {len(predictions)}\n")
        output.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    print(f"Test accuracy: {accuracy * 100:.2f}% ({len(predictions)} files)")
    print(f"Predictions: {prediction_path}")
    print(f"Confusion matrix: {output_dir / 'confusion_matrix.csv'}")

    sample_count = min(args.viterbi_samples, len(predictions))
    if sample_count:
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(len(predictions), size=sample_count, replace=False)
        viterbi_dir = output_dir / "viterbi"
        viterbi_dir.mkdir(parents=True, exist_ok=True)
        for sample_index in selected:
            path, true_label, predicted_label, _, _ = predictions[int(sample_index)]
            states = models[predicted_label].predict(feature_cache[path])
            figure, axis = plt.subplots(figsize=(11, 2.8))
            axis.step(np.arange(len(states)), states, where="post")
            axis.set(
                xlabel="MFCC frame (10 ms hop)",
                ylabel="HMM state",
                title=(
                    f"{path.name}: true={labels[true_label]}, "
                    f"predicted={labels[predicted_label]}"
                ),
            )
            axis.set_yticks(range(models[predicted_label].n_components))
            axis.grid(axis="x", alpha=0.25)
            figure.tight_layout()
            figure.savefig(viterbi_dir / f"{path.parent.name}_{path.stem}.png", dpi=150)
            plt.close(figure)
        print(f"Viterbi plots: {viterbi_dir}")


if __name__ == "__main__":
    main()
