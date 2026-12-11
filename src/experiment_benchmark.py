"""Benchmark feature transforms against the currently selected OOF result."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from src.cross_validation import build_speaker_folds
from src.speech_hmm import load_labels
from src.hmm import HiddenMarkovModel


def transform_features(features, method):
    features = np.asarray(features, dtype=np.float64)
    if method == "none":
        return features
    if method == "cmn":
        return features - features.mean(axis=0, keepdims=True)
    if method == "cmvn":
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        return (features - mean) / np.maximum(std, 1e-8)
    if method == "cmn_static":
        result = features.copy()
        result[:, :13] -= result[:, :13].mean(axis=0, keepdims=True)
        return result
    if method == "l2_global":
        mean = features.mean(axis=0, keepdims=True)
        result = features - mean
        norm = np.sqrt(np.mean(np.square(result)))
        return result / max(float(norm), 1e-8)
    raise ValueError(f"Unknown transform: {method}")


def evaluate(sequences, labels, folds, n_states, n_mixes, method, seed=42):
    label_ids = list(labels)
    total_correct = 0
    total = 0
    fold_accuracies = []

    transformed = [
        (speaker, label_id, transform_features(features, method))
        for speaker, label_id, features in sequences
    ]

    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        train_sequences = [transformed[index] for index in train_indices]
        validation_sequences = [transformed[index] for index in validation_indices]
        models = {}

        for label_id in label_ids:
            observations = [
                features
                for _, current_label, features in train_sequences
                if current_label == label_id
            ]
            model = HiddenMarkovModel(
                n_states=n_states,
                n_mixes=n_mixes,
                n_features=39,
                max_iter=30,
                tol=1e-3,
                var_floor=1e-3,
                random_state=seed + fold_number,
            )
            model.fit(observations)
            models[label_id] = model

        correct = 0
        for _, true_label, features in validation_sequences:
            predicted_label = label_ids[int(np.argmax([
                models[label_id].score(features) for label_id in label_ids
            ]))]
            correct += int(predicted_label == true_label)
        accuracy = 100.0 * correct / len(validation_sequences)
        fold_accuracies.append(accuracy)
        total_correct += correct
        total += len(validation_sequences)
        print(f"  fold {fold_number}: {accuracy:.2f}% ({correct}/{len(validation_sequences)})")

    mean = float(np.mean(fold_accuracies))
    std = float(np.std(fold_accuracies, ddof=1))
    pooled = 100.0 * total_correct / total
    print(f"  transform={method}: mean={mean:.2f}% std={std:.2f}% pooled={pooled:.2f}% ({total_correct}/{total})")
    return {
        "method": method,
        "nStates": n_states,
        "nMixes": n_mixes,
        "mean_accuracy_percent": mean,
        "std_accuracy_percent": std,
        "pooled_accuracy_percent": pooled,
        "correct": total_correct,
        "total": total,
        "fold_accuracy_percent": fold_accuracies,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="outputs/reports/cross_validation/mfcc_features.pkl")
    parser.add_argument(
        "--best-config",
        default="outputs/reports/cross_validation/best_config.json",
    )
    parser.add_argument("--labels", default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx")
    parser.add_argument("--methods", nargs="+", default=["none", "cmn", "cmvn", "cmn_static", "l2_global"])
    parser.add_argument("--states", type=int)
    parser.add_argument("--mixes", type=int)
    parser.add_argument("--output", default="outputs/reports/model_improvement/feature_benchmark.json")
    args = parser.parse_args()

    with Path(args.best_config).open("r", encoding="utf-8") as source:
        best_config = json.load(source)
    states = int(best_config["nStates"]) if args.states is None else args.states
    mixes = int(best_config["nMixes"]) if args.mixes is None else args.mixes
    baseline = float(best_config["accuracy_mean_percent"])
    labels = load_labels(args.labels)
    with Path(args.cache).open("rb") as source:
        cache = pickle.load(source)
    sequences = cache["sequences"]
    folds = build_speaker_folds(sequences, n_splits=5)

    results = []
    for method in args.methods:
        print(f"Benchmarking {method}")
        result = evaluate(sequences, labels, folds, states, mixes, method)
        result["accepted"] = result["mean_accuracy_percent"] > baseline
        result["baseline_accuracy_percent"] = baseline
        result["baseline_config_path"] = str(Path(args.best_config))
        results.append(result)

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        json.dump(results, output, ensure_ascii=False, indent=2)
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
