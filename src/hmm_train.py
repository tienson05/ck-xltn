import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold

from src import preprocessing
from src.speech_hmm import (
    find_audio_files,
    label_id_for_file,
    load_labels,
    predict_features,
    train_models,
)


def parse_ints(value):
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated integers") from error
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("Values must be positive integers")
    return values


def load_samples(audio_dir, labels):
    label_ids = list(labels)
    samples = []
    for path in find_audio_files(audio_dir):
        label_id = label_id_for_file(path, label_ids)
        speaker = path.stem[0].upper()
        samples.append((speaker, label_id, preprocessing.get_mfcc(str(path))))
    if len({speaker for speaker, _, _ in samples}) < 2:
        raise ValueError("Speaker-independent validation requires at least two speakers")
    return samples


def evaluate_configuration(samples, label_ids, n_states, n_mixes, folds, max_iter, seed):
    groups = np.array([speaker for speaker, _, _ in samples])
    splitter = GroupKFold(n_splits=folds)
    correct = 0
    count = 0

    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(np.zeros(len(samples)), groups=groups), start=1
    ):
        train_samples = [samples[index] for index in train_indices]
        validation_samples = [samples[index] for index in validation_indices]
        models, _ = train_models(
            train_samples,
            label_ids,
            n_states,
            n_mixes,
            max_iter,
            seed + fold,
        )
        for _, true_label, features in validation_samples:
            predicted_label, _ = predict_features(models, label_ids, features)
            correct += predicted_label == true_label
            count += 1
        print(
            f"  fold {fold}/{folds}: "
            f"{100 * correct / count:.2f}% cumulative accuracy"
        )

    return 100 * correct / count


def main():
    parser = argparse.ArgumentParser(
        description="Select word-level MFCC/GMM-HMM hyperparameters and retrain."
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
        help="Training WAV directory (recursively searched)",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
        help="TextLabels.docx path",
    )
    parser.add_argument("--states", type=parse_ints, default=[3, 5, 7])
    parser.add_argument("--mixes", type=parse_ints, default=[1, 2, 3])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", default="outputs/models/selected")
    parser.add_argument("--report-dir", default="outputs/reports/selected")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    label_ids = list(labels)
    samples = load_samples(args.audio_dir, labels)
    speaker_count = len({speaker for speaker, _, _ in samples})
    if args.folds < 2 or args.folds > speaker_count:
        parser.error(f"--folds must be between 2 and {speaker_count}")
    if args.max_iter < 1:
        parser.error("--max-iter must be positive")

    print(
        f"Loaded {len(samples)} utterances, {len(label_ids)} words, "
        f"{speaker_count} speakers; MFCC={preprocessing.N_MFCC}"
    )
    results = []
    for n_states in args.states:
        for n_mixes in args.mixes:
            print(f"Evaluating nStates={n_states}, nMixes={n_mixes}")
            accuracy = evaluate_configuration(
                samples,
                label_ids,
                n_states,
                n_mixes,
                args.folds,
                args.max_iter,
                args.seed,
            )
            results.append(
                {
                    "N_MFCC": preprocessing.N_MFCC,
                    "nStates": n_states,
                    "nMixes": n_mixes,
                    "accuracy_percent": accuracy,
                    "folds": args.folds,
                }
            )

    results.sort(
        key=lambda row: (
            -row["accuracy_percent"],
            row["nStates"],
            row["nMixes"],
        )
    )
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "hyperparameter_results.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    best = results[0]
    best_config = {
        "N_MFCC": best["N_MFCC"],
        "nStates": best["nStates"],
        "nMixes": best["nMixes"],
        "validation_accuracy_percent": best["accuracy_percent"],
        "folds": args.folds,
    }
    with (report_dir / "best_model.json").open("w", encoding="utf-8") as output:
        json.dump(best_config, output, ensure_ascii=False, indent=2)

    print(
        f"Best: nStates={best['nStates']}, nMixes={best['nMixes']}, "
        f"accuracy={best['accuracy_percent']:.2f}%"
    )
    print("Retraining the selected configuration using all training speakers...")
    models, histories = train_models(
        samples,
        label_ids,
        best["nStates"],
        best["nMixes"],
        args.max_iter,
        args.seed,
    )

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with (model_dir / "word_hmms.pkl").open("wb") as output:
        pickle.dump(
            {
                "models": models,
                "label_ids": label_ids,
                "labels": labels,
                "config": best_config,
            },
            output,
        )

    with (report_dir / "em_log_likelihood.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(("label_id", "label", "iteration", "log_likelihood"))
        for label_id in label_ids:
            for iteration, likelihood in enumerate(histories[label_id], start=1):
                writer.writerow((label_id, labels[label_id], iteration, likelihood))

    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(report_dir / "em_log_likelihood.pdf") as pdf:
        for label_id in label_ids:
            figure, axis = plt.subplots(figsize=(7, 4))
            axis.plot(
                range(1, len(histories[label_id]) + 1),
                histories[label_id],
                marker=".",
            )
            axis.set(
                xlabel="EM iteration",
                ylabel="Log-likelihood",
                title=f"{label_id}: {labels[label_id]}",
            )
            axis.grid(alpha=0.25)
            figure.tight_layout()
            pdf.savefig(figure)
            plt.close(figure)

    print(f"Saved model: {model_dir / 'word_hmms.pkl'}")
    print(f"Saved reports in: {report_dir}")


if __name__ == "__main__":
    main()
