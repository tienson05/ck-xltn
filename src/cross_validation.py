"""Speaker-independent 5-fold cross-validation for word-level GMM-HMMs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
import os
import pickle
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import GroupKFold

from src import preprocessing
from src.model_training import (
    load_training_sequences,
    validate_training_sequences,
)
from src.speech_hmm import find_audio_files, label_id_for_file, load_labels
from src.hmm import HiddenMarkovModel


N_MFCC = 39
DEFAULT_STATES = (3, 5, 7, 9, 11)
DEFAULT_MIXES = (1, 2, 3)
DEFAULT_FOLDS = 5
_WORKER_SEQUENCES = None
_WORKER_LABEL_IDS = None


def build_speaker_folds(sequences, n_splits=DEFAULT_FOLDS):
    """Make deterministic, speaker-disjoint GroupKFold splits."""
    speakers = sorted({speaker for speaker, _, _ in sequences})
    if len(speakers) != 20:
        raise ValueError(f"Expected 20 speakers, found {len(speakers)}")
    if n_splits != DEFAULT_FOLDS:
        raise ValueError("This task requires exactly 5 folds")

    groups = np.asarray([speaker for speaker, _, _ in sequences])
    indices = np.arange(len(sequences))
    folds = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        GroupKFold(n_splits=n_splits).split(indices, groups=groups), start=1
    ):
        train_speakers = {sequences[index][0] for index in train_indices}
        validation_speakers = {
            sequences[index][0] for index in validation_indices
        }
        if len(train_speakers) != 16 or len(validation_speakers) != 4:
            raise RuntimeError(
                f"Fold {fold_number} must contain 16 train and 4 validation speakers"
            )
        if train_speakers & validation_speakers:
            raise RuntimeError(f"Speaker leakage detected in fold {fold_number}")
        folds.append((train_indices, validation_indices))
    return folds


def make_fold_signature(sequences, labels, folds, experiment_config):
    return {
        "labels": labels,
        "speakers": sorted({speaker for speaker, _, _ in sequences}),
        "folds": [
            {
                "train_speakers": sorted(
                    {sequences[index][0] for index in train_indices}
                ),
                "validation_speakers": sorted(
                    {sequences[index][0] for index in validation_indices}
                ),
            }
            for train_indices, validation_indices in folds
        ],
        "experiment": experiment_config,
    }


def configuration_key(n_states, n_mixes):
    return f"states_{n_states}_mixes_{n_mixes}"


def load_or_extract_mfcc_cache(audio_dir, labels, cache_path):
    """Reuse on-disk MFCC sequences while source files and feature settings match."""
    files = find_audio_files(audio_dir)
    source_files = [
        {
            "path": str(path.resolve()),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in files
    ]
    cache_signature = {
        "audio_dir": str(Path(audio_dir).resolve()),
        "source_files": source_files,
        "labels": labels,
        "N_MFCC": N_MFCC,
        "feature_pipeline": "ste-energy20db-pad100ms-mfcc-delta-v2",
    }
    cache_path = Path(cache_path)
    if cache_path.is_file():
        with cache_path.open("rb") as source:
            cached = pickle.load(source)
        if cached.get("signature") == cache_signature:
            sequences = cached.get("sequences")
            if sequences and len(sequences) == len(files):
                print(f"Loaded cached MFCC for {len(sequences)} WAV files")
                return sequences

    sequences = load_training_sequences(audio_dir, labels)
    if len(sequences) != len(files):
        raise ValueError(
            f"Expected MFCC sequences for all {len(files)} WAV files; "
            f"extracted {len(sequences)}"
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=cache_path.parent,
        prefix=f"{cache_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as output:
        temporary_path = Path(output.name)
        pickle.dump(
            {"signature": cache_signature, "sequences": sequences},
            output,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    temporary_path.replace(cache_path)
    print(f"Extracted and cached MFCC for {len(sequences)} WAV files")
    return sequences


def _read_checkpoint(path, signature):
    if not path.is_file():
        return {"signature": signature, "configurations": {}}
    with path.open("rb") as source:
        checkpoint = pickle.load(source)
    if checkpoint.get("signature") != signature:
        raise ValueError(
            f"Checkpoint {path} does not match the current dataset or folds; "
            "use another checkpoint path"
        )
    return checkpoint


def _save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as output:
        pickle.dump(checkpoint, output, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)


def _load_fold_result(checkpoint, key, fold_number):
    return checkpoint["configurations"].get(key, {}).get("folds", {}).get(
        str(fold_number)
    )


def _save_fold_result(checkpoint, key, fold_number, result):
    config_result = checkpoint["configurations"].setdefault(key, {"folds": {}})
    config_result["folds"][str(fold_number)] = result


def _initialize_worker(sequences, label_ids):
    global _WORKER_SEQUENCES, _WORKER_LABEL_IDS
    _WORKER_SEQUENCES = sequences
    _WORKER_LABEL_IDS = label_ids


def _evaluate_fold_worker(task):
    (
        train_indices,
        validation_indices,
        n_states,
        n_mixes,
        max_iter,
        tol,
        var_floor,
        seed,
    ) = task
    return evaluate_fold(
        _WORKER_SEQUENCES,
        train_indices,
        validation_indices,
        _WORKER_LABEL_IDS,
        n_states,
        n_mixes,
        max_iter,
        tol,
        var_floor,
        seed,
    )


def _train_fold_models(
    train_sequences,
    label_ids,
    n_states,
    n_mixes,
    max_iter,
    tol,
    var_floor,
    seed,
    terminal_state_only=False,
):
    models = {}
    for label_id in label_ids:
        observations = [
            features
            for _, current_label, features in train_sequences
            if current_label == label_id
        ]
        if len(observations) != 16:
            raise ValueError(
                f"Fold training for {label_id} requires 16 sequences; "
                f"found {len(observations)}"
            )
        model = HiddenMarkovModel(
            n_states=n_states,
            n_mixes=n_mixes,
            n_features=N_MFCC,
            max_iter=max_iter,
            tol=tol,
            var_floor=var_floor,
            random_state=seed,
            terminal_state_only=terminal_state_only,
        )
        model.fit(observations)
        if not model.monitor_.history or not all(
            math.isfinite(value) for value in model.monitor_.history
        ):
            raise FloatingPointError(
                f"Non-finite training log-likelihood for {label_id}"
            )
        models[label_id] = model
    return models


def evaluate_fold(
    sequences,
    train_indices,
    validation_indices,
    label_ids,
    n_states,
    n_mixes,
    max_iter=30,
    tol=1e-3,
    var_floor=1e-3,
    seed=42,
    terminal_state_only=False,
):
    train_sequences = [sequences[index] for index in train_indices]
    validation_sequences = [sequences[index] for index in validation_indices]
    train_speakers = {speaker for speaker, _, _ in train_sequences}
    validation_speakers = {speaker for speaker, _, _ in validation_sequences}
    if len(train_speakers) != 16 or len(validation_speakers) != 4:
        raise ValueError("Expected 16 training and 4 validation speakers per fold")
    if train_speakers & validation_speakers:
        raise ValueError("Speaker leakage between training and validation")

    models = _train_fold_models(
        train_sequences,
        label_ids,
        n_states,
        n_mixes,
        max_iter,
        tol,
        var_floor,
        seed,
        terminal_state_only,
    )
    correct = 0
    predictions = []
    for speaker, true_label, features in validation_sequences:
        scores = [models[label_id].score(features) for label_id in label_ids]
        if not np.all(np.isfinite(scores)):
            raise FloatingPointError(
                f"Non-finite validation scores for speaker {speaker}, {true_label}"
            )
        predicted_label = label_ids[int(np.argmax(scores))]
        correct += predicted_label == true_label
        predictions.append(
            {
                "speaker": speaker,
                "true_label_id": true_label,
                "predicted_label_id": predicted_label,
                "correct": bool(predicted_label == true_label),
            }
        )

    accuracy = correct / len(validation_sequences)
    return {
        "accuracy": float(accuracy),
        "correct": int(correct),
        "total": len(validation_sequences),
        "train_speakers": sorted(train_speakers),
        "validation_speakers": sorted(validation_speakers),
        "predictions": predictions,
    }


def run_cross_validation(
    sequences,
    labels,
    output_dir="outputs/reports/cross_validation",
    states=DEFAULT_STATES,
    mixes=DEFAULT_MIXES,
    max_iter=30,
    tol=1e-3,
    var_floor=1e-3,
    seed=42,
    resume=True,
    workers=5,
):
    if preprocessing.N_MFCC != N_MFCC:
        raise ValueError(f"Cross-validation requires N_MFCC={N_MFCC}")
    if not labels or any(value < 1 for value in (*states, *mixes)):
        raise ValueError("Labels and positive state/mixture counts are required")
    if max_iter < 1 or tol < 0 or var_floor <= 0:
        raise ValueError("Invalid Baum-Welch iteration, tolerance, or variance floor")
    if workers < 1:
        raise ValueError("workers must be positive")
    if len(sequences) != 20 * len(labels):
        raise ValueError(
            f"Expected 20 sequences per each of {len(labels)} labels; "
            f"found {len(sequences)} total sequences"
        )
    validate_training_sequences(sequences, list(labels), expected_speakers=20)
    for _, label_id, features in sequences:
        if features.ndim != 2 or features.shape[1] != N_MFCC:
            raise ValueError(f"{label_id} features must have shape (T, {N_MFCC})")
        if not np.all(np.isfinite(features)):
            raise ValueError(f"Non-finite MFCC values found for {label_id}")

    folds = build_speaker_folds(sequences, DEFAULT_FOLDS)
    experiment_config = {
        "N_MFCC": N_MFCC,
        "states": list(states),
        "mixes": list(mixes),
        "max_iter": max_iter,
        "tol": tol,
        "var_floor": var_floor,
        "seed": seed,
    }
    signature = make_fold_signature(
        sequences, labels, folds, experiment_config
    )
    checkpoint_path = Path(output_dir) / "cv_checkpoint.pkl"
    checkpoint = (
        _read_checkpoint(checkpoint_path, signature)
        if resume
        else {"signature": signature, "configurations": {}}
    )
    results = []

    worker_count = min(workers, DEFAULT_FOLDS)
    total_configs = len(states) * len(mixes)
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker,
        initargs=(sequences, list(labels)),
    ) as executor:
        for config_index, (n_states, n_mixes) in enumerate(
            ((n_states, n_mixes) for n_states in states for n_mixes in mixes),
            start=1,
        ):
            key = configuration_key(n_states, n_mixes)
            completed = {}
            pending = {}
            print(
                f"[{config_index}/{total_configs}] nStates={n_states}, "
                f"nMixes={n_mixes}",
                flush=True,
            )
            for fold_index, (train_indices, validation_indices) in enumerate(
                folds, start=1
            ):
                fold_result = _load_fold_result(checkpoint, key, fold_index)
                if fold_result is not None:
                    completed[fold_index] = fold_result
                    continue
                task = (
                    train_indices.tolist(),
                    validation_indices.tolist(),
                    n_states,
                    n_mixes,
                    max_iter,
                    tol,
                    var_floor,
                    seed + fold_index,
                )
                future = executor.submit(_evaluate_fold_worker, task)
                pending[future] = fold_index

            for future in as_completed(pending):
                fold_index = pending[future]
                fold_result = future.result()
                completed[fold_index] = fold_result
                _save_fold_result(checkpoint, key, fold_index, fold_result)
                _save_checkpoint(checkpoint_path, checkpoint)
                print(
                    f"  fold {fold_index}/5: "
                    f"accuracy={fold_result['accuracy'] * 100:.2f}% "
                    f"({fold_result['correct']}/{fold_result['total']})",
                    flush=True,
                )

            fold_results = [completed[index] for index in range(1, DEFAULT_FOLDS + 1)]
            fold_accuracies = np.asarray(
                [item["accuracy"] for item in fold_results], dtype=np.float64
            )
            results.append(
                {
                    "N_MFCC": N_MFCC,
                    "nStates": n_states,
                    "nMixes": n_mixes,
                    "fold_accuracies_percent": [
                        float(value * 100) for value in fold_accuracies
                    ],
                    "accuracy_mean_percent": float(fold_accuracies.mean() * 100),
                    "accuracy_std_percent": float(fold_accuracies.std(ddof=1) * 100),
                    "folds": DEFAULT_FOLDS,
                    "seed": seed,
                }
            )

    results.sort(
        key=lambda result: (
            -result["accuracy_mean_percent"],
            result["accuracy_std_percent"],
            result["nStates"],
            result["nMixes"],
        )
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _write_results(results, labels, destination, states, mixes)
    return results


def _write_results(results, labels, output_dir, states, mixes):
    fieldnames = [
        "N_MFCC",
        "nStates",
        "nMixes",
        *(f"fold_{index}_accuracy_percent" for index in range(1, DEFAULT_FOLDS + 1)),
        "accuracy_mean_percent",
        "accuracy_std_percent",
        "folds",
        "seed",
    ]
    csv_path = output_dir / "cv_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                key: value
                for key, value in result.items()
                if key != "fold_accuracies_percent"
            }
            row.update(
                {
                    f"fold_{index}_accuracy_percent": value
                    for index, value in enumerate(
                        result["fold_accuracies_percent"], start=1
                    )
                }
            )
            writer.writerow(row)

    best = results[0]
    with (output_dir / "best_config.json").open("w", encoding="utf-8") as output:
        json.dump(
            {
                "N_MFCC": best["N_MFCC"],
                "nStates": best["nStates"],
                "nMixes": best["nMixes"],
                "accuracy_mean_percent": best["accuracy_mean_percent"],
                "accuracy_std_percent": best["accuracy_std_percent"],
                "fold_accuracies_percent": best["fold_accuracies_percent"],
                "folds": best["folds"],
                "seed": best["seed"],
                "selection_rule": (
                    "Highest mean 5-fold accuracy; ties broken by lower standard "
                    "deviation, then fewer states, then fewer mixtures"
                ),
                "validation_data": "Dataset_Train only; speaker-grouped folds",
            },
            output,
            ensure_ascii=False,
            indent=2,
        )

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
    except ImportError as error:
        raise RuntimeError(
            "Writing cv_results.xlsx requires openpyxl; install it with "
            "'py -3.11 -m pip install openpyxl'"
        ) from error

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "CV Results"
    sheet.append(fieldnames)
    for result in results:
        row = {
            key: value
            for key, value in result.items()
            if key != "fold_accuracies_percent"
        }
        row.update(
            {
                f"fold_{index}_accuracy_percent": value
                for index, value in enumerate(
                    result["fold_accuracies_percent"], start=1
                )
            }
        )
        sheet.append([row.get(field) for field in fieldnames])
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="244062")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        width = min(
            max(len(str(cell.value or "")) for cell in column) + 2,
            32,
        )
        sheet.column_dimensions[column[0].column_letter].width = width
    workbook.save(output_dir / "cv_results.xlsx")

    figure, axis = plt.subplots(figsize=(12, 6))
    for n_mixes in mixes:
        group = [item for item in results if item["nMixes"] == n_mixes]
        group.sort(key=lambda item: item["nStates"])
        axis.errorbar(
            [item["nStates"] for item in group],
            [item["accuracy_mean_percent"] for item in group],
            yerr=[item["accuracy_std_percent"] for item in group],
            marker="o",
            capsize=4,
            label=f"nMixes={n_mixes}",
        )
    axis.set(
        xlabel="nStates",
        ylabel="5-fold validation accuracy (%)",
        title="Speaker-independent GMM-HMM cross-validation",
        xticks=states,
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "cv_accuracy.png", dpi=160)
    plt.close(figure)

    # Matrix view for slides: rows = nStates, columns = nMixes.
    matrix = np.full((len(states), len(mixes)), np.nan)
    std_matrix = np.full((len(states), len(mixes)), np.nan)
    lookup = {(item["nStates"], item["nMixes"]): item for item in results}
    for row_index, n_states in enumerate(states):
        for column_index, n_mixes in enumerate(mixes):
            item = lookup[(n_states, n_mixes)]
            matrix[row_index, column_index] = item["accuracy_mean_percent"]
            std_matrix[row_index, column_index] = item["accuracy_std_percent"]

    fig_matrix, axis_matrix = plt.subplots(figsize=(10.5, 7.2))
    axis_matrix.set_title(
        "Ma trận độ chính xác 5-fold CV  ·  N_MFCC = 39",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )
    axis_matrix.set_xticks(np.arange(len(mixes)))
    axis_matrix.set_yticks(np.arange(len(states)))
    axis_matrix.set_xticklabels([f"nMixes = {value}" for value in mixes], fontsize=11)
    axis_matrix.set_yticklabels([f"nStates = {value}" for value in states], fontsize=11)
    axis_matrix.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

    cmap = plt.cm.YlGn
    normalized = matrix / 100.0
    axis_matrix.imshow(normalized, cmap=cmap, vmin=0.65, vmax=0.88, aspect="auto")

    best_row = states.index(best["nStates"])
    best_column = mixes.index(best["nMixes"])

    for row_index in range(len(states)):
        for column_index in range(len(mixes)):
            accuracy = matrix[row_index, column_index]
            std = std_matrix[row_index, column_index]
            is_best = (row_index == best_row and column_index == best_column)
            text_color = "#641923" if is_best else (
                "white" if accuracy >= 81 else "#111827"
            )
            label = f"{accuracy:.2f}%"
            if is_best:
                label += "\n✓ ĐƯỢC CHỌN"
            axis_matrix.text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=13 if is_best else 11,
                fontweight="bold" if is_best else "normal",
                color=text_color,
            )

            if is_best:
                axis_matrix.add_patch(
                    plt.Rectangle(
                        (column_index - 0.5, row_index - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#C62828",
                        linewidth=4,
                    )
                )

    axis_matrix.add_patch(
        plt.Rectangle(
            (best_column - 0.5, best_row - 0.5),
            1,
            1,
            facecolor="#FFD966",
            edgecolor="#C62828",
            linewidth=4,
            alpha=0.72,
        )
    )
    # Redraw the best text after the highlight patch.
    axis_matrix.text(
        best_column,
        best_row,
        f"{matrix[best_row, best_column]:.2f}%\n✓ ĐƯỢC CHỌN",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#641923",
    )

    axis_matrix.set_xlabel("nMixes — số Gaussian trong mỗi trạng thái", fontsize=12, labelpad=12)
    axis_matrix.set_ylabel("nStates — số trạng thái HMM", fontsize=12, labelpad=12)
    for spine in axis_matrix.spines.values():
        spine.set_visible(False)

    fig_matrix.text(
        0.5,
        0.025,
        "Giá trị trong ô là độ chính xác trung bình của 5 fold",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    fig_matrix.tight_layout(rect=(0.05, 0.06, 0.98, 0.96))
    fig_matrix.savefig(output_dir / "cv_accuracy_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig_matrix)


def main():
    parser = argparse.ArgumentParser(
        description="Select GMM-HMM hyperparameters using 5-fold speaker CV on Dataset_Train."
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    )
    parser.add_argument("--output-dir", default="outputs/reports/cross_validation")
    parser.add_argument("--states", type=int, nargs="+", default=DEFAULT_STATES)
    parser.add_argument("--mixes", type=int, nargs="+", default=DEFAULT_MIXES)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--var-floor", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(DEFAULT_FOLDS, os.cpu_count() or 1),
        help="Parallel fold workers (default: min(5, CPU count))",
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    output_dir = Path(args.output_dir)
    sequences = load_or_extract_mfcc_cache(
        args.audio_dir,
        labels,
        output_dir / "mfcc_features.pkl",
    )
    unique_speakers = sorted({speaker for speaker, _, _ in sequences})
    print(
        f"Loaded {len(sequences)} MFCC sequences, {len(labels)} words, "
        f"{len(unique_speakers)} speakers; N_MFCC={N_MFCC}"
    )
    results = run_cross_validation(
        sequences,
        labels,
        output_dir=args.output_dir,
        states=args.states,
        mixes=args.mixes,
        max_iter=args.max_iter,
        tol=args.tol,
        var_floor=args.var_floor,
        seed=args.seed,
        resume=not args.no_resume,
        workers=args.workers,
    )
    best = results[0]
    print(
        f"Best: nStates={best['nStates']}, nMixes={best['nMixes']}, "
        f"accuracy={best['accuracy_mean_percent']:.2f}% "
        f"+/- {best['accuracy_std_percent']:.2f}%"
    )
    print(f"Results saved in {args.output_dir}")


if __name__ == "__main__":
    main()
