"""Retrain and persist the final per-word GMM-HMMs using all training speakers."""

import argparse
import csv
import json
import math
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

from src import preprocessing
from src.audio_preprocessing import (
    FRAME_LENGTH_MS,
    FRAME_STEP_MS,
    PRE_EMPHASIS_COEFFICIENT,
    SILENCE_PADDING_MS,
    SILENCE_THRESHOLD_DB,
    TARGET_SAMPLE_RATE,
)
from src.hmm import HiddenMarkovModel
from src.model_training import load_training_sequences, validate_training_sequences
from src.serialization import load_project_pickle
from src.speech_hmm import load_labels


DEFAULT_FINAL_MODEL_DIR = "outputs/models/word_models/final"


def load_best_config(path):
    """Load and validate the winning configuration written by cross-validation."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as source:
        best = json.load(source)
    required = ("N_MFCC", "nStates", "nMixes")
    missing = [key for key in required if key not in best]
    if missing:
        raise ValueError(f"{config_path} is missing keys: {', '.join(missing)}")
    if best["N_MFCC"] != preprocessing.N_MFCC:
        raise ValueError(
            f"Best config uses N_MFCC={best['N_MFCC']}; "
            f"current feature pipeline uses {preprocessing.N_MFCC}"
        )
    if best["nStates"] < 1 or best["nMixes"] < 1:
        raise ValueError("nStates and nMixes in best_config.json must be positive")
    return best


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as output:
        temporary_path = Path(output.name)
        json.dump(value, output, ensure_ascii=False, indent=2)
    os.replace(temporary_path, path)


def _atomic_pickle(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f"{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as output:
        temporary_path = Path(output.name)
        pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, path)


def _make_model_artifact(label_id, label, model, config):
    return {
        "label_id": label_id,
        "label": label,
        "config": config,
        "pi": model.startprob_.copy(),
        "A": model.transmat_.copy(),
        "B": {
            "covariance_type": "diagonal",
            "weights": model.weights_.copy(),
            "means": model.means_.copy(),
            "variances": model.covars_.copy(),
        },
        "model": model,
        "log_likelihood_history": list(model.monitor_.history),
    }


def train_final_models(
    sequences,
    labels,
    best_config,
    output_dir=DEFAULT_FINAL_MODEL_DIR,
    max_iter=30,
    tol=1e-3,
    var_floor=1e-3,
    seed=42,
    expected_speakers=20,
):
    """Train all word models from scratch, using every supplied speaker sequence."""
    if not labels:
        raise ValueError("At least one word label is required")
    if max_iter < 1 or tol < 0 or var_floor <= 0:
        raise ValueError("Invalid max_iter, convergence tolerance, or variance floor")
    if best_config["N_MFCC"] != preprocessing.N_MFCC:
        raise ValueError("Best configuration and MFCC feature dimension do not match")
    if len(sequences) != expected_speakers * len(labels):
        raise ValueError(
            f"Expected {expected_speakers * len(labels)} WAV sequences "
            f"({expected_speakers} speakers x {len(labels)} words), "
            f"found {len(sequences)}"
        )

    sequences_by_label, speakers = validate_training_sequences(
        sequences, list(labels), expected_speakers
    )
    config = {
        "N_MFCC": preprocessing.N_MFCC,
        "nStates": int(best_config["nStates"]),
        "nMixes": int(best_config["nMixes"]),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "var_floor": float(var_floor),
        "random_state": int(seed),
        "training_dataset": "Dataset_Train",
        "speakers": speakers,
        "speaker_count": len(speakers),
        "word_count": len(labels),
        "labels": labels,
        "utterances_per_word": expected_speakers,
        "total_utterances": len(sequences),
        "feature_config": {
            "type": "13 MFCC + 13 Delta + 13 Delta-Delta",
            "sample_rate_hz": TARGET_SAMPLE_RATE,
            "frame_length_ms": FRAME_LENGTH_MS,
            "frame_step_ms": FRAME_STEP_MS,
            "pre_emphasis_coefficient": PRE_EMPHASIS_COEFFICIENT,
            "silence_trim_threshold_db": SILENCE_THRESHOLD_DB,
            "silence_padding_ms": SILENCE_PADDING_MS,
        },
        "hmm_config": {
            "topology": "left-to-right; state 0 initial; self/next transitions",
            "transition_matrix": "A",
            "initial_distribution": "pi",
            "emission_distribution": "diagonal Gaussian mixture",
            "emission_parameters": "B.weights, B.means, B.variances",
        },
        "cross_validation_selection": best_config,
        "status": "in_progress",
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    models_dir = destination / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    histories = {}
    models = {}
    _atomic_json(destination / "model_config.json", config)

    for label_id, label in labels.items():
        utterances = [
            features for _, features in sequences_by_label[label_id]
        ]
        model = HiddenMarkovModel(
            n_states=config["nStates"],
            n_mixes=config["nMixes"],
            n_features=config["N_MFCC"],
            max_iter=config["max_iter"],
            tol=config["tol"],
            var_floor=config["var_floor"],
            random_state=config["random_state"],
        ).fit(utterances)

        history = list(model.monitor_.history)
        if not history or not all(math.isfinite(value) for value in history):
            raise FloatingPointError(
                f"Non-finite or empty log-likelihood history for {label_id}"
            )
        if len(utterances) != expected_speakers:
            raise RuntimeError(
                f"{label_id} was not trained on all {expected_speakers} speakers"
            )

        models[label_id] = model
        histories[label_id] = history
        _atomic_pickle(
            models_dir / f"{label_id}.pkl",
            _make_model_artifact(label_id, label, model, config),
        )
        print(
            f"{label_id} {label}: trained from {len(utterances)} utterances, "
            f"{len(history) - 1} EM updates",
            flush=True,
        )

    config["status"] = "complete"
    _atomic_json(destination / "model_config.json", config)
    with (destination / "log_likelihood.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(("label_id", "label", "iteration", "log_likelihood"))
        for label_id, history in histories.items():
            for iteration, likelihood in enumerate(history):
                writer.writerow((label_id, labels[label_id], iteration, likelihood))

    return models, histories, config


def load_final_models(
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    expected_model_count=52,
):
    """Load and validate all persisted final models without training."""
    directory = Path(model_dir)
    with (directory / "model_config.json").open("r", encoding="utf-8") as source:
        config = json.load(source)
    if config.get("status") != "complete":
        raise ValueError(f"Final model directory is not marked complete: {directory}")
    labels = config.get("labels")
    if not labels or len(labels) != config.get("word_count"):
        raise ValueError(f"Invalid label metadata in {directory / 'model_config.json'}")

    models = {}
    for label_id, label in labels.items():
        model_path = directory / "models" / f"{label_id}.pkl"
        with model_path.open("rb") as source:
            artifact = load_project_pickle(source)
        model = artifact.get("model")
        if (
            artifact.get("label_id") != label_id
            or artifact.get("label") != label
            or not isinstance(model, HiddenMarkovModel)
            or not model.is_fitted_
        ):
            raise ValueError(f"Invalid final model artifact: {model_path}")
        artifact_config = dict(artifact.get("config", {}))
        expected_config = dict(config)
        artifact_config.pop("status", None)
        expected_config.pop("status", None)
        if artifact_config != expected_config:
            raise ValueError(f"Model configuration mismatch: {model_path}")
        if not (
            np.array_equal(artifact["pi"], model.startprob_)
            and np.array_equal(artifact["A"], model.transmat_)
            and np.array_equal(artifact["B"]["weights"], model.weights_)
            and np.array_equal(artifact["B"]["means"], model.means_)
            and np.array_equal(artifact["B"]["variances"], model.covars_)
        ):
            raise ValueError(f"Saved HMM/GMM parameters disagree: {model_path}")
        models[label_id] = model

    if len(models) != expected_model_count:
        raise ValueError(
            f"Expected {expected_model_count} final models, loaded {len(models)}"
        )
    return models, labels, config


def main():
    parser = argparse.ArgumentParser(
        description="Retrain all final word GMM-HMMs using the best CV configuration."
    )
    parser.add_argument(
        "--best-config",
        default="outputs/reports/cross_validation/best_config.json",
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    )
    parser.add_argument("--output-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--var-floor", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_iter < 1 or args.tol < 0 or args.var_floor <= 0:
        parser.error("max-iter must be positive; tol non-negative; var-floor positive")

    best_config = load_best_config(args.best_config)
    labels = load_labels(args.labels)
    sequences = load_training_sequences(args.audio_dir, labels)
    print(
        f"Loaded {len(sequences)} utterances for {len(labels)} words and "
        f"{len({speaker for speaker, _, _ in sequences})} speakers; "
        f"selected nStates={best_config['nStates']}, "
        f"nMixes={best_config['nMixes']}",
        flush=True,
    )
    models, _, _ = train_final_models(
        sequences,
        labels,
        best_config,
        output_dir=args.output_dir,
        max_iter=args.max_iter,
        tol=args.tol,
        var_floor=args.var_floor,
        seed=args.seed,
        expected_speakers=20,
    )

    loaded_models, loaded_labels, _ = load_final_models(args.output_dir)
    if set(loaded_models) != set(models) or loaded_labels != labels:
        raise RuntimeError("Reloaded final models do not match the trained models")
    print(
        f"Saved and reloaded all {len(loaded_models)} final models from "
        f"{args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
