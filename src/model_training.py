"""Train, persist, and reload one independent GMM-HMM per word."""

import argparse
import csv
import json
import pickle
import re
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
from src.serialization import load_project_pickle
from src.speech_hmm import find_audio_files, label_id_for_file, load_labels


def load_training_sequences(audio_dir, labels):
    """Load each WAV into an independent (speaker, word, MFCC) sequence."""
    label_ids = list(labels)
    sequences = []
    seen = set()
    for path in find_audio_files(audio_dir):
        match = re.match(r"([A-Z])", path.stem)
        if not match:
            raise ValueError(f"Cannot determine speaker from filename: {path}")
        speaker = match.group(1)
        label_id = label_id_for_file(path, label_ids)
        key = (speaker, label_id)
        if key in seen:
            raise ValueError(
                f"More than one training sequence for speaker {speaker}, {label_id}"
            )
        seen.add(key)
        features = preprocessing.get_mfcc(str(path))
        if features.ndim != 2 or features.shape[1] != preprocessing.N_MFCC:
            raise ValueError(
                f"Expected MFCC shape (T, {preprocessing.N_MFCC}) for {path}, "
                f"got {features.shape}"
            )
        sequences.append((speaker, label_id, features))
    return sequences


def validate_training_sequences(sequences, label_ids, expected_speakers=20):
    """Require the requested word set and one recording per speaker and word."""
    if expected_speakers < 1:
        raise ValueError("expected_speakers must be positive")
    all_speakers = {speaker for speaker, _, _ in sequences}
    if len(all_speakers) != expected_speakers:
        raise ValueError(
            f"Expected {expected_speakers} speakers, found {len(all_speakers)}"
        )
    expected_labels = set(label_ids)
    samples_by_label = {label_id: [] for label_id in label_ids}
    seen = set()
    for speaker, label_id, features in sequences:
        if label_id not in expected_labels:
            raise ValueError(f"Unexpected training label: {label_id}")
        if (speaker, label_id) in seen:
            raise ValueError(
                f"Duplicate sequence for speaker {speaker}, label {label_id}"
            )
        seen.add((speaker, label_id))
        if features.ndim != 2 or features.shape[1] != preprocessing.N_MFCC:
            raise ValueError(
                f"{speaker}/{label_id} must have shape (T, {preprocessing.N_MFCC})"
            )
        if features.shape[0] == 0:
            raise ValueError(f"{speaker}/{label_id} has no MFCC frames")
        samples_by_label[label_id].append((speaker, features))

    for label_id, samples in samples_by_label.items():
        speakers = {speaker for speaker, _ in samples}
        if len(samples) != expected_speakers or speakers != all_speakers:
            raise ValueError(
                f"{label_id} must have exactly one utterance from each of "
                f"{expected_speakers} speakers; found {len(samples)}"
            )
    return samples_by_label, sorted(all_speakers)


def train_word_models(
    sequences,
    labels,
    output_dir,
    n_states=5,
    n_mixes=2,
    max_iter=100,
    tol=1e-3,
    var_floor=1e-3,
    random_state=42,
    expected_speakers=20,
    resume=True,
):
    """Train and save one model per label from independent utterance sequences."""
    if not labels:
        raise ValueError("At least one word label is required")
    samples_by_label, speakers = validate_training_sequences(
        sequences, list(labels), expected_speakers
    )
    config = {
        "feature_type": "MFCC + Delta + Delta-Delta",
        "n_features": preprocessing.N_MFCC,
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "frame_length_ms": FRAME_LENGTH_MS,
        "frame_step_ms": FRAME_STEP_MS,
        "pre_emphasis_coefficient": PRE_EMPHASIS_COEFFICIENT,
        "silence_threshold_db": SILENCE_THRESHOLD_DB,
        "silence_padding_ms": SILENCE_PADDING_MS,
        "n_states": n_states,
        "n_mixes": n_mixes,
        "covariance_type": "diagonal",
        "topology": "left-to-right (self and next state)",
        "max_iter": max_iter,
        "tol": tol,
        "var_floor": var_floor,
        "random_state": random_state,
        "expected_speakers": expected_speakers,
        "speakers": speakers,
        "word_count": len(labels),
        "sequences_per_word": expected_speakers,
    }

    destination = Path(output_dir)
    models_dir = destination / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    histories = {}
    for label_id, label in labels.items():
        model_path = models_dir / f"{label_id}.pkl"
        if resume and model_path.is_file():
            with model_path.open("rb") as source:
                artifact = load_project_pickle(source)
            saved_model = artifact.get("model")
            saved_history = artifact.get("log_likelihood_history")
            if (
                artifact.get("label_id") != label_id
                or artifact.get("label") != label
                or artifact.get("config") != config
                or not isinstance(saved_model, HiddenMarkovModel)
                or not saved_model.is_fitted_
                or not saved_history
                or not all(np.isfinite(saved_history))
            ):
                raise ValueError(
                    f"Existing artifact {model_path} is incompatible with this "
                    "training configuration; move it or use a new --output-dir"
                )
            models[label_id] = saved_model
            histories[label_id] = saved_history
            print(
                f"{label_id} {label}: reusing completed model "
                f"({len(saved_history) - 1} EM updates)"
            )
            continue

        utterances = [features for _, features in samples_by_label[label_id]]
        model = HiddenMarkovModel(
            n_states=n_states,
            n_mixes=n_mixes,
            n_features=preprocessing.N_MFCC,
            max_iter=max_iter,
            tol=tol,
            var_floor=var_floor,
            random_state=random_state,
        )
        model.fit(utterances)
        histories[label_id] = model.monitor_.history
        models[label_id] = model
        artifact = {
            "label_id": label_id,
            "label": label,
            "config": config,
            "model": model,
            "log_likelihood_history": model.monitor_.history,
        }
        with model_path.open("wb") as output:
            pickle.dump(artifact, output, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"{label_id} {label}: trained on {len(utterances)} independent "
            f"sequences; {len(model.monitor_.history) - 1} EM updates"
        )

    with (destination / "training_config.json").open("w", encoding="utf-8") as output:
        json.dump(
            {"config": config, "labels": labels},
            output,
            ensure_ascii=False,
            indent=2,
        )
    with (destination / "log_likelihood.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(("label_id", "label", "iteration", "log_likelihood"))
        for label_id, history in histories.items():
            for iteration, likelihood in enumerate(history):
                writer.writerow((label_id, labels[label_id], iteration, likelihood))

    return models, histories, config


def load_word_models(model_dir):
    """Reload all per-word pickle artifacts and their training configuration."""
    directory = Path(model_dir)
    config_path = directory / "training_config.json"
    with config_path.open("r", encoding="utf-8") as source:
        saved_config = json.load(source)
    labels = saved_config["labels"]
    models = {}
    for label_id in labels:
        model_path = directory / "models" / f"{label_id}.pkl"
        with model_path.open("rb") as source:
            artifact = load_project_pickle(source)
        if artifact["label_id"] != label_id:
            raise ValueError(f"Model artifact label mismatch: {model_path}")
        models[label_id] = artifact["model"]
    return models, labels, saved_config["config"]


def main():
    parser = argparse.ArgumentParser(
        description="Train and save one left-to-right diagonal GMM-HMM per word."
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
        help="Training WAV root",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
        help="TextLabels.docx path",
    )
    parser.add_argument("--output-dir", default="outputs/models/word_models")
    parser.add_argument("--states", type=int, default=5)
    parser.add_argument("--mixes", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--var-floor", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-speakers", type=int, default=20)
    args = parser.parse_args()
    if args.states < 1 or args.mixes < 1 or args.max_iter < 1:
        parser.error("--states, --mixes, and --max-iter must be positive")
    if args.tol < 0 or args.var_floor <= 0:
        parser.error("--tol must be non-negative and --var-floor must be positive")
    if args.expected_speakers < 1:
        parser.error("--expected-speakers must be positive")

    labels = load_labels(args.labels)
    sequences = load_training_sequences(args.audio_dir, labels)
    print(
        f"Loaded {len(sequences)} MFCC sequences for "
        f"{len(labels)} words and {args.expected_speakers} expected speakers"
    )
    train_word_models(
        sequences,
        labels,
        args.output_dir,
        n_states=args.states,
        n_mixes=args.mixes,
        max_iter=args.max_iter,
        tol=args.tol,
        var_floor=args.var_floor,
        random_state=args.seed,
        expected_speakers=args.expected_speakers,
    )
    print(f"Saved per-word models and training configuration in {args.output_dir}")


if __name__ == "__main__":
    main()
