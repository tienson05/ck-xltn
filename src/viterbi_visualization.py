"""Visualize Viterbi state paths for validation or future test WAV samples."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import preprocessing
from src.audio_preprocessing import FRAME_STEP_MS, TARGET_SAMPLE_RATE, load_audio
from src.cross_validation import build_speaker_folds
from src.final_recognition import _validate_feature_pipeline
from src.final_training import DEFAULT_FINAL_MODEL_DIR, load_final_models
from src.hmm import HiddenMarkovModel
from src.model_training import load_training_sequences
from src.speech_hmm import find_audio_files, label_id_for_file, load_labels


def visualize_viterbi(
    features,
    model,
    png_path,
    csv_path=None,
    waveform=None,
    sample_rate=TARGET_SAMPLE_RATE,
    label=None,
    title=None,
    show_mfcc=True,
):
    """Decode a feature sequence, save its state path plot, and export states to CSV."""
    observations = np.asarray(features, dtype=np.float64)
    if (
        observations.ndim != 2
        or observations.shape[0] == 0
        or observations.shape[1] != model.n_features
        or not np.all(np.isfinite(observations))
    ):
        raise ValueError(
            f"features must be a finite non-empty (T, {model.n_features}) array"
        )
    if not model.is_fitted_:
        raise ValueError("Viterbi visualization requires a fitted HMM")
    if sample_rate < 1:
        raise ValueError("sample_rate must be positive")

    states, path_score = model.decode(observations)
    frame_times = np.arange(len(states)) * FRAME_STEP_MS / 1000.0
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = (
        Path(csv_path)
        if csv_path is not None
        else png_path.with_suffix(".csv")
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    panel_count = 1 + (waveform is not None) + bool(show_mfcc)
    figure, axes = plt.subplots(
        panel_count,
        1,
        figsize=(12, max(3.0, 2.4 * panel_count)),
        sharex=True,
        squeeze=False,
    )
    axes = axes[:, 0]
    panel = 0

    if waveform is not None:
        signal = np.asarray(waveform, dtype=np.float64).reshape(-1)
        if signal.size == 0 or not np.all(np.isfinite(signal)):
            plt.close(figure)
            raise ValueError("waveform must be a finite, non-empty signal")
        waveform_times = np.arange(len(signal)) / sample_rate
        axes[panel].plot(waveform_times, signal, linewidth=0.55)
        axes[panel].set_ylabel("Amplitude")
        axes[panel].set_title("Preprocessed waveform")
        panel += 1

    if show_mfcc:
        image = axes[panel].imshow(
            observations[:, : min(13, observations.shape[1])].T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(
                0,
                max(frame_times[-1] + FRAME_STEP_MS / 1000.0, FRAME_STEP_MS / 1000.0),
                -0.5,
                min(13, observations.shape[1]) - 0.5,
            ),
        )
        axes[panel].set_ylabel("MFCC coefficient")
        axes[panel].set_title("Static MFCC")
        figure.colorbar(image, ax=axes[panel], label="Coefficient value")
        panel += 1

    axes[panel].step(frame_times, states, where="post", linewidth=1.4)
    axes[panel].set_ylabel("HMM state")
    axes[panel].set_xlabel("Time (seconds)")
    axes[panel].set_yticks(range(model.n_states))
    axes[panel].set_ylim(-0.5, model.n_states - 0.5)
    axes[panel].grid(axis="x", alpha=0.25)
    axes[panel].set_title(f"Viterbi state path (log probability={path_score:.2f})")
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(png_path, dpi=150)
    plt.close(figure)

    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(("frame", "time_seconds", "state"))
        for frame_index, (frame_time, state) in enumerate(zip(frame_times, states)):
            writer.writerow((frame_index, f"{frame_time:.6f}", int(state)))

    return {
        "states": states,
        "path_log_probability": float(path_score),
        "png_path": png_path,
        "csv_path": csv_path,
        "label": label,
    }


def _safe_filename(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _wav_by_speaker_and_label(audio_dir, label_ids):
    paths = {}
    for path in find_audio_files(audio_dir):
        speaker_match = re.match(r"([A-Z])", path.stem)
        if not speaker_match:
            raise ValueError(f"Cannot determine speaker from WAV filename: {path}")
        label_id = label_id_for_file(path, label_ids)
        key = (speaker_match.group(1), label_id)
        if key in paths:
            raise ValueError(f"Duplicate WAV for speaker/label {key}: {path}")
        paths[key] = path
    return paths


def visualize_validation_samples(
    audio_dir="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    labels_path="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/validation_viterbi",
    sample_count=5,
    seed=42,
    show_waveform=True,
    show_mfcc=True,
):
    """Select held-out speakers and train only the matching word models per sample."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    labels = load_labels(labels_path)
    _, _, config = load_final_models(model_dir)
    sequences = load_training_sequences(audio_dir, labels)
    folds = build_speaker_folds(sequences)
    wav_paths = _wav_by_speaker_and_label(audio_dir, labels)

    validation_candidates = []
    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        for sequence_index in validation_indices:
            validation_candidates.append(
                (fold_number, train_indices, int(sequence_index))
            )
    if sample_count > len(validation_candidates):
        raise ValueError(
            f"Requested {sample_count} validation samples, "
            f"but only {len(validation_candidates)} are available"
        )
    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        len(validation_candidates), size=sample_count, replace=False
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    trained_models = {}
    results = []
    for sample_number, candidate_index in enumerate(selected_indices, start=1):
        fold_number, train_indices, sequence_index = validation_candidates[
            int(candidate_index)
        ]
        speaker, label_id, features = sequences[sequence_index]
        model_key = (fold_number, label_id)
        if model_key not in trained_models:
            training_features = [
                sequences[int(index)][2]
                for index in train_indices
                if sequences[int(index)][1] == label_id
            ]
            if len(training_features) != 16:
                raise ValueError(
                    f"Validation fold {fold_number} requires 16 training "
                    f"utterances for {label_id}; found {len(training_features)}"
                )
            model = HiddenMarkovModel(
                n_states=config["nStates"],
                n_mixes=config["nMixes"],
                n_features=config["N_MFCC"],
                max_iter=config["max_iter"],
                tol=config["tol"],
                var_floor=config["var_floor"],
                random_state=config["random_state"] + fold_number,
            ).fit(training_features)
            trained_models[model_key] = model

        wav_path = wav_paths[(speaker, label_id)]
        waveform = None
        sample_rate = TARGET_SAMPLE_RATE
        if show_waveform:
            waveform, sample_rate = load_audio(wav_path)
        stem = _safe_filename(
            f"validation_{sample_number:02d}_fold{fold_number}_"
            f"{speaker}_{label_id}_{labels[label_id]}"
        )
        result = visualize_viterbi(
            features,
            trained_models[model_key],
            destination / f"{stem}.png",
            waveform=waveform,
            sample_rate=sample_rate,
            label=labels[label_id],
            title=(
                f"VALIDATION sample {sample_number}: fold {fold_number}, "
                f"speaker {speaker}, reference {label_id} {labels[label_id]}"
            ),
            show_mfcc=show_mfcc,
        )
        result.update(
            {
                "sample_number": sample_number,
                "fold": fold_number,
                "speaker": speaker,
                "file": str(wav_path),
                "label_id": label_id,
                "label": labels[label_id],
            }
        )
        results.append(result)
    return results


def visualize_test_samples(
    input_path,
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/test_viterbi",
    sample_count=5,
    seed=42,
    show_waveform=True,
    show_mfcc=True,
):
    """Randomly select test WAVs, classify them, then visualize predicted-model paths."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    models, labels, config = load_final_models(model_dir)
    _validate_feature_pipeline(config)
    if config["N_MFCC"] != preprocessing.N_MFCC:
        raise ValueError("Final model MFCC dimension does not match the feature pipeline")
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"Test input does not exist: {source}")
    if source.is_file():
        if source.suffix.lower() != ".wav":
            raise ValueError(f"Test input file must be a WAV: {source}")
        files = [source]
    elif source.is_dir():
        files = sorted(
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        if not files:
            raise ValueError(f"No test WAV files found under {source}")
    else:
        raise ValueError(f"Test input is not a file or directory: {source}")

    selected_count = min(sample_count, len(files))
    rng = np.random.default_rng(seed)
    selected = sorted(
        rng.choice(len(files), size=selected_count, replace=False).tolist()
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    label_ids = list(labels)
    for sample_number, file_index in enumerate(selected, start=1):
        wav_path = files[file_index]
        features = preprocessing.get_mfcc(str(wav_path))
        scores = {
            label_id: float(models[label_id].score(features))
            for label_id in label_ids
        }
        if not all(np.isfinite(list(scores.values()))):
            raise FloatingPointError(f"Non-finite model score for {wav_path}")
        predicted_id = max(label_ids, key=scores.__getitem__)
        waveform = None
        sample_rate = TARGET_SAMPLE_RATE
        if show_waveform:
            waveform, sample_rate = load_audio(wav_path)
        stem = _safe_filename(f"test_{sample_number:02d}_{wav_path.stem}_{predicted_id}")
        result = visualize_viterbi(
            features,
            models[predicted_id],
            destination / f"{stem}.png",
            waveform=waveform,
            sample_rate=sample_rate,
            label=labels[predicted_id],
            title=(
                f"TEST sample {sample_number}: {wav_path.name}, "
                f"predicted {predicted_id} {labels[predicted_id]}"
            ),
            show_mfcc=show_mfcc,
        )
        result.update(
            {
                "sample_number": sample_number,
                "file": str(wav_path),
                "predicted_label_id": predicted_id,
                "predicted_label": labels[predicted_id],
                "best_log_likelihood": scores[predicted_id],
            }
        )
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Export Viterbi state paths and visualizations for WAV samples."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validation",
        action="store_true",
        help="Use speaker-held-out Dataset_Train validation samples",
    )
    mode.add_argument(
        "--input",
        help="Future test WAV file or directory; randomly select up to five files",
    )
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-waveform",
        action="store_true",
        help="Omit waveform panel from plots",
    )
    parser.add_argument(
        "--no-mfcc",
        action="store_true",
        help="Omit static MFCC panel from plots",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    if args.validation:
        results = visualize_validation_samples(
            audio_dir=args.audio_dir,
            labels_path=args.labels,
            model_dir=args.model_dir,
            output_dir=args.output_dir or "outputs/reports/validation_viterbi",
            sample_count=args.samples,
            seed=args.seed,
            show_waveform=not args.no_waveform,
            show_mfcc=not args.no_mfcc,
        )
    else:
        results = visualize_test_samples(
            args.input,
            model_dir=args.model_dir,
            output_dir=args.output_dir or "outputs/reports/test_viterbi",
            sample_count=args.samples,
            seed=args.seed,
            show_waveform=not args.no_waveform,
            show_mfcc=not args.no_mfcc,
        )

    for result in results:
        print(
            f"{result['file']}: {result.get('label_id', result.get('predicted_label_id'))} "
            f"-> {result['png_path']} / {result['csv_path']}"
        )


if __name__ == "__main__":
    main()
