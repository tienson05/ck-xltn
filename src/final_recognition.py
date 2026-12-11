"""Recognize isolated-word WAV files with the persisted final GMM-HMM models."""

import argparse
import csv
import math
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
from src.final_training import DEFAULT_FINAL_MODEL_DIR, load_final_models


def _validate_feature_pipeline(config):
    """Prevent inference with models trained using a different audio pipeline."""
    expected = {
        "type": "13 MFCC + 13 Delta + 13 Delta-Delta",
        "sample_rate_hz": TARGET_SAMPLE_RATE,
        "frame_length_ms": FRAME_LENGTH_MS,
        "frame_step_ms": FRAME_STEP_MS,
        "pre_emphasis_coefficient": PRE_EMPHASIS_COEFFICIENT,
        "silence_trim_threshold_db": SILENCE_THRESHOLD_DB,
        "silence_padding_ms": SILENCE_PADDING_MS,
    }
    actual = config.get("feature_config")
    if not isinstance(actual, dict):
        raise ValueError("Final model is missing feature pipeline metadata")
    mismatches = {
        key: (actual.get(key), value)
        for key, value in expected.items()
        if actual.get(key) != value
    }
    if mismatches:
        details = ", ".join(
            f"{key}: model={model_value!r}, current={current_value!r}"
            for key, (model_value, current_value) in mismatches.items()
        )
        raise ValueError(f"Model and inference feature pipelines differ ({details})")


def collect_wav_files(input_path):
    """Resolve one WAV file or recursively collect WAV files from a directory."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file():
        if path.suffix.lower() != ".wav":
            raise ValueError(f"Input file must have a .wav extension: {path}")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Input path is neither a file nor a directory: {path}")

    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() == ".wav"
    )
    if not files:
        raise ValueError(f"No WAV files found under {path}")
    return files


def recognize_wav_files(
    input_path,
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_csv="outputs/reports/test/final_predictions.csv",
    expected_model_count=52,
):
    """Score each WAV against every model and write predictions without ground truth."""
    models, labels, config = load_final_models(
        model_dir, expected_model_count=expected_model_count
    )
    _validate_feature_pipeline(config)
    feature_count = config.get("N_MFCC")
    if feature_count != preprocessing.N_MFCC:
        raise ValueError(
            f"Model expects {feature_count} features, but the current MFCC "
            f"pipeline returns {preprocessing.N_MFCC}"
        )

    label_ids = list(labels)
    files = collect_wav_files(input_path)
    records = []
    for path in files:
        features = preprocessing.get_mfcc(str(path))
        if (
            features.ndim != 2
            or features.shape[0] == 0
            or features.shape[1] != feature_count
            or not np.all(np.isfinite(features))
        ):
            raise ValueError(
                f"Invalid MFCC sequence for {path}: expected finite non-empty "
                f"(T, {feature_count}), got {features.shape}"
            )

        scores = {
            label_id: float(models[label_id].score(features))
            for label_id in label_ids
        }
        if not all(math.isfinite(score) for score in scores.values()):
            raise FloatingPointError(f"Non-finite model score while recognizing {path}")
        predicted_label_id = max(label_ids, key=scores.__getitem__)
        records.append(
            {
                "file": str(path.resolve()),
                "predicted_label_id": predicted_label_id,
                "predicted_label": labels[predicted_label_id],
                "best_log_likelihood": scores[predicted_label_id],
                "frames": len(features),
                "scores": scores,
            }
        )

    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "file",
        "predicted_label_id",
        "predicted_label",
        "best_log_likelihood",
        "frames",
        *(f"log_likelihood_{label_id}" for label_id in label_ids),
    ]
    with destination.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for record in records:
            row = {
                "file": record["file"],
                "predicted_label_id": record["predicted_label_id"],
                "predicted_label": record["predicted_label"],
                "best_log_likelihood": record["best_log_likelihood"],
                "frames": record["frames"],
            }
            row.update(
                {
                    f"log_likelihood_{label_id}": record["scores"][label_id]
                    for label_id in label_ids
                }
            )
            writer.writerow(row)

    return records, destination


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recognize one WAV file or a directory of WAV files using the "
            "52 final GMM-HMM word models."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to one WAV file or a directory containing WAV files",
    )
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument(
        "--output-csv",
        default="outputs/reports/test/final_predictions.csv",
    )
    args = parser.parse_args()

    records, output_path = recognize_wav_files(
        args.input,
        model_dir=args.model_dir,
        output_csv=args.output_csv,
    )
    print(f"Recognized {len(records)} WAV file(s)")
    print(f"Predictions and all 52 model scores: {output_path}")


if __name__ == "__main__":
    main()
