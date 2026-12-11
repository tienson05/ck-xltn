"""Benchmark segmentation variants with the fixed N_MFCC=39, nStates=11, nMixes=1 configuration."""

import argparse
import json
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

from src.audio_preprocessing import FRAME_LENGTH_MS, FRAME_STEP_MS, TARGET_SAMPLE_RATE, pre_emphasis, resample_audio, to_mono
from src.feature_extraction import N_FFT, N_STATIC_MFCC, static_mfcc, delta
from src.cross_validation import build_speaker_folds
from src.hmm import HiddenMarkovModel
from src.speech_hmm import find_audio_files, label_id_for_file, load_labels


def frames_from_signal(signal, frame_length, hop):
    if signal.size < frame_length:
        padded = np.pad(signal, (0, frame_length - signal.size))
    else:
        count = 1 + int(np.ceil((signal.size - frame_length) / hop))
        required = (count - 1) * hop + frame_length
        padded = np.pad(signal, (0, max(0, required - signal.size)))
    return np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop]


def ste_segment(signal, threshold_db, pad_ms):
    frame_length = round(TARGET_SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    hop = round(TARGET_SAMPLE_RATE * FRAME_STEP_MS / 1000)
    frames = frames_from_signal(signal, frame_length, hop)
    energy = np.mean(np.square(frames), axis=1)
    peak = float(np.max(energy))
    if peak <= 1e-12:
        return signal
    active = np.flatnonzero(energy >= peak * 10.0 ** (-threshold_db / 10.0))
    if active.size == 0:
        return signal
    pad = round(TARGET_SAMPLE_RATE * pad_ms / 1000)
    start = max(0, int(active[0]) * hop - pad)
    end = min(signal.size, int(active[-1]) * hop + frame_length + pad)
    return signal[start:end]


def energy_center_segment(signal, threshold_db=25.0, pad_ms=100.0):
    frame_length = round(TARGET_SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    hop = round(TARGET_SAMPLE_RATE * FRAME_STEP_MS / 1000)
    frames = frames_from_signal(signal, frame_length, hop)
    energy = np.mean(np.square(frames), axis=1)
    peak = float(np.max(energy))
    if peak <= 1e-12:
        return signal
    active = np.flatnonzero(energy >= peak * 10.0 ** (-threshold_db / 10.0))
    if active.size == 0:
        return signal
    weights = energy[active]
    center = float(np.sum(active * weights) / np.sum(weights))
    pad = round(TARGET_SAMPLE_RATE * pad_ms / 1000)
    start = max(0, int(np.floor(center)) * hop - pad)
    end = min(signal.size, int(np.ceil(center)) * hop + frame_length + pad)
    return signal[start:end]


def cepstral_segment(signal, keep_ratio=0.90, pad_ms=80.0):
    frame_length = round(TARGET_SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    hop = round(TARGET_SAMPLE_RATE * FRAME_STEP_MS / 1000)
    frames = frames_from_signal(signal, frame_length, hop)
    energy = np.mean(np.square(frames), axis=1)
    c0 = 10.0 * np.log10(np.maximum(energy, np.finfo(np.float64).eps))
    peak = float(np.max(c0))
    active = np.flatnonzero(c0 >= peak - 30.0)
    if active.size == 0:
        return signal
    weights = np.maximum(energy[active] - np.min(energy[active]), 0.0)
    center = (float(np.sum(active * weights) / np.sum(weights)) if np.sum(weights) > 0
              else float(np.mean(active)))
    keep = max(1, int(np.ceil(active.size * keep_ratio)))
    pad_frames = round((TARGET_SAMPLE_RATE * pad_ms / 1000) / hop)
    start_frame = max(0, int(np.floor(center - keep / 2)) - pad_frames)
    end_frame = min(len(frames), int(np.ceil(center + keep / 2)) + pad_frames)
    start = start_frame * hop
    end = min(signal.size, end_frame * hop + frame_length)
    return signal[start:end]


def extract_variant(path, variant):
    audio, source_rate = sf.read(path, dtype="float64", always_2d=True)
    signal = resample_audio(to_mono(audio), source_rate, TARGET_SAMPLE_RATE)
    if variant == "whole":
        segmented = signal
    elif variant == "trim30":
        from src.audio_preprocessing import trim_silence
        segmented = trim_silence(signal, TARGET_SAMPLE_RATE, 30.0)
    elif match := re.fullmatch(r"ste(\d+)_pad(\d+)", variant):
        segmented = ste_segment(signal, float(match.group(1)), float(match.group(2)))
    elif variant == "energy_center25_pad100":
        segmented = energy_center_segment(signal, 25.0, 100.0)
    elif variant == "cepstral90_pad80":
        segmented = cepstral_segment(signal, 0.90, 80.0)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    emphasized = pre_emphasis(segmented, 0.97)
    frame_length = round(TARGET_SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    hop = round(TARGET_SAMPLE_RATE * FRAME_STEP_MS / 1000)
    count = max(1, 1 + int(np.ceil(max(0, emphasized.size - frame_length) / hop)))
    needed = (count - 1) * hop + frame_length
    padded = np.pad(emphasized, (0, max(0, needed - emphasized.size)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop][:count]
    frames = frames * np.hamming(frame_length)[None, :]
    n_fft = max(N_FFT, 2 ** int(np.ceil(np.log2(frame_length))))
    mfcc = static_mfcc(frames, TARGET_SAMPLE_RATE, N_STATIC_MFCC, n_fft)
    dm = delta(mfcc)
    ddm = delta(dm)
    return np.concatenate((mfcc, dm, ddm), axis=1)


def evaluate(sequences, labels, variant):
    folds = build_speaker_folds(sequences, 5)
    label_ids = list(labels)
    accuracies = []
    correct_total = 0
    with ProcessPoolExecutor() as executor:
        future_to_fold = {executor.submit(train_and_evaluate_fold, fold_number, train_indices, validation_indices, sequences, labels, label_ids, variant): fold_number
                           for fold_number, (train_indices, validation_indices) in enumerate(folds, 1)}
        for future in as_completed(future_to_fold):
            fold_number = future_to_fold[future]
            try:
                accuracy, correct, validation_size = future.result()
                accuracies.append(accuracy)
                correct_total += correct
                print(f"  {variant} fold {fold_number}: {accuracy:.2f}% ({correct}/{validation_size})", flush=True)
            except Exception as e:
                print(f"Error processing fold {fold_number}: {e}", flush=True)
    mean = float(np.mean(accuracies)); std = float(np.std(accuracies, ddof=1))
    print(f"  {variant}: mean={mean:.2f}% std={std:.2f}% ({correct_total}/1040)", flush=True)
    return {"variant": variant, "N_MFCC": 39, "nStates": 11, "nMixes": 1,
            "mean_accuracy_percent": mean, "std_accuracy_percent": std,
            "correct": correct_total, "total": 1040, "fold_accuracy_percent": accuracies}


def train_and_evaluate_fold(fold_number, train_indices, validation_indices, sequences, labels, label_ids, variant):
    train = [sequences[index] for index in train_indices]
    validation = [sequences[index] for index in validation_indices]
    models = {}
    for label_id in label_ids:
        observations = [f for _, y, f in train if y == label_id]
        model = HiddenMarkovModel(n_states=11, n_mixes=1, n_features=39,
                                  max_iter=30, tol=1e-3, var_floor=1e-3,
                                  random_state=42 + fold_number)
        model.fit(observations)
        models[label_id] = model
    correct = 0
    for _, true_label, features in validation:
        scores = [models[label_id].score(features) for label_id in label_ids]
        predicted = label_ids[int(np.argmax(scores))]
        correct += int(predicted == true_label)
    accuracy = 100.0 * correct / len(validation)
    return accuracy, correct, len(validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", default="Dataset_Train/Dataset_NhanDangTuRoiRac/train")
    parser.add_argument("--labels", default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx")
    parser.add_argument("--variants", nargs="+", default=["whole", "trim30", "ste20_pad100", "ste25_pad100", "ste30_pad100", "energy_center25_pad100", "cepstral90_pad80"])
    parser.add_argument("--output", default="outputs/reports/model_improvement/segmentation_benchmark.json")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    label_ids = list(labels)
    records = []
    for path in find_audio_files(args.audio_dir):
        match = re.match(r"([A-Z])", path.stem)
        if not match:
            raise ValueError(f"Cannot determine speaker: {path}")
        records.append((match.group(1), label_id_for_file(path, label_ids), path))

    results = []
    for variant in args.variants:
        print(f"Benchmarking variant: {variant}", flush=True)
        sequences = [(speaker, label_id, extract_variant(path, variant))
                     for speaker, label_id, path in records]
        results.append(evaluate(sequences, labels, variant))

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        json.dump(results, output, ensure_ascii=False, indent=2)
    print(f"Saved: {destination}", flush=True)


if __name__ == "__main__":
    main()
