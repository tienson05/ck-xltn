import re
from pathlib import Path

import numpy as np
from docx import Document

from src.gmm_hmm import GaussianMixtureHMM


def load_labels(document_path):
    labels = {}
    for table in Document(document_path).tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            for index, cell in enumerate(cells):
                match = re.fullmatch(r"VC(\d{3})", cell, flags=re.IGNORECASE)
                if not match:
                    continue
                label = next((value for value in cells[index + 1:] if value), None)
                if label:
                    labels[f"VC{int(match.group(1)):03d}"] = label
    if not labels:
        raise ValueError(f"No VC labels found in {document_path}")
    return dict(sorted(labels.items()))


def label_id_for_file(file_path, label_ids):
    match = re.search(r"(\d+)$", Path(file_path).stem)
    if not match:
        raise ValueError(f"Filename must end in a word number: {file_path}")
    label_id = f"VC{int(match.group(1)):03d}"
    if label_id not in label_ids:
        raise ValueError(f"No TextLabels entry for {label_id} ({file_path})")
    return label_id


def find_audio_files(directory):
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Audio directory does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No WAV files found under {root}")
    return files


def make_model(n_states, n_mixes, max_iter, random_state):
    if n_states < 1:
        raise ValueError("nStates must be positive")
    if n_mixes < 1:
        raise ValueError("nMixes must be positive")

    return GaussianMixtureHMM(
        n_states=n_states,
        n_mixes=n_mixes,
        n_features=39,
        max_iter=max_iter,
        var_floor=1e-3,
        random_state=random_state,
    )


def fit_word_model(sequences, n_states, n_mixes, max_iter, random_state):
    if not sequences:
        raise ValueError("Cannot fit an HMM without training sequences")
    model = make_model(n_states, n_mixes, max_iter, random_state)
    model.fit(sequences)
    return model, model.monitor_.history


def train_models(samples, label_ids, n_states, n_mixes, max_iter, random_state):
    models = {}
    histories = {}
    for label_id in label_ids:
        sequences = [features for _, sample_label, features in samples if sample_label == label_id]
        if not sequences:
            raise ValueError(f"No training samples found for {label_id}")
        model, history = fit_word_model(
            sequences, n_states, n_mixes, max_iter, random_state
        )
        models[label_id] = model
        histories[label_id] = history
    return models, histories


def predict_features(models, label_ids, features):
    scores = [models[label_id].score(features) for label_id in label_ids]
    return label_ids[int(np.argmax(scores))], scores
