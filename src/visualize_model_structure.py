"""Create presentation visuals for word embeddings and final HMM emissions."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from src.final_training import DEFAULT_FINAL_MODEL_DIR, load_final_models
from src.model_training import load_training_sequences
from src.speech_hmm import load_labels


def utterance_descriptors(sequences, label_ids):
    """Pool frame moments for visualization only; recognition uses full sequences."""
    descriptors = []
    records = []
    for speaker, label_id, features in sequences:
        if label_id not in label_ids:
            raise ValueError(f"Unknown label in training sequences: {label_id}")
        values = np.asarray(features, dtype=np.float64)
        if (
            values.ndim != 2
            or values.shape[0] == 0
            or values.shape[1] != 39
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(f"Invalid MFCC sequence for {speaker}/{label_id}")
        descriptors.append(
            np.concatenate((values.mean(axis=0), values.std(axis=0)))
        )
        records.append((speaker, label_id))

    return np.asarray(descriptors), records


def _class_colors(label_count):
    return plt.cm.hsv(np.linspace(0.0, 1.0, label_count, endpoint=False))


def _plot_embedding(coordinates, records, labels, output_path, title, axes_labels):
    label_ids = list(labels)
    colors = _class_colors(len(label_ids))
    color_by_label = dict(zip(label_ids, colors))
    figure, axis = plt.subplots(figsize=(18, 11), facecolor="white")
    for label_id in label_ids:
        indices = [
            index for index, (_, current_label) in enumerate(records)
            if current_label == label_id
        ]
        points = coordinates[indices]
        axis.scatter(
            points[:, 0],
            points[:, 1],
            s=27,
            alpha=0.68,
            color=color_by_label[label_id],
            edgecolors="white",
            linewidths=0.25,
        )
    axis.set_title(title, fontsize=19, fontweight="bold", loc="left", pad=18)
    axis.set_xlabel(axes_labels[0], fontsize=12)
    axis.set_ylabel(axes_labels[1], fontsize=12)
    axis.grid(alpha=0.16)
    axis.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Line2D(
            [0], [0],
            marker="o",
            linestyle="",
            markersize=7,
            markerfacecolor=color_by_label[label_id],
            markeredgecolor="white",
            label=f"{label_id}  {labels[label_id]}",
        )
        for label_id in label_ids
    ]
    axis.legend(
        handles=handles,
        title="Mã từ / nhãn",
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        ncol=2,
        fontsize=8.5,
        title_fontsize=10,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.35,
    )
    figure.text(
        0.09,
        0.025,
        (
            "Mỗi chấm là một WAV. Tọa độ dùng trung bình + độ lệch chuẩn "
            "theo frame chỉ để trực quan hóa; GMM-HMM nhận dạng bằng toàn bộ "
            "chuỗi MFCC theo thời gian."
        ),
        fontsize=10,
        color="#526579",
    )
    figure.subplots_adjust(left=0.08, right=0.70, bottom=0.10, top=0.90)
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_state_emissions(model, label_id, label, output_path):
    """Plot final diagonal-Gaussian means and standard deviations by HMM state."""
    if not model.is_fitted_:
        raise ValueError(f"Model {label_id} is not fitted")
    means = np.asarray(model.means_[:, 0, :], dtype=np.float64)
    standard_deviations = np.sqrt(
        np.asarray(model.covars_[:, 0, :], dtype=np.float64)
    )
    if not np.all(np.isfinite(means)) or not np.all(
        np.isfinite(standard_deviations)
    ):
        raise FloatingPointError(f"Non-finite emission parameters in {label_id}")

    coefficient_labels = [
        *(f"MFCC {index + 1}" for index in range(13)),
        *(f"Δ {index + 1}" for index in range(13)),
        *(f"ΔΔ {index + 1}" for index in range(13)),
    ]
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for axis, values, title, cmap in (
        (axes[0], means, "Gaussian mean", "coolwarm"),
        (axes[1], standard_deviations, "Gaussian standard deviation", "magma"),
    ):
        image = axis.imshow(
            values,
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            cmap=cmap,
        )
        axis.set_ylabel("HMM state")
        axis.set_yticks(range(model.n_states))
        axis.set_title(title, loc="left", fontweight="bold")
        figure.colorbar(image, ax=axis, pad=0.015)
    axes[-1].set_xticks(range(len(coefficient_labels)))
    axes[-1].set_xticklabels(
        coefficient_labels, rotation=65, ha="right", fontsize=8
    )
    axes[-1].set_xlabel("MFCC feature dimension")
    figure.suptitle(
        f"Emission parameters by HMM state — {label_id}: {label}",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.015,
        (
            f"Final model: {model.n_states} states, {model.n_mixes} Gaussian "
            "mixture/state, diagonal covariance. These are learned final "
            "parameters, not per-state EM histories."
        ),
        fontsize=9.5,
        color="#526579",
    )
    figure.tight_layout(rect=(0.02, 0.06, 0.98, 0.94))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def create_model_visualizations(
    audio_dir="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    labels_path="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/model_visualization",
    state_label_id="VC014",
    random_state=42,
):
    models, model_labels, config = load_final_models(model_dir)
    labels = load_labels(labels_path)
    if labels != model_labels:
        raise ValueError("TextLabels do not match the final model label metadata")
    if config["N_MFCC"] != 39:
        raise ValueError("Visualization expects the current 39-dimensional pipeline")
    if state_label_id not in models:
        raise ValueError(f"Unknown state-emission example label: {state_label_id}")

    sequences = load_training_sequences(audio_dir, labels)
    expected_count = config["speaker_count"] * config["word_count"]
    if len(sequences) != expected_count:
        raise ValueError(
            f"Expected {expected_count} training sequences, found {len(sequences)}"
        )
    descriptors, records = utterance_descriptors(sequences, list(labels))
    if len(records) != expected_count:
        raise RuntimeError("Descriptor count does not match the training set")

    standardized = StandardScaler().fit_transform(descriptors)
    pca = PCA(n_components=2, random_state=random_state)
    pca_coordinates = pca.fit_transform(standardized)
    pca_variance = 100.0 * float(np.sum(pca.explained_variance_ratio_))

    tsne_input = PCA(
        n_components=min(30, standardized.shape[1], len(standardized) - 1),
        random_state=random_state,
    ).fit_transform(standardized)
    tsne_coordinates = TSNE(
        n_components=2,
        perplexity=min(30.0, (len(records) - 1) / 3),
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=random_state,
    ).fit_transform(tsne_input)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pca_path = destination / "word_embedding_pca.png"
    tsne_path = destination / "word_embedding_tsne.png"
    state_path = destination / f"state_emissions_{state_label_id}.png"
    _plot_embedding(
        pca_coordinates,
        records,
        labels,
        pca_path,
        f"PCA 2D — 52 từ, {len(records)} phát ngôn",
        (
            f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}% variance)",
            f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}% variance)",
        ),
    )
    _plot_embedding(
        tsne_coordinates,
        records,
        labels,
        tsne_path,
        f"t-SNE 2D — 52 từ, {len(records)} phát ngôn",
        ("t-SNE dimension 1", "t-SNE dimension 2"),
    )
    plot_state_emissions(
        models[state_label_id],
        state_label_id,
        labels[state_label_id],
        state_path,
    )

    coordinates_path = destination / "word_embedding_coordinates.csv"
    with coordinates_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "speaker",
                "label_id",
                "label",
                "pca_1",
                "pca_2",
                "tsne_1",
                "tsne_2",
            )
        )
        for index, (speaker, label_id) in enumerate(records):
            writer.writerow(
                (
                    speaker,
                    label_id,
                    labels[label_id],
                    *pca_coordinates[index],
                    *tsne_coordinates[index],
                )
            )
    return {
        "pca_path": pca_path,
        "tsne_path": tsne_path,
        "state_emissions_path": state_path,
        "coordinates_path": coordinates_path,
        "pca_variance_percent": pca_variance,
        "utterances": len(records),
        "classes": len(labels),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Visualize 52-word feature embeddings and final HMM emissions."
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
    )
    parser.add_argument(
        "--labels",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/TextLabels.docx",
    )
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument(
        "--output-dir",
        default="outputs/reports/model_visualization",
    )
    parser.add_argument("--state-label-id", default="VC014")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results = create_model_visualizations(
        audio_dir=args.audio_dir,
        labels_path=args.labels,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        state_label_id=args.state_label_id,
        random_state=args.seed,
    )
    print(
        f"Created PCA/t-SNE plots for {results['utterances']} utterances "
        f"and {results['classes']} words in {args.output_dir}"
    )
    print(
        "PCA explained variance: "
        f"{results['pca_variance_percent']:.2f}%"
    )
    print(f"State emission plot: {results['state_emissions_path']}")
    print(f"Coordinates: {results['coordinates_path']}")


if __name__ == "__main__":
    main()
