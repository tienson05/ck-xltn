import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.audio_preprocessing import load_audio
from src.feature_extraction import extract_components


def visualize(path, output_path):
    audio, sample_rate = load_audio(path)
    components = extract_components(path)
    time_axis = np.arange(audio.size) / sample_rate
    feature_names = ("mfcc", "delta", "delta_delta")
    titles = ("13 MFCC", "13 Delta", "13 Delta-Delta")

    figure, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
    axes[0].plot(time_axis, audio, linewidth=0.6)
    axes[0].set(
        title=f"{Path(path).name} — waveform after mono/resample/silence trim",
        xlabel="Time (s)",
        ylabel="Amplitude",
    )
    axes[0].grid(alpha=0.2)

    for axis, key, title in zip(axes[1:], feature_names, titles):
        values = components[key]
        image = axis.imshow(
            values.T,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(
                0,
                max(0.01, (values.shape[0] - 1) * 0.010),
                -0.5,
                values.shape[1] - 0.5,
            ),
            cmap="magma",
        )
        axis.set(title=title, xlabel="Time (s)", ylabel="Coefficient")
        figure.colorbar(image, ax=axis, label="Value")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot waveform, MFCC, Delta, and Delta-Delta for random WAV samples."
    )
    parser.add_argument(
        "--audio-dir",
        default="Dataset_Train/Dataset_NhanDangTuRoiRac/train",
        help="Training WAV root (searched recursively)",
    )
    parser.add_argument("--output-dir", default="outputs/reports/mfcc_visualization")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    audio_dir = Path(args.audio_dir)
    if not audio_dir.is_dir():
        parser.error(f"Audio directory does not exist: {audio_dir}")
    wav_files = sorted(
        path for path in audio_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not wav_files:
        parser.error(f"No WAV files found under {audio_dir}")

    selected = random.Random(args.seed).sample(wav_files, min(args.samples, len(wav_files)))
    output_dir = Path(args.output_dir)
    for path in selected:
        image_path = output_dir / f"{path.parent.name}_{path.stem}_mfcc.png"
        visualize(path, image_path)
        components = extract_components(path)
        feature_shape = (
            components["mfcc"].shape[0],
            components["mfcc"].shape[1]
            + components["delta"].shape[1]
            + components["delta_delta"].shape[1],
        )
        print(f"{path}: feature shape {feature_shape} -> {image_path}")


if __name__ == "__main__":
    main()
