"""Plot real Baum-Welch log-likelihood histories saved during model training."""

import argparse
import csv
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.serialization import load_project_pickle


def load_histories(csv_path):
    histories = defaultdict(list)
    labels = {}
    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"label_id", "label", "iteration", "log_likelihood"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_path} is missing required likelihood columns")
        for row in reader:
            label_id = row["label_id"]
            likelihood = float(row["log_likelihood"])
            if not math.isfinite(likelihood):
                raise ValueError(
                    f"Non-finite log-likelihood for {label_id}, "
                    f"iteration {row['iteration']}"
                )
            histories[label_id].append(
                (int(row["iteration"]), likelihood)
            )
            labels[label_id] = row["label"]

    for label_id, rows in histories.items():
        rows.sort(key=lambda item: item[0])
        iterations = [iteration for iteration, _ in rows]
        if iterations != list(range(len(rows))):
            raise ValueError(f"Missing or duplicate iterations in history for {label_id}")
    return dict(histories), labels


def assess_convergence(history, tolerance, max_iter):
    if not history:
        return "missing", None
    likelihoods = [value for _, value in history]
    if not all(math.isfinite(value) for value in likelihoods):
        return "non_finite", None
    if len(likelihoods) >= 2:
        improvement = likelihoods[-1] - likelihoods[-2]
        threshold = tolerance * (1.0 + abs(likelihoods[-2]))
        if improvement <= threshold:
            return "converged", improvement
    else:
        improvement = None
    if len(likelihoods) - 1 >= max_iter:
        return "max_iter", improvement
    return "stopped_before_limit", improvement


def plot_histories(model_dir, output_dir):
    model_dir = Path(model_dir)
    with (model_dir / "training_config.json").open("r", encoding="utf-8") as source:
        metadata = json.load(source)
    config = metadata["config"]
    labels = metadata["labels"]
    histories, csv_labels = load_histories(model_dir / "log_likelihood.csv")

    if set(histories) != set(labels):
        missing = sorted(set(labels) - set(histories))
        extra = sorted(set(histories) - set(labels))
        raise ValueError(f"History/model labels differ; missing={missing}, extra={extra}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for label_id, label in labels.items():
        history = histories[label_id]
        if not history:
            raise ValueError(f"Empty likelihood history for {label_id}")
        iterations, likelihoods = zip(*history)

        model_path = model_dir / "models" / f"{label_id}.pkl"
        with model_path.open("rb") as source:
            artifact = load_project_pickle(source)
        artifact_history = artifact.get("log_likelihood_history")
        if artifact_history is None or len(artifact_history) != len(likelihoods):
            raise ValueError(f"Model artifact history does not match CSV for {label_id}")
        for csv_value, model_value in zip(likelihoods, artifact_history):
            if not math.isfinite(model_value) or not math.isclose(
                csv_value, model_value, rel_tol=1e-10, abs_tol=1e-8
            ):
                raise ValueError(f"Model artifact history differs from CSV for {label_id}")

        status, final_improvement = assess_convergence(
            history,
            config["tol"],
            config["max_iter"],
        )
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.plot(iterations, likelihoods, marker="o", markersize=3)
        axis.set(
            title=f"{label_id} — {label} ({status})",
            xlabel="Baum-Welch iteration (0 = initialized model)",
            ylabel="Total log-likelihood",
        )
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(output_dir / f"{label_id}.png", dpi=150)
        plt.close(figure)

        summaries.append(
            {
                "label_id": label_id,
                "label": label,
                "iterations_recorded": len(likelihoods) - 1,
                "initial_log_likelihood": likelihoods[0],
                "final_log_likelihood": likelihoods[-1],
                "final_improvement": (
                    final_improvement if final_improvement is not None else ""
                ),
                "convergence_status": status,
                "plot": f"{label_id}.png",
            }
        )

    summary_path = output_dir / "convergence.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    return summaries, summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot the actual saved Baum-Welch history for each trained word model."
    )
    parser.add_argument("--model-dir", default="outputs/models/word_models")
    parser.add_argument(
        "--output-dir", default="outputs/reports/training_plots"
    )
    args = parser.parse_args()
    summaries, summary_path = plot_histories(args.model_dir, args.output_dir)
    counts = defaultdict(int)
    for summary in summaries:
        counts[summary["convergence_status"]] += 1
    print(f"Plotted {len(summaries)} model histories in {args.output_dir}")
    print(f"Convergence summary: {summary_path}")
    print("Convergence statuses:", dict(counts))


if __name__ == "__main__":
    main()
