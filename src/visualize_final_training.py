"""Plot Baum-Welch histories from the final full-training model artifacts."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.final_training import DEFAULT_FINAL_MODEL_DIR, load_final_models


def _read_likelihood_csv(path, labels):
    histories = defaultdict(list)
    with Path(path).open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"label_id", "label", "iteration", "log_likelihood"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} is missing required likelihood columns")
        for row in reader:
            label_id = row["label_id"]
            if label_id not in labels or row["label"] != labels[label_id]:
                raise ValueError(f"Unknown label in final likelihood CSV: {label_id}")
            iteration = int(row["iteration"])
            likelihood = float(row["log_likelihood"])
            if not math.isfinite(likelihood):
                raise FloatingPointError(
                    f"Non-finite likelihood for {label_id}, iteration {iteration}"
                )
            histories[label_id].append((iteration, likelihood))

    if set(histories) != set(labels):
        raise ValueError("Final likelihood CSV does not contain every word model")
    for label_id, rows in histories.items():
        rows.sort(key=lambda item: item[0])
        if [iteration for iteration, _ in rows] != list(range(len(rows))):
            raise ValueError(f"Missing or duplicate likelihood iteration for {label_id}")
    return dict(histories)


def _convergence_status(history, tolerance, max_iter):
    if len(history) >= 2:
        improvement = history[-1] - history[-2]
        threshold = tolerance * (1.0 + abs(history[-2]))
        if improvement <= threshold:
            return "converged", improvement
    else:
        improvement = None
    if len(history) - 1 >= max_iter:
        return "max_iter", improvement
    return "stopped_before_limit", improvement


def plot_final_histories(
    model_dir=DEFAULT_FINAL_MODEL_DIR,
    output_dir="outputs/reports/final_training_plots",
    expected_model_count=52,
):
    """Validate persisted model histories and create one PNG per final word model."""
    models, labels, config = load_final_models(
        model_dir, expected_model_count=expected_model_count
    )
    csv_histories = _read_likelihood_csv(
        Path(model_dir) / "log_likelihood.csv", labels
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summaries = []

    for label_id, label in labels.items():
        history = [float(value) for value in models[label_id].monitor_.history]
        csv_values = [value for _, value in csv_histories[label_id]]
        if not history or not all(math.isfinite(value) for value in history):
            raise FloatingPointError(f"Invalid model likelihood history for {label_id}")
        if len(history) != len(csv_values) or any(
            not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8)
            for actual, expected in zip(history, csv_values)
        ):
            raise ValueError(
                f"Final model likelihood history does not match CSV for {label_id}"
            )

        status, improvement = _convergence_status(
            history,
            config["tol"],
            config["max_iter"],
        )
        iterations = list(range(len(history)))
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.plot(iterations, history, marker="o", markersize=3)
        axis.set(
            title=f"{label_id} — {label} (final model; {status})",
            xlabel="Baum-Welch iteration (0 = initialized model)",
            ylabel="Total log-likelihood",
        )
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(destination / f"{label_id}.png", dpi=150)
        plt.close(figure)

        summaries.append(
            {
                "label_id": label_id,
                "label": label,
                "nStates": config["nStates"],
                "nMixes": config["nMixes"],
                "iterations_recorded": len(history) - 1,
                "initial_log_likelihood": history[0],
                "final_log_likelihood": history[-1],
                "final_improvement": improvement if improvement is not None else "",
                "convergence_status": status,
                "plot": f"{label_id}.png",
            }
        )

    summary_path = destination / "convergence.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    return summaries, summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot real Baum-Welch histories from the final word models."
    )
    parser.add_argument("--model-dir", default=DEFAULT_FINAL_MODEL_DIR)
    parser.add_argument(
        "--output-dir",
        default="outputs/reports/final_training_plots",
    )
    args = parser.parse_args()
    summaries, summary_path = plot_final_histories(
        args.model_dir, args.output_dir
    )
    statuses = defaultdict(int)
    for summary in summaries:
        statuses[summary["convergence_status"]] += 1
    print(f"Plotted {len(summaries)} final model histories in {args.output_dir}")
    print(f"Convergence summary: {summary_path}")
    print("Convergence statuses:", dict(statuses))


if __name__ == "__main__":
    main()
