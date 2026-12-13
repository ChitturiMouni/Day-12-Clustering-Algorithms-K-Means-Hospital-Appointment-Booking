"""Command-line entry point."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .data import generate_sample_data, validate_data
from .model import fit_best_model, save_silhouette_plot


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")
    return config


def run(config):
    output = Path(config.get("output_dir", "outputs"))
    output.mkdir(parents=True, exist_ok=True)
    data = generate_sample_data(
        int(config.get("n_samples", 600)),
        int(config.get("random_state", 42))
    )
    validate_data(data)
    clustered, scores, best_k, _, _ = fit_best_model(
        data, int(config.get("max_clusters", 8)),
        int(config.get("random_state", 42))
    )
    csv_path = output / config.get("cluster_filename", "clustered_patients.csv")
    plot_path = output / config.get("plot_filename", "silhouette_scores.png")
    clustered.to_csv(csv_path, index=False)
    save_silhouette_plot(scores, plot_path)
    summary = clustered.groupby("cluster").agg(
        patients=("patient_id", "count"),
        mean_appointments=("appointments", "mean"),
        mean_no_show_rate=("no_show_rate", "mean"),
        mean_wait_minutes=("avg_wait_minutes", "mean")
    ).round(2)
    print(f"Completed: {len(data)} synthetic patient profiles; selected k={best_k}.")
    print(f"Silhouette scores: {scores}")
    print(summary.to_string())
    print(f"Saved: {csv_path} and {plot_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Hospital appointment K-Means segmentation")
    parser.add_argument("--config", default="config.json", help="Path to JSON configuration")
    parser.add_argument("--input", help="Optional patient feature CSV instead of synthetic data")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.input:
            data = pd.read_csv(args.input)
            validate_data(data)
            output = Path(config.get("output_dir", "outputs"))
            output.mkdir(parents=True, exist_ok=True)
            clustered, scores, best_k, _, _ = fit_best_model(
                data, int(config.get("max_clusters", 8)),
                int(config.get("random_state", 42))
            )
            clustered.to_csv(output / config.get("cluster_filename", "clustered_patients.csv"), index=False)
            save_silhouette_plot(scores, output / config.get("plot_filename", "silhouette_scores.png"))
            print(f"Completed {len(data)} records; selected k={best_k}; scores={scores}")
            return 0
        return run(config)
    except (ValueError, OSError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        parser.error(str(exc))
