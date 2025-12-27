import argparse
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = [
    {"model": "logreg", "search_method": "grid"},
    {"model": "logreg", "search_method": "random"},
    {"model": "rf", "search_method": "grid"},
    {"model": "gb", "search_method": "grid"},
    {"model": "gb", "search_method": "random"},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multiple MLflow experiments.")
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--output-dir", default="reports/experiments")
    parser.add_argument(
        "--tracking-uri",
        default="mlruns",
        help="MLflow tracking URI.",
    )
    parser.add_argument(
        "--experiment-name",
        default="credit_default_experiments",
        help="MLflow experiment name.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, exp in enumerate(EXPERIMENTS, start=1):
        model_out = output_dir / f"model_{idx}_{exp['model']}.pkl"
        metrics_out = output_dir / f"metrics_{idx}_{exp['model']}.json"
        roc_plot = output_dir / f"roc_{idx}_{exp['model']}.png"

        cmd = [
            sys.executable,
            "-m",
            "src.models.train",
            "--train-path",
            args.train_path,
            "--test-path",
            args.test_path,
            "--model",
            exp["model"],
            "--search-method",
            exp["search_method"],
            "--model-out",
            str(model_out),
            "--metrics-out",
            str(metrics_out),
            "--roc-plot",
            str(roc_plot),
            "--tracking-uri",
            args.tracking_uri,
            "--experiment-name",
            args.experiment_name,
        ]

        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
