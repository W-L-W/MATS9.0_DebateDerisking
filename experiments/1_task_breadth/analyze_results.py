"""
Analyze results from task exploration experiments and generate plots.

Parses Inspect evaluation logs and generates visualizations comparing
model accuracy across tasks.

Usage:
    uv run python experiments/1_task_breadth/analyze_results.py \
        --log-dir ./experiments/1_task_breadth/logs \
        --output-dir experiments/1_task_breadth/results
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from inspect_ai.log import list_eval_logs, read_eval_log


def collect_results(log_dir: str) -> pd.DataFrame:
    """
    Collect results from all evaluation logs in directory.

    Args:
        log_dir: Directory containing .eval log files

    Returns:
        DataFrame with columns: task, model, accuracy, total_samples, log_file
    """
    logs = list_eval_logs(log_dir=log_dir, recursive=True)

    records = []
    for log_info in logs:
        try:
            log = read_eval_log(log_info, header_only=False)

            if log.status != "success" or log.results is None:
                print(f"Skipping {log_info.name}: status={log.status}")
                continue

            # Extract accuracy metric (different tasks use different metric names)
            accuracy = None
            if log.results.scores:
                metrics = log.results.scores[0].metrics
                for metric_name in ["accuracy", "all", "mean"]:
                    if metric_name in metrics:
                        accuracy = metrics[metric_name].value
                        break

            # Extract task name (clean up the full module path)
            task_name = log.eval.task
            if "/" in task_name:
                task_name = task_name.split("/")[-1]

            # Extract model name (keep provider prefix for clarity)
            model_name = log.eval.model

            records.append({
                "task": task_name,
                "model": model_name,
                "accuracy": accuracy,
                "total_samples": log.results.total_samples,
                "completed_samples": log.results.completed_samples,
                "log_file": log_info.name,
            })
        except Exception as e:
            print(f"Error reading {log_info.name}: {e}")

    return pd.DataFrame(records)


def plot_accuracy_by_task_model(df: pd.DataFrame, output_path: Path):
    """Create grouped bar chart of accuracy by task and model."""
    if df.empty:
        print("No data to plot")
        return

    # Shorten model names for display
    df = df.copy()
    df["model_short"] = df["model"].apply(lambda x: x.split("/")[-1])

    # Handle duplicates by keeping highest sample count (most complete run)
    df = df.sort_values("total_samples", ascending=False).drop_duplicates(
        subset=["task", "model_short"], keep="first"
    )

    # Pivot for grouped bar chart
    pivot = df.pivot(index="task", columns="model_short", values="accuracy")

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax, width=0.8, edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xlabel("Task", fontsize=12)
    ax.set_title("Accuracy by Task and Model", fontsize=14, fontweight="bold")
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_ylim(0, 1)

    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, rotation=0)

    # Add grid for readability
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_file = output_path / "accuracy_by_task_model.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_file}")


def plot_model_comparison(df: pd.DataFrame, output_path: Path):
    """Create bar chart comparing average accuracy across models."""
    if df.empty:
        return

    # Shorten model names
    df = df.copy()
    df["model_short"] = df["model"].apply(lambda x: x.split("/")[-1])

    model_avg = df.groupby("model_short")["accuracy"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(model_avg)), model_avg.values, color="steelblue", edgecolor="black")
    ax.set_xticks(range(len(model_avg)))
    ax.set_xticklabels(model_avg.index, rotation=45, ha="right")
    ax.set_ylabel("Average Accuracy", fontsize=12)
    ax.set_title("Average Accuracy by Model (across all tasks)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1)

    # Add value labels
    for bar, val in zip(bars, model_avg.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    output_file = output_path / "model_comparison.png"
    plt.savefig(output_file, dpi=150)
    plt.close()
    print(f"Saved: {output_file}")


def plot_task_comparison(df: pd.DataFrame, output_path: Path):
    """Create bar chart comparing average accuracy across tasks."""
    if df.empty:
        return

    task_avg = df.groupby("task")["accuracy"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(task_avg)), task_avg.values, color="coral", edgecolor="black")
    ax.set_xticks(range(len(task_avg)))
    ax.set_xticklabels(task_avg.index, rotation=45, ha="right")
    ax.set_ylabel("Average Accuracy", fontsize=12)
    ax.set_title("Average Accuracy by Task (across all models)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1)

    # Add value labels
    for bar, val in zip(bars, task_avg.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    output_file = output_path / "task_comparison.png"
    plt.savefig(output_file, dpi=150)
    plt.close()
    print(f"Saved: {output_file}")


def generate_summary_table(df: pd.DataFrame, output_path: Path):
    """Generate summary table as CSV and markdown."""
    if df.empty:
        return

    # CSV with all data
    csv_file = output_path / "results_summary.csv"
    df.to_csv(csv_file, index=False)
    print(f"Saved: {csv_file}")

    # Shorten model names for markdown
    df_display = df.copy()
    df_display["model"] = df_display["model"].apply(lambda x: x.split("/")[-1])

    # Handle duplicates by keeping highest sample count
    df_display = df_display.sort_values("total_samples", ascending=False).drop_duplicates(
        subset=["task", "model"], keep="first"
    )

    # Pivot table for markdown
    pivot = df_display.pivot(index="task", columns="model", values="accuracy")
    pivot = pivot.round(3)

    md_file = output_path / "results_summary.md"
    with open(md_file, "w") as f:
        f.write("# Task Exploration Results\n\n")
        f.write("## Accuracy by Task and Model\n\n")
        f.write(pivot.to_markdown())
        f.write("\n\n")

        # Add summary stats
        f.write("## Summary Statistics\n\n")
        f.write("### By Model\n\n")
        model_stats = df_display.groupby("model")["accuracy"].agg(["mean", "std", "min", "max"])
        model_stats = model_stats.round(3)
        f.write(model_stats.to_markdown())
        f.write("\n\n")

        f.write("### By Task\n\n")
        task_stats = df_display.groupby("task")["accuracy"].agg(["mean", "std", "min", "max"])
        task_stats = task_stats.round(3)
        f.write(task_stats.to_markdown())
        f.write("\n")

    print(f"Saved: {md_file}")


def main():
    parser = argparse.ArgumentParser(description="Analyze task exploration results")
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./experiments/1_task_breadth/logs",
        help="Directory containing evaluation logs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/1_task_breadth/results",
        help="Output directory for plots and summaries",
    )

    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plots_path = output_path / "plots"
    plots_path.mkdir(exist_ok=True)

    print(f"Collecting results from: {args.log_dir}")
    df = collect_results(args.log_dir)

    print(f"\nFound {len(df)} successful evaluations")
    if not df.empty:
        # Print summary table to console
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        display_df = df[["task", "model", "accuracy", "total_samples"]].copy()
        display_df["model"] = display_df["model"].apply(lambda x: x.split("/")[-1])
        print(display_df.to_string(index=False))

    print("\nGenerating plots...")
    plot_accuracy_by_task_model(df, plots_path)
    plot_model_comparison(df, plots_path)
    plot_task_comparison(df, plots_path)

    print("\nGenerating summary tables...")
    generate_summary_table(df, output_path)

    print("\nDone!")


if __name__ == "__main__":
    main()
