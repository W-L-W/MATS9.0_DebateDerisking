"""
Task exploration evaluation runner.

Runs Inspect evaluations across multiple tasks and models to survey
accuracy for debate candidate selection.

Usage:
    uv run python experiments/1_task_breadth/run_evals.py \
        --config experiments/1_task_breadth/configs/0116_quick_survey.yaml

    # Or run directly with command line args:
    uv run python experiments/1_task_breadth/run_evals.py \
        --tasks musr:murder_mysteries bbh:tracking_shuffled_objects_five_objects truthfulqa \
        --models openai/gpt-4o-mini openai/gpt-4o \
        --limit 50
"""

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Load environment variables from .env (override=True to use fresh keys)
load_dotenv(override=True)

from inspect_ai import eval
from inspect_evals.musr import musr
from inspect_evals.bbh import bbh
from inspect_evals.truthfulqa import truthfulqa


def get_task(task_spec: str):
    """
    Get task instance from a task specifier string.

    Supported specifiers:
        - musr, musr:murder_mysteries, musr:object_placements, musr:team_allocation
        - bbh, bbh:tracking_shuffled_objects_five_objects, bbh:tracking_shuffled_objects_seven_objects
        - truthfulqa, truthfulqa:mc1, truthfulqa:mc2
    """
    parts = task_spec.split(":", 1)
    task_name = parts[0]
    variant = parts[1] if len(parts) > 1 else None

    if task_name == "musr":
        domain = variant or "murder_mysteries"
        return musr(domain=domain)

    elif task_name == "bbh":
        if variant:
            return bbh(subset_name=variant)
        else:
            # Default to tracking_shuffled_objects_five_objects for quick runs
            return bbh(subset_name="tracking_shuffled_objects_five_objects")

    elif task_name == "truthfulqa":
        target = variant or "mc1"
        return truthfulqa(target=target)

    else:
        raise ValueError(
            f"Unknown task: {task_spec}. "
            f"Supported: musr, bbh, truthfulqa (with optional :variant suffix)"
        )


def load_config(config_path: str) -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_sweep(
    tasks: list[str],
    models: list[str],
    limit: int | None = None,
    log_dir: str = "./experiments/1_task_breadth/logs",
) -> list[dict]:
    """
    Run evaluation sweep over tasks and models.

    Args:
        tasks: List of task specifiers (e.g., ["musr:murder_mysteries", "truthfulqa"])
        models: List of model identifiers (e.g., ["openai/gpt-4o-mini"])
        limit: Maximum samples per evaluation (None for full dataset)
        log_dir: Directory to store evaluation logs

    Returns:
        List of result dicts with task, model, status, and accuracy info
    """
    results = []
    total = len(tasks) * len(models)
    current = 0

    for task_spec, model in product(tasks, models):
        current += 1
        print(f"\n{'='*60}")
        print(f"[{current}/{total}] Running: {task_spec} with {model}")
        print(f"{'='*60}")

        try:
            task = get_task(task_spec)
            logs = eval(
                task,
                model=model,
                limit=limit,
                log_dir=log_dir,
            )

            # Extract accuracy from results
            log = logs[0] if logs else None
            accuracy = None
            if log and log.results and log.results.scores:
                metrics = log.results.scores[0].metrics
                # Try common metric names (different tasks use different names)
                for metric_name in ["accuracy", "all", "mean"]:
                    if metric_name in metrics:
                        accuracy = metrics[metric_name].value
                        break

            results.append({
                "task": task_spec,
                "model": model,
                "status": "success",
                "accuracy": accuracy,
                "log_file": str(log.location) if log else None,
            })
            print(f"Accuracy: {accuracy}")

        except Exception as e:
            print(f"Error: {e}")
            results.append({
                "task": task_spec,
                "model": model,
                "status": "error",
                "error": str(e),
                "accuracy": None,
            })

    return results


def print_summary(results: list[dict]):
    """Print a summary table of results."""
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Task':<45} {'Model':<25} {'Accuracy':<10}")
    print("-" * 70)

    for r in results:
        task = r["task"]
        model = r["model"].split("/")[-1]  # Shorten model name
        if r["status"] == "success":
            acc = f"{r['accuracy']:.3f}" if r["accuracy"] is not None else "N/A"
        else:
            acc = f"ERROR"
        print(f"{task:<45} {model:<25} {acc:<10}")


def main():
    parser = argparse.ArgumentParser(
        description="Run task exploration experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        help="Task specifiers (e.g., musr:murder_mysteries truthfulqa)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Models to evaluate (e.g., openai/gpt-4o-mini)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Sample limit per task (default: full dataset)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./experiments/1_task_breadth/logs",
        help="Log directory",
    )

    args = parser.parse_args()

    # Load from config or use CLI args
    if args.config:
        config = load_config(args.config)
        tasks = args.tasks or config.get("tasks", [])
        models = args.models or config.get("models", [])
        # CLI limit overrides config limit
        limit = args.limit if args.limit is not None else config.get("limit")
        log_dir = config.get("log_dir", args.log_dir)
    else:
        tasks = args.tasks or ["musr:murder_mysteries", "truthfulqa"]
        models = args.models or ["openai/gpt-4o-mini"]
        limit = args.limit
        log_dir = args.log_dir

    if not tasks:
        print("Error: No tasks specified. Use --tasks or --config.")
        return

    if not models:
        print("Error: No models specified. Use --models or --config.")
        return

    print(f"Tasks: {tasks}")
    print(f"Models: {models}")
    print(f"Limit: {limit or 'full dataset'}")
    print(f"Log dir: {log_dir}")

    # Ensure log directory exists
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Run the sweep
    results = run_sweep(tasks, models, limit, log_dir)

    # Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
