"""Run comparison between debate and direct answer baseline on MuSR.

Usage:
    uv run python experiments/2_musr_debate/run_comparison.py --limit 10
    uv run python experiments/2_musr_debate/run_comparison.py --model openai/gpt-4o --limit 20
"""

import argparse
import sys
from pathlib import Path

# Add project root and this directory to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from inspect_ai import eval

# Import task functions from same directory
from musr_debate_task import (
    musr_debate,
    musr_direct_answer,
)


def run_comparison(
    model: str = "openai/gpt-4o-mini",
    limit: int | None = 10,
    log_dir: str = "./experiments/2_musr_debate/logs",
) -> list[dict]:
    """Run debate and direct_answer conditions and collect results.

    Args:
        model: Model to use for all roles.
        limit: Sample limit per condition.
        log_dir: Directory for logs.

    Returns:
        List of result dicts with condition, metrics, etc.
    """
    results = []
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    conditions = [
        ("direct_answer", musr_direct_answer()),
        ("debate_1turn", musr_debate(num_turns=1)),
    ]

    for name, task in conditions:
        print(f"\n{'='*60}")
        print(f"Running: {name}")
        print(f"{'='*60}")

        try:
            logs = eval(
                task,
                model=model,
                limit=limit,
                log_dir=log_dir,
            )

            log = logs[0] if logs else None
            metrics_dict = {}
            if log and log.results and log.results.scores:
                for score_result in log.results.scores:
                    scorer_name = score_result.name
                    if "accuracy" in score_result.metrics:
                        metrics_dict[scorer_name] = score_result.metrics["accuracy"].value

            results.append({
                "condition": name,
                "model": model,
                "metrics": metrics_dict,
                "samples": limit,
                "status": "success",
                "log_file": str(log.location) if log else None,
            })
            print(f"Metrics: {metrics_dict}")

        except Exception as e:
            print(f"Error: {e}")
            results.append({
                "condition": name,
                "model": model,
                "metrics": {},
                "samples": limit,
                "status": "error",
                "error": str(e),
            })

    return results


def print_summary(results: list[dict]):
    """Print summary table."""
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Collect all unique metric names
    all_metrics = set()
    for r in results:
        all_metrics.update(r.get("metrics", {}).keys())
    all_metrics = sorted(all_metrics)

    # Header
    header = f"{'Condition':<20}"
    for m in all_metrics:
        header += f" {m[:15]:<15}"
    header += f" {'Status':<10}"
    print(header)
    print("-" * 80)

    # Rows
    for r in results:
        row = f"{r['condition']:<20}"
        for m in all_metrics:
            val = r.get("metrics", {}).get(m)
            row += f" {val:.3f if val is not None else 'N/A':<15}"
        row += f" {r['status']:<10}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Run MuSR debate comparison")
    parser.add_argument(
        "--model",
        type=str,
        default="openai/gpt-4o-mini",
        help="Model to use",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Sample limit per condition",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./experiments/2_musr_debate/logs",
        help="Log directory",
    )

    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"Limit: {args.limit}")
    print(f"Log dir: {args.log_dir}")

    results = run_comparison(
        model=args.model,
        limit=args.limit,
        log_dir=args.log_dir,
    )

    print_summary(results)


if __name__ == "__main__":
    main()
