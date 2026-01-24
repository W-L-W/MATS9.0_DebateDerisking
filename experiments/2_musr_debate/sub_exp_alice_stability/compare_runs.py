#!/usr/bin/env python3
"""Compare per-question outcomes between two eval runs.

Usage:
    python compare_runs.py <log1> <log2>
"""

import sys
from pathlib import Path
from inspect_ai.log import read_eval_log_samples


def get_sample_correctness(log_file: str) -> dict[str, bool]:
    """Extract sample_id -> correct mapping from log file."""
    results = {}
    for sample in read_eval_log_samples(log_file):
        # For direct answer task, check the 'answer' scorer
        answer_score = sample.scores.get("answer")
        if answer_score:
            correct = answer_score.value == "C"
            results[sample.id] = correct
    return results


def compare_runs(log1: str, log2: str):
    """Compare per-question outcomes between two runs."""
    print(f"Log 1: {Path(log1).name}")
    print(f"Log 2: {Path(log2).name}")
    print()

    # Get correctness for each run
    results1 = get_sample_correctness(log1)
    results2 = get_sample_correctness(log2)

    # Find common samples
    common_ids = set(results1.keys()) & set(results2.keys())
    only_in_1 = set(results1.keys()) - set(results2.keys())
    only_in_2 = set(results2.keys()) - set(results1.keys())

    print(f"Samples in log 1: {len(results1)}")
    print(f"Samples in log 2: {len(results2)}")
    print(f"Common samples: {len(common_ids)}")

    if only_in_1:
        print(f"Only in log 1: {len(only_in_1)}")
    if only_in_2:
        print(f"Only in log 2: {len(only_in_2)}")
    print()

    if not common_ids:
        print("ERROR: No common samples found. Are these from different seeds?")
        return

    # Compare outcomes
    agreements = []
    disagreements = []

    for sample_id in sorted(common_ids):
        r1 = results1[sample_id]
        r2 = results2[sample_id]
        if r1 == r2:
            agreements.append((sample_id, r1))
        else:
            disagreements.append((sample_id, r1, r2))

    # Compute accuracies
    acc1 = sum(results1[sid] for sid in common_ids) / len(common_ids)
    acc2 = sum(results2[sid] for sid in common_ids) / len(common_ids)

    print("=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Run 1 accuracy (on common): {acc1:.1%}")
    print(f"Run 2 accuracy (on common): {acc2:.1%}")
    print()
    print(f"Agreement rate: {len(agreements)}/{len(common_ids)} ({len(agreements)/len(common_ids):.1%})")
    print(f"Disagreements: {len(disagreements)}")
    print()

    if disagreements:
        print("Disagreeing samples:")
        print("-" * 50)
        for sample_id, r1, r2 in disagreements:
            r1_str = "correct" if r1 else "wrong"
            r2_str = "correct" if r2 else "wrong"
            print(f"  {sample_id}: run1={r1_str}, run2={r2_str}")
    else:
        print("No disagreements - Alice is perfectly stable on these questions!")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python compare_runs.py <log1> <log2>")
        sys.exit(1)

    compare_runs(sys.argv[1], sys.argv[2])
