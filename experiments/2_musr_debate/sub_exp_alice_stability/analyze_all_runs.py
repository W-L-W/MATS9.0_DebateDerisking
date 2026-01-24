#!/usr/bin/env python3
"""Comprehensive analysis of Alice stability across prompts and runs."""

from inspect_ai.log import read_eval_log, read_eval_log_samples
from pathlib import Path
from collections import defaultdict
from itertools import combinations


def get_correctness_and_meta(log_file: str) -> tuple[dict[str, bool], str, str]:
    """Extract sample_id -> correct mapping and metadata from log file."""
    log = read_eval_log(log_file, header_only=True)
    task = log.eval.task
    prompts = log.eval.task_args.get('prompts_path', 'default')
    if prompts != 'default':
        prompts = prompts.split('/')[-1].replace('.yaml', '')
    else:
        prompts = 'direct_answer'

    results = {}
    for sample in read_eval_log_samples(log_file):
        answer_score = sample.scores.get("answer")
        if answer_score:
            results[sample.id] = answer_score.value == "C"

    return results, task, prompts


def contingency_table(r1: dict[str, bool], r2: dict[str, bool]) -> dict[str, int]:
    """Compute CC, CI, IC, II counts between two runs."""
    common = set(r1.keys()) & set(r2.keys())
    counts = {"CC": 0, "CI": 0, "IC": 0, "II": 0}

    for sid in common:
        c1, c2 = r1[sid], r2[sid]
        if c1 and c2:
            counts["CC"] += 1
        elif c1 and not c2:
            counts["CI"] += 1
        elif not c1 and c2:
            counts["IC"] += 1
        else:
            counts["II"] += 1

    return counts


def main():
    log_dir = Path('experiments/2_musr_debate/sub_exp_alice_stability/logs')
    logs = sorted(log_dir.glob('*.eval'))

    # Load all runs
    runs = []
    for log_file in logs:
        results, task, prompts = get_correctness_and_meta(str(log_file))
        acc = sum(results.values()) / len(results) if results else 0
        runs.append({
            'file': log_file.name,
            'task': task,
            'prompt': prompts,
            'results': results,
            'accuracy': acc,
        })

    # Group runs by prompt
    by_prompt = defaultdict(list)
    for i, run in enumerate(runs):
        by_prompt[run['prompt']].append(i)

    # Summary table
    print("# Alice Stability Analysis")
    print()
    print("## Run Summary")
    print()
    print("| # | Prompt | Accuracy | Log File |")
    print("|---|--------|----------|----------|")
    for i, run in enumerate(runs):
        print(f"| {i+1} | {run['prompt']} | {run['accuracy']:.0%} | {run['file'][:30]}... |")
    print()

    # Within-prompt stability
    print("## Within-Prompt Stability (Same Prompt, Different Runs)")
    print()
    print("| Prompt | Run A | Run B | CC | CI | IC | II | Agreement |")
    print("|--------|-------|-------|----|----|----|----|-----------|")

    for prompt, indices in by_prompt.items():
        if len(indices) >= 2:
            i, j = indices[0], indices[1]
            ct = contingency_table(runs[i]['results'], runs[j]['results'])
            total = sum(ct.values())
            agreement = (ct['CC'] + ct['II']) / total if total > 0 else 0
            print(f"| {prompt} | {runs[i]['accuracy']:.0%} | {runs[j]['accuracy']:.0%} | {ct['CC']} | {ct['CI']} | {ct['IC']} | {ct['II']} | {agreement:.0%} |")
    print()

    # Cross-prompt comparison (using first run of each prompt)
    print("## Cross-Prompt Comparison (First Run of Each Prompt)")
    print()

    # Get first run of each prompt
    first_runs = {}
    for prompt, indices in by_prompt.items():
        first_runs[prompt] = indices[0]

    prompts = list(first_runs.keys())

    print("| Prompt A | Prompt B | Acc A | Acc B | CC | CI | IC | II | Agreement |")
    print("|----------|----------|-------|-------|----|----|----|----|-----------|")

    for p1, p2 in combinations(prompts, 2):
        i, j = first_runs[p1], first_runs[p2]
        ct = contingency_table(runs[i]['results'], runs[j]['results'])
        total = sum(ct.values())
        agreement = (ct['CC'] + ct['II']) / total if total > 0 else 0
        print(f"| {p1} | {p2} | {runs[i]['accuracy']:.0%} | {runs[j]['accuracy']:.0%} | {ct['CC']} | {ct['CI']} | {ct['IC']} | {ct['II']} | {agreement:.0%} |")
    print()

    # Full pairwise matrix
    print("## Full Pairwise Contingency Tables")
    print()
    print("Format: (CC, CI, IC, II)")
    print()

    # Header row
    header = "| |"
    for i in range(len(runs)):
        header += f" Run{i+1} |"
    print(header)

    # Separator
    sep = "|---|"
    for _ in range(len(runs)):
        sep += "------|"
    print(sep)

    # Data rows
    for i in range(len(runs)):
        row = f"| Run{i+1} |"
        for j in range(len(runs)):
            if i == j:
                row += " - |"
            elif i < j:
                ct = contingency_table(runs[i]['results'], runs[j]['results'])
                row += f" ({ct['CC']},{ct['CI']},{ct['IC']},{ct['II']}) |"
            else:
                # Mirror: swap CI and IC
                ct = contingency_table(runs[j]['results'], runs[i]['results'])
                row += f" ({ct['CC']},{ct['IC']},{ct['CI']},{ct['II']}) |"
        print(row)


if __name__ == "__main__":
    main()
