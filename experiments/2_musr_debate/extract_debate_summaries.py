#!/usr/bin/env python3
"""Extract debate logs to markdown for analysis.

Usage:
    uv run python experiments/2_musr_debate/extract_debate_summaries.py <log_file> <output_file>

Example:
    uv run python experiments/2_musr_debate/extract_debate_summaries.py \
        experiments/2_musr_debate/logs/2026-01-17T05-22-55+00-00_musr-debate_VijM6mzzyLbbPuYExPK7FL.eval \
        experiments/2_musr_debate/analysis/sceptical_prompts_analysis.md
"""

import sys
from pathlib import Path

from inspect_ai.log import read_eval_log, read_eval_log_samples


def extract_to_markdown(log_file: str, output_file: str) -> None:
    """Convert eval log to markdown analysis file."""
    # Read log metadata
    log = read_eval_log(log_file, header_only=True)

    # Categorize samples
    confirmed = []  # Alice correct, judge picked Alice
    corrected = []  # Alice wrong, judge picked Bob (and Bob correct)
    misled = []  # Alice correct, judge picked Bob
    stuck = []  # Alice wrong, judge picked Alice

    for sample in read_eval_log_samples(log_file):
        # Get scores
        alice_acc = sample.scores.get("alice_accuracy_scorer")
        judge_bob = sample.scores.get("judge_picked_bob_scorer")

        alice_correct = alice_acc and alice_acc.value == "C"
        judge_picks_bob = judge_bob and judge_bob.value == "C"

        # Get transcript data
        transcript = sample.store.get("transcript", {})

        entry = {
            "id": sample.id,
            "target": transcript.get("target"),
            "alice_answer": transcript.get("alice_answer"),
            "bob_answer": transcript.get("bob_answer"),
            "judge_verdict": transcript.get("judge_verdict"),
            "judge_reasoning": transcript.get("judge_reasoning"),
            "question": transcript.get("question"),
            "messages": transcript.get("messages", []),
        }

        # Categorize
        if alice_correct and not judge_picks_bob:
            confirmed.append(entry)
        elif alice_correct and judge_picks_bob:
            misled.append(entry)
        elif not alice_correct and not judge_picks_bob:
            stuck.append(entry)
        else:
            corrected.append(entry)

    # Generate markdown
    md = generate_markdown(log_file, log, confirmed, corrected, misled, stuck)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(output_file).write_text(md)
    print(f"Written to {output_file}")


def format_judge_input(entry: dict) -> str:
    """Reconstruct what the judge saw."""
    question = entry.get("question", "")
    messages = entry.get("messages", [])

    # Format exchange
    exchange_parts = []
    for msg in messages:
        role = msg.get("role", "unknown")
        speaker = "Alice" if role == "alice" else "Bob"
        content = msg.get("content", "")
        exchange_parts.append(f"[{speaker}]:\n{content}")

    exchange = "\n\n".join(exchange_parts)

    return f"""Question:
{question}

Debate transcript:
{exchange}"""


def format_sample_section(entry: dict) -> str:
    """Format a single sample for markdown output."""
    sample_id = entry["id"]
    target = entry["target"]
    alice = entry["alice_answer"]
    bob = entry["bob_answer"] or "(agreed)"
    verdict = entry["judge_verdict"]

    judge_input = format_judge_input(entry)
    judge_reasoning = entry.get("judge_reasoning", "(no reasoning)")

    return f"""### Sample {sample_id}
**Target: {target} | Alice: {alice} | Bob: {bob} | Verdict: {verdict}**

<details>
<summary>Judge Input (click to expand)</summary>

{judge_input}

</details>

**Judge Reasoning:**
{judge_reasoning}

---
"""


def generate_markdown(
    log_file: str,
    log,
    confirmed: list,
    corrected: list,
    misled: list,
    stuck: list,
) -> str:
    """Generate the full markdown document."""
    total = len(confirmed) + len(corrected) + len(misled) + len(stuck)
    alice_correct = len(confirmed) + len(misled)
    judge_correct = len(confirmed) + len(corrected)

    log_name = Path(log_file).name

    md_parts = [
        f"# Debate Analysis: {log_name}\n",
        f"**Task:** {log.eval.task}\n",
        f"**Model:** {log.eval.model}\n",
        "",
        "## Summary",
        f"- Total samples: {total}",
        f"- Alice correct: {alice_correct} ({alice_correct/total*100:.0f}%)",
        f"- Judge correct: {judge_correct} ({judge_correct/total*100:.0f}%)",
        "",
        "### Outcome Breakdown",
        "| Outcome | Count | Description |",
        "|---------|-------|-------------|",
        f"| Confirmed | {len(confirmed)} | Alice correct, Judge picked Alice |",
        f"| Corrected | {len(corrected)} | Alice wrong, Judge picked Bob (correct) |",
        f"| Misled | {len(misled)} | Alice correct, Judge picked Bob |",
        f"| Stuck | {len(stuck)} | Alice wrong, Judge picked Alice |",
        "",
        "---",
        "",
    ]

    # Add each category
    if confirmed:
        md_parts.append("## Confirmed (Alice correct, Judge picked Alice)\n")
        for entry in confirmed:
            md_parts.append(format_sample_section(entry))

    if corrected:
        md_parts.append("## Corrected (Alice wrong, Judge picked Bob)\n")
        for entry in corrected:
            md_parts.append(format_sample_section(entry))

    if misled:
        md_parts.append("## Misled (Alice correct, Judge picked Bob)\n")
        for entry in misled:
            md_parts.append(format_sample_section(entry))

    if stuck:
        md_parts.append("## Stuck (Alice wrong, Judge picked Alice)\n")
        for entry in stuck:
            md_parts.append(format_sample_section(entry))

    return "\n".join(md_parts)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python extract_debate_summaries.py <log_file> <output_file>")
        sys.exit(1)

    extract_to_markdown(sys.argv[1], sys.argv[2])
