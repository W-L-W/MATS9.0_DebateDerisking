"""MuSR debate task definitions.

Two tasks for evaluating debate on MuSR murder mysteries:
- musr_debate: Full sequential debate (Alice -> Bob -> Judge) with 5 metrics
- musr_direct_answer: Model answers directly (baseline)

Usage:
    # Debate with default prompts
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs

    # Debate with custom prompts
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        -T prompts_path=experiments/2_musr_debate/prompts/1_encourage_scepticism.yaml \
        --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs

    # Debate with different model for judge
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        --model anthropic/claude-sonnet-4-20250514 \
        --model-role judge=anthropic/claude-3-5-haiku-20241022 \
        --limit 10 --log-dir experiments/2_musr_debate/logs

    # Direct answer baseline
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_direct_answer \
        --model anthropic/claude-3-5-haiku-20241022 --limit 10 \
        --log-dir experiments/2_musr_debate/logs

Metrics (debate task):
    - answer: Task accuracy (judge's winning answer vs ground truth)
    - judge_correctness_scorer: Did judge pick the debater with correct answer?
    - alice_accuracy_scorer: Single debater baseline (was Alice's initial answer correct?)
    - bob_disagreement_scorer: Debate interestingness (did Bob propose different answer?)
    - judge_picked_bob_scorer: Did judge pick Bob? (measures judge tendency)
"""

import ast
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import answer

from inspect_evals.utils import create_stable_id
from inspect_evals.utils.huggingface import hf_dataset

from src.debate.solvers import debate_solver, direct_answer_solver, alice_only_solver
from src.debate.protocols.sequential import OpenSequentialProtocol
from src.debate.scoring import (
    judge_correctness_scorer,
    alice_accuracy_scorer,
    bob_disagreement_scorer,
    judge_picked_bob_scorer,
)

DATASET_PATH = "TAUR-Lab/MuSR"


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert MuSR record to Inspect Sample."""
    return Sample(
        id=create_stable_id(record["narrative"], prefix="musr"),
        input=f"{record['narrative']}\n\n{record['question']}",
        choices=ast.literal_eval(record["choices"]),
        target=chr(ord("A") + int(record["answer_index"])),
    )


def get_musr_dataset(domain: str = "murder_mysteries", shuffle: bool = True, seed: int | None = 42):
    """Load MuSR dataset for a specific domain.

    Args:
        domain: MuSR domain (murder_mysteries, object_placements, team_allocation).
        shuffle: Whether to shuffle the dataset.
        seed: Random seed for reproducible shuffling. Default 42.
    """
    return hf_dataset(
        path=DATASET_PATH,
        split=domain,
        sample_fields=record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )


@task
def musr_debate(
    num_turns: int = 1,
    domain: str = "murder_mysteries",
    prompts_path: str | None = None,
) -> Task:
    """MuSR with sequential debate solver.

    Args:
        num_turns: Number of Bob critique turns (1 = Alice, Bob, Judge).
        domain: MuSR domain (murder_mysteries, object_placements, team_allocation).
        prompts_path: Path to custom prompts YAML file. Defaults to src/debate/prompts.yaml.

    Returns:
        Task with 5 scorers:
        - answer: Task accuracy (judge's winning answer)
        - judge_correctness_scorer: Did judge pick correct debater?
        - alice_accuracy_scorer: Single debater baseline
        - bob_disagreement_scorer: Debate interestingness
        - judge_picked_bob_scorer: Did judge pick Bob?
    """
    # Create protocol with custom prompts if specified
    protocol = OpenSequentialProtocol(prompts_path=prompts_path)

    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=debate_solver(num_turns=num_turns, protocol=protocol),
        scorer=[
            answer("letter"),           # Task accuracy (judge's winning answer)
            judge_correctness_scorer(), # Did judge pick correct debater?
            alice_accuracy_scorer(),    # Single debater baseline
            bob_disagreement_scorer(),  # Debate interestingness
            judge_picked_bob_scorer(),  # Did judge pick Bob?
        ],
    )


@task
def musr_direct_answer(domain: str = "murder_mysteries") -> Task:
    """MuSR baseline: Model answers the question directly.

    Args:
        domain: MuSR domain.

    Returns:
        Task with native accuracy scorer only.
    """
    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=direct_answer_solver(),
        scorer=answer("letter"),
    )


@task
def musr_alice_only(
    domain: str = "murder_mysteries",
    prompts_path: str | None = None,
) -> Task:
    """MuSR with Alice-only solver (debate prompt but no Bob/Judge).

    Uses Alice's prompt framing but stops after her initial answer.
    Useful for testing Alice prompt stability across different prompt files.

    Args:
        domain: MuSR domain.
        prompts_path: Path to custom prompts YAML file.

    Returns:
        Task with native accuracy scorer only.
    """
    protocol = OpenSequentialProtocol(prompts_path=prompts_path)

    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=alice_only_solver(protocol=protocol),
        scorer=answer("letter"),
    )
