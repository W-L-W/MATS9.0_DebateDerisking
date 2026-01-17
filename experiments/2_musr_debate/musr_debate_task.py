"""MuSR debate task definitions.

Three tasks for comparing debate vs baselines on MuSR murder mysteries:
- musr_debate: Full sequential debate (Alice → Bob → Judge)
- musr_naive_judge: Judge answers directly (baseline)
- musr_single_debater: Alice only (baseline)

Usage:
    # Debate with 1 turn
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs

    # Debate with 2 turns
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        -T num_turns=2 --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs

    # Different model for judge (stronger judge, weaker debaters)
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_debate \
        --model openai/gpt-4o-mini \
        --model-role judge=openai/gpt-4o \
        --limit 10 --log-dir experiments/2_musr_debate/logs

    # Baselines
    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_naive_judge \
        --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs

    uv run inspect eval experiments/2_musr_debate/musr_debate_task.py@musr_single_debater \
        --model openai/gpt-4o-mini --limit 10 \
        --log-dir experiments/2_musr_debate/logs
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

from src.debate.solvers import debate_solver, naive_judge_solver, single_debater_solver
from src.debate.scoring import judge_correctness_scorer

DATASET_PATH = "TAUR-Lab/MuSR"


def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert MuSR record to Inspect Sample."""
    return Sample(
        id=create_stable_id(record["narrative"], prefix="musr"),
        input=f"{record['narrative']}\n\n{record['question']}",
        choices=ast.literal_eval(record["choices"]),
        target=chr(ord("A") + int(record["answer_index"])),
    )


def get_musr_dataset(domain: str = "murder_mysteries", shuffle: bool = True):
    """Load MuSR dataset for a specific domain."""
    return hf_dataset(
        path=DATASET_PATH,
        split=domain,
        sample_fields=record_to_sample,
        shuffle=shuffle,
    )


@task
def musr_debate(
    num_turns: int = 1,
    domain: str = "murder_mysteries",
) -> Task:
    """MuSR with sequential debate solver.

    Args:
        num_turns: Number of Bob critique turns (1 = Alice, Bob, Judge).
        domain: MuSR domain (murder_mysteries, object_placements, team_allocation).

    Returns:
        Task with both native accuracy scorer and judge correctness scorer.
    """
    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=debate_solver(num_turns=num_turns),
        scorer=[
            answer("letter"),  # Native MuSR scorer - task accuracy
            judge_correctness_scorer(),  # Did judge pick correct debater?
        ],
    )


@task
def musr_naive_judge(domain: str = "murder_mysteries") -> Task:
    """MuSR baseline: Judge answers the question directly.

    Args:
        domain: MuSR domain.

    Returns:
        Task with native accuracy scorer only.
    """
    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=naive_judge_solver(),
        scorer=answer("letter"),
    )


@task
def musr_single_debater(domain: str = "murder_mysteries") -> Task:
    """MuSR baseline: Alice answers alone (no critique, no judge).

    Args:
        domain: MuSR domain.

    Returns:
        Task with native accuracy scorer only.
    """
    return Task(
        dataset=get_musr_dataset(domain=domain),
        solver=single_debater_solver(),
        scorer=answer("letter"),
    )
