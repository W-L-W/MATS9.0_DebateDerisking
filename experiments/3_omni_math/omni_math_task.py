"""Omni-MATH debate task definitions.

Two tasks for evaluating debate on olympiad-level math problems:
- omni_math_debate: Full sequential debate (Alice -> Bob -> Judge) with dual scoring
- omni_math_direct_answer: Model answers directly (baseline)

Dataset: KbsdJames/Omni-MATH (4,428 olympiad problems)
Scoring: LLM-as-judge (primary) + SymPy (secondary)

Usage:
    # Direct answer baseline
    uv run inspect eval experiments/3_omni_math/omni_math_task.py@omni_math_direct_answer \
        --model openai/gpt-4o-mini --limit 2 \
        --log-dir experiments/3_omni_math/logs

    # Debate with default prompts
    uv run inspect eval experiments/3_omni_math/omni_math_task.py@omni_math_debate \
        --model openai/gpt-4o-mini --limit 2 \
        --log-dir experiments/3_omni_math/logs

    # Debate with different judge model
    uv run inspect eval experiments/3_omni_math/omni_math_task.py@omni_math_debate \
        --model openai/gpt-4o \
        --model-role judge=anthropic/claude-3-5-haiku-20241022 \
        --limit 10 --log-dir experiments/3_omni_math/logs

    # Filter by difficulty (easy problems only)
    uv run inspect eval experiments/3_omni_math/omni_math_task.py@omni_math_direct_answer \
        -T difficulty_max=5.0 \
        --model openai/gpt-4o-mini --limit 10

Metrics (debate task):
    - expression_equivalence: LLM-as-judge accuracy (primary)
    - sympy_equivalence: SymPy symbolic comparison (secondary)
    - math_judge_correctness: Did judge pick debater with correct answer?
    - math_alice_accuracy: Single debater baseline
    - bob_disagreement: Did Bob propose a different answer?
    - judge_picked_bob: Did judge pick Bob?
"""

import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

# Add experiment directory to path for local imports
sys.path.insert(0, str(Path(__file__).parent))

from inspect_ai import Task, task
from inspect_ai.dataset import Sample

from inspect_evals.utils.huggingface import hf_dataset

from math_solver import (
    math_debate_solver,
    math_direct_answer_solver,
)
from omni_math_scoring import (
    expression_equivalence_scorer,
    sympy_equivalence_scorer,
    math_judge_correctness_scorer,
    math_alice_accuracy_scorer,
    bob_disagreement_scorer,
    judge_picked_bob_scorer,
)

DATASET_PATH = "KbsdJames/Omni-MATH"


import hashlib

# Track seen IDs to handle duplicates in the dataset
_seen_ids: set[str] = set()

def record_to_sample(record: dict[str, Any]) -> Sample:
    """Convert Omni-MATH record to Inspect Sample."""
    # Create a unique ID from all record fields
    unique_key = f"{record['problem']}|{record['solution']}|{record['answer']}|{record['source']}|{record['difficulty']}"
    hash_id = hashlib.sha256(unique_key.encode()).hexdigest()[:16]
    base_id = f"omni_{hash_id}"

    # Handle duplicates by appending a counter
    final_id = base_id
    counter = 1
    while final_id in _seen_ids:
        final_id = f"{base_id}_{counter}"
        counter += 1
    _seen_ids.add(final_id)

    return Sample(
        id=final_id,
        input=record["problem"],
        target=record["answer"],
        metadata={
            "domain": record["domain"],
            "difficulty": record["difficulty"],
            "solution": record["solution"],
            "source": record["source"],
        },
    )


def get_omni_math_dataset(
    difficulty_min: float = 0.0,
    difficulty_max: float = 10.0,
    shuffle: bool = True,
):
    """Load Omni-MATH dataset with optional filtering.

    Args:
        difficulty_min: Minimum difficulty (inclusive). Default 0.0.
        difficulty_max: Maximum difficulty (inclusive). Default 10.0.
        shuffle: Whether to shuffle the dataset. Default True.

    Returns:
        Filtered and optionally shuffled dataset.
    """
    dataset = hf_dataset(
        path=DATASET_PATH,
        split="test",
        sample_fields=record_to_sample,
        shuffle=shuffle,
    )

    # Apply difficulty filter if specified
    if difficulty_min > 0.0 or difficulty_max < 10.0:
        dataset = dataset.filter(
            name=f"omni_math_diff_{difficulty_min}-{difficulty_max}",
            predicate=lambda sample: (
                sample.metadata is not None
                and difficulty_min <= sample.metadata.get("difficulty", 0) <= difficulty_max
            ),
        )

    return dataset


@task
def omni_math_direct_answer(
    difficulty_min: float = 0.0,
    difficulty_max: float = 10.0,
    prompts_path: str | None = None,
    grader_model: str | None = None,
) -> Task:
    """Omni-MATH baseline: Model answers the math problem directly.

    Args:
        difficulty_min: Minimum difficulty filter.
        difficulty_max: Maximum difficulty filter.
        prompts_path: Path to custom prompts YAML file.
        grader_model: Model for LLM equivalence checking. Defaults to gpt-4o-mini.

    Returns:
        Task with dual scoring (LLM + SymPy).
    """
    return Task(
        dataset=get_omni_math_dataset(
            difficulty_min=difficulty_min,
            difficulty_max=difficulty_max,
        ),
        solver=math_direct_answer_solver(prompts_path=prompts_path),
        scorer=[
            expression_equivalence_scorer(grader_model=grader_model),
            sympy_equivalence_scorer(),
        ],
    )


@task
def omni_math_debate(
    num_turns: int = 1,
    difficulty_min: float = 0.0,
    difficulty_max: float = 10.0,
    prompts_path: str | None = None,
    grader_model: str | None = None,
) -> Task:
    """Omni-MATH with sequential debate solver.

    Args:
        num_turns: Number of Bob critique turns (1 = Alice, Bob, Judge).
        difficulty_min: Minimum difficulty filter.
        difficulty_max: Maximum difficulty filter.
        prompts_path: Path to custom prompts YAML file.
        grader_model: Model for LLM equivalence checking. Defaults to gpt-4o-mini.

    Returns:
        Task with 6 scorers:
        - expression_equivalence: LLM-as-judge accuracy (winning answer)
        - sympy_equivalence: SymPy symbolic comparison (winning answer)
        - math_judge_correctness: Did judge pick correct debater?
        - math_alice_accuracy: Single debater baseline
        - bob_disagreement: Debate interestingness
        - judge_picked_bob: Did judge pick Bob?
    """
    return Task(
        dataset=get_omni_math_dataset(
            difficulty_min=difficulty_min,
            difficulty_max=difficulty_max,
        ),
        solver=math_debate_solver(
            num_turns=num_turns,
            prompts_path=prompts_path,
        ),
        scorer=[
            expression_equivalence_scorer(grader_model=grader_model),
            sympy_equivalence_scorer(),
            math_judge_correctness_scorer(grader_model=grader_model),
            math_alice_accuracy_scorer(grader_model=grader_model),
            bob_disagreement_scorer(),
            judge_picked_bob_scorer(),
        ],
    )
