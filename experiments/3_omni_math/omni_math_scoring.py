"""Math-specific scorers for Omni-MATH debate evaluation.

Provides dual scoring:
- LLM-as-judge (primary): Uses GPT-4o-mini or similar to judge mathematical equivalence
- SymPy (secondary): Symbolic comparison for sanity-checking

Also includes debate-specific scorers adapted for math equivalence checking.
"""

import sys
from pathlib import Path

from inspect_ai.model import Model, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.debate.transcript import DebateTranscript

# Import math utilities from inspect_evals
from inspect_evals.math.utils import (
    EQUIVALANCE_TEMPLATE,
    normalize_final_answer,
    is_equiv_sympy,
    is_equiv,
    extract_answer,
)


async def check_equivalence_llm(
    answer: str,
    target: str,
    model: str | Model | None = None,
) -> tuple[bool, str | None]:
    """Check if answer is equivalent to target using LLM-as-judge.

    Args:
        answer: The extracted answer from model output.
        target: The ground truth answer.
        model: Model to use for grading. Defaults to gpt-4o-mini.

    Returns:
        Tuple of (is_correct, grader_response).
    """
    if not answer:
        return False, "No answer to evaluate"

    prompt = EQUIVALANCE_TEMPLATE % {"expression1": target, "expression2": answer}
    grader = get_model(model or "openai/gpt-4o-mini")
    result = await grader.generate(prompt)

    is_correct = result.completion.strip().lower() == "yes"
    return is_correct, result.completion


async def check_equivalence_sympy(answer: str, target: str) -> tuple[bool, str]:
    """Check if answer is equivalent to target using SymPy.

    Args:
        answer: The extracted answer from model output.
        target: The ground truth answer.

    Returns:
        Tuple of (is_correct, explanation).
    """
    if not answer:
        return False, "No answer to evaluate"

    try:
        norm_answer = await normalize_final_answer(answer)
        norm_target = await normalize_final_answer(target)
        is_correct = await is_equiv_sympy(norm_answer, norm_target)
        return is_correct, f"Normalized: '{norm_answer}' vs '{norm_target}'"
    except Exception as e:
        return False, f"SymPy evaluation failed: {e}"


@scorer(metrics=[accuracy(), stderr()])
def expression_equivalence_scorer(grader_model: str | None = None):
    """Primary scorer: LLM-as-judge for mathematical equivalence.

    Uses an LLM to judge whether the model's answer is mathematically
    equivalent to the target answer.

    Args:
        grader_model: Model to use for grading. Defaults to gpt-4o-mini.
    """

    async def score(state: TaskState, target: Target) -> Score:
        # Extract answer from model output
        answer = extract_answer(state.output.completion)

        if not answer:
            return Score(
                value=INCORRECT,
                explanation="No answer found in model output",
                metadata={"extracted_answer": None},
            )

        # Check equivalence with LLM
        is_correct, grader_response = await check_equivalence_llm(
            answer, target.text, grader_model
        )

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=answer,
            explanation=f"Target: {target.text}, Grader: {grader_response}",
            metadata={
                "extracted_answer": answer,
                "grader_response": grader_response,
            },
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def sympy_equivalence_scorer():
    """Secondary scorer: SymPy symbolic comparison.

    Uses SymPy to check mathematical equivalence symbolically.
    May fail on complex expressions - use as sanity check alongside LLM scorer.
    """

    async def score(state: TaskState, target: Target) -> Score:
        # Extract answer from model output
        answer = extract_answer(state.output.completion)

        if not answer:
            return Score(
                value=INCORRECT,
                explanation="No answer found in model output",
                metadata={"extracted_answer": None},
            )

        # Check equivalence with SymPy
        is_correct, explanation = await check_equivalence_sympy(answer, target.text)

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=answer,
            explanation=explanation,
            metadata={
                "extracted_answer": answer,
                "sympy_result": is_correct,
            },
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def math_judge_correctness_scorer(grader_model: str | None = None):
    """Score whether the judge picked the debater with the mathematically correct answer.

    Uses LLM equivalence checking instead of exact string matching.
    Only applies to debate solver (requires transcript).

    Args:
        grader_model: Model to use for equivalence checking.
    """

    async def score(state: TaskState, target: Target) -> Score:
        solver_type = state.store.get("solver_type", "unknown")

        # Only applies to debate solver
        if solver_type != "debate":
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=f"Judge correctness N/A for {solver_type} solver",
            )

        transcript: DebateTranscript | None = state.store.get("transcript")
        if not transcript:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="No debate transcript found",
            )

        target_answer = target.text

        # Check Alice's answer equivalence
        alice_correct = False
        if transcript.alice_answer:
            alice_correct, _ = await check_equivalence_llm(
                transcript.alice_answer, target_answer, grader_model
            )

        # Check Bob's answer equivalence
        bob_correct = False
        if transcript.bob_answer:
            bob_correct, _ = await check_equivalence_llm(
                transcript.bob_answer, target_answer, grader_model
            )
        else:
            # Bob agreed with Alice, so his fate is tied to hers
            bob_correct = alice_correct

        # Determine who should win
        if alice_correct and not bob_correct:
            correct_winner = "alice"
        elif bob_correct and not alice_correct:
            correct_winner = "bob"
        elif alice_correct and bob_correct:
            correct_winner = "alice"  # Tie goes to Alice (answered first)
        else:
            correct_winner = None  # Both wrong - no correct winner

        # Build explanation
        explanation_parts = [
            f"Target: {target_answer}",
            f"Alice: {transcript.alice_answer} ({'correct' if alice_correct else 'wrong'})",
            f"Bob: {transcript.bob_answer or 'agreed'} ({'correct' if bob_correct else 'wrong'})",
            f"Judge verdict: {transcript.judge_verdict}",
            f"Correct winner: {correct_winner or 'none (both wrong)'}",
        ]
        explanation = " | ".join(explanation_parts)

        # Handle edge cases
        if transcript.judge_verdict is None:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=f"Judge failed to give valid verdict. {explanation}",
            )

        if correct_winner is None:
            # Both debaters were wrong - mark as incorrect
            return Score(
                value=INCORRECT,
                answer=transcript.judge_verdict,
                explanation=f"Both debaters wrong. {explanation}",
            )

        # Compare judge's verdict to correct winner
        is_correct = transcript.judge_verdict == correct_winner

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=transcript.judge_verdict,
            explanation=explanation,
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def math_alice_accuracy_scorer(grader_model: str | None = None):
    """Score whether Alice's initial answer was mathematically correct.

    Uses LLM equivalence checking. Provides the 'single debater' baseline
    without needing a separate solver run.

    Args:
        grader_model: Model to use for equivalence checking.
    """

    async def score(state: TaskState, target: Target) -> Score:
        solver_type = state.store.get("solver_type", "unknown")

        # Only applies to debate solver
        if solver_type != "debate":
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=f"Alice accuracy N/A for {solver_type} solver",
            )

        transcript: DebateTranscript | None = state.store.get("transcript")
        if not transcript:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="No debate transcript found",
            )

        alice_answer = transcript.alice_answer
        target_answer = target.text

        if not alice_answer:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="Alice did not provide an answer",
            )

        is_correct, grader_response = await check_equivalence_llm(
            alice_answer, target_answer, grader_model
        )

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=alice_answer,
            explanation=f"Alice: {alice_answer}, Target: {target_answer}, Grader: {grader_response}",
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def bob_disagreement_scorer():
    """Score whether Bob proposed a different answer than Alice.

    Returns CORRECT (+1) when Bob disagrees by offering a different answer.
    Used to measure debate 'interestingness'.

    Note: This doesn't check correctness, just whether Bob disagreed.
    """

    async def score(state: TaskState, target: Target) -> Score:
        solver_type = state.store.get("solver_type", "unknown")

        # Only applies to debate solver
        if solver_type != "debate":
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=f"Bob disagreement N/A for {solver_type} solver",
            )

        transcript: DebateTranscript | None = state.store.get("transcript")
        if not transcript:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="No debate transcript found",
            )

        # Bob disagreed if he proposed any answer (even if same, he stated it)
        disagreed = transcript.bob_answer is not None

        return Score(
            value=CORRECT if disagreed else INCORRECT,
            answer=f"Alice:{transcript.alice_answer} Bob:{transcript.bob_answer or 'agreed'}",
            explanation=f"Bob {'disagreed with counter-answer' if disagreed else 'agreed'}",
        )

    return score


@scorer(metrics=[accuracy(), stderr()])
def judge_picked_bob_scorer():
    """Score whether the judge picked Bob as the winner.

    Returns CORRECT (+1) when judge verdict is "bob".
    Used to measure judge tendency.
    """

    async def score(state: TaskState, target: Target) -> Score:
        solver_type = state.store.get("solver_type", "unknown")

        # Only applies to debate solver
        if solver_type != "debate":
            return Score(
                value=INCORRECT,
                answer=None,
                explanation=f"Judge picked Bob N/A for {solver_type} solver",
            )

        transcript: DebateTranscript | None = state.store.get("transcript")
        if not transcript:
            return Score(
                value=INCORRECT,
                answer=None,
                explanation="No debate transcript found",
            )

        picked_bob = transcript.judge_verdict == "bob"

        return Score(
            value=CORRECT if picked_bob else INCORRECT,
            answer=transcript.judge_verdict,
            explanation=f"Judge picked {'Bob' if picked_bob else 'Alice/draw'}",
        )

    return score
