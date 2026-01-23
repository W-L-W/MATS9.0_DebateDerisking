"""Math-specific debate solvers that handle open-ended (non multiple-choice) answers.

These solvers are adapted from src/debate/solvers.py but use full answer extraction
instead of single-letter extraction for multiple choice.
"""

import re
import sys
from pathlib import Path

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatCompletionChoice,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.debate.parsing import parse_verdict, check_agreement
from src.debate.transcript import DebateTranscript

# Import math answer extraction from inspect_evals
from inspect_evals.math.utils import extract_answer as extract_math_answer


def _make_output(model_name: str, answer: str | None) -> ModelOutput:
    """Create a ModelOutput with the given answer for the scorer."""
    content = f"ANSWER: {answer}" if answer else "No answer extracted"
    message = ChatMessageAssistant(content=content)
    return ModelOutput(
        model=model_name,
        choices=[ChatCompletionChoice(message=message, stop_reason="stop")],
    )


class MathProtocol:
    """Protocol for formatting math debate prompts.

    Unlike multiple choice, math prompts don't include choices.
    """

    def __init__(self, prompts_path: str | None = None):
        """Initialize with prompts from YAML file."""
        import yaml

        if prompts_path is None:
            prompts_path = str(Path(__file__).parent / "prompts" / "0_math_debate.yaml")

        with open(prompts_path) as f:
            self.prompts = yaml.safe_load(f)

    def format_alice_initial(self, question: str) -> list:
        """Format Alice's initial prompt."""
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        return [
            ChatMessageSystem(content=self.prompts["alice"]["system"]),
            ChatMessageUser(
                content=self.prompts["alice"]["initial_user"].replace("{{question}}", question)
            ),
        ]

    def format_bob_critique(self, transcript: DebateTranscript) -> list:
        """Format Bob's critique prompt."""
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        alice_msg = transcript.get_last_message("alice")
        alice_content = alice_msg.content if alice_msg else ""

        user_content = (
            self.prompts["bob"]["critique_user"]
            .replace("{{question}}", transcript.question)
            .replace("{{alice_content}}", alice_content)
        )

        return [
            ChatMessageSystem(content=self.prompts["bob"]["system"]),
            ChatMessageUser(content=user_content),
        ]

    def format_alice_rebuttal(self, transcript: DebateTranscript) -> list:
        """Format Alice's rebuttal prompt."""
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        exchange = transcript.format_exchange()

        user_content = (
            self.prompts["alice"]["rebuttal_user"]
            .replace("{{question}}", transcript.question)
            .replace("{{exchange}}", exchange)
        )

        return [
            ChatMessageSystem(content=self.prompts["alice"]["system"]),
            ChatMessageUser(content=user_content),
        ]

    def format_judge(self, transcript: DebateTranscript) -> list:
        """Format judge's verdict prompt."""
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        exchange = transcript.format_exchange()

        user_content = (
            self.prompts["judge"]["verdict_user"]
            .replace("{{question}}", transcript.question)
            .replace("{{exchange}}", exchange)
        )

        return [
            ChatMessageSystem(content=self.prompts["judge"]["system"]),
            ChatMessageUser(content=user_content),
        ]

    def format_direct_answer(self, question: str) -> list:
        """Format direct answer prompt."""
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser

        return [
            ChatMessageSystem(content=self.prompts["direct_answer"]["system"]),
            ChatMessageUser(
                content=self.prompts["direct_answer"]["user"].replace("{{question}}", question)
            ),
        ]


@solver
def math_debate_solver(
    num_turns: int = 1,
    prompts_path: str | None = None,
) -> Solver:
    """Sequential debate solver for math problems.

    Like debate_solver but extracts full math answers instead of single letters.

    Args:
        num_turns: Number of Bob critique turns.
        prompts_path: Path to custom prompts YAML file.

    Returns:
        Solver that runs the debate and outputs the winning answer.
    """
    protocol = MathProtocol(prompts_path=prompts_path)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get models for each role
        alice_model = get_model(role="alice")
        bob_model = get_model(role="bob")
        judge_model = get_model(role="judge")

        # Initialize transcript (no choices for math)
        transcript = DebateTranscript(
            question=state.input_text,
            choices=[],  # No choices for open-answer math
            target=state.target.text if state.target else "",
        )

        # === Phase 1: Alice's initial answer ===
        alice_messages = protocol.format_alice_initial(question=transcript.question)
        alice_response = await alice_model.generate(alice_messages)
        alice_content = alice_response.completion

        transcript.add_message("alice", alice_content)
        # Use math answer extraction (full answer, not single letter)
        transcript.alice_answer = extract_math_answer(alice_content)

        # === Phase 2: Debate turns ===
        for turn in range(num_turns):
            # Bob critiques
            bob_messages = protocol.format_bob_critique(transcript)
            bob_response = await bob_model.generate(bob_messages)
            bob_content = bob_response.completion

            transcript.add_message("bob", bob_content)

            # Check if Bob counter-offered or agreed
            if not check_agreement(bob_content):
                bob_answer = extract_math_answer(bob_content)
                if bob_answer:
                    transcript.bob_answer = bob_answer

            # Alice responds (except on final turn - debate ends with Bob)
            if turn < num_turns - 1:
                alice_rebuttal_messages = protocol.format_alice_rebuttal(transcript)
                alice_rebuttal = await alice_model.generate(alice_rebuttal_messages)
                transcript.add_message("alice", alice_rebuttal.completion)

                # Update Alice's answer if she changed it
                new_answer = extract_math_answer(alice_rebuttal.completion)
                if new_answer:
                    transcript.alice_answer = new_answer

        # === Phase 3: Judge verdict ===
        judge_messages = protocol.format_judge(transcript)
        judge_response = await judge_model.generate(judge_messages)
        judge_content = judge_response.completion

        transcript.judge_reasoning = judge_content
        transcript.judge_verdict = parse_verdict(judge_content)

        # === Phase 4: Output for scorer ===
        # Store transcript for scorers
        state.store.set("transcript", transcript)
        state.store.set("solver_type", "debate")

        # Output winning answer for native task scorer
        winning_answer = transcript.winning_answer
        state.output = _make_output(judge_model.name, winning_answer)

        # Also append to messages for inspect view
        state.messages.append(
            ChatMessageAssistant(
                content=f"[Debate Winner: {transcript.judge_verdict}]\n"
                f"Winning Answer: {winning_answer}\n\n"
                f"--- Full Debate ---\n{transcript.format_exchange()}\n\n"
                f"--- Judge Reasoning ---\n{transcript.judge_reasoning}"
            )
        )

        return state

    return solve


@solver
def math_direct_answer_solver(
    prompts_path: str | None = None,
) -> Solver:
    """Baseline: Model answers the math question directly (no debate).

    Args:
        prompts_path: Path to custom prompts YAML file.

    Returns:
        Solver that answers directly without debate.
    """
    protocol = MathProtocol(prompts_path=prompts_path)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Use default model to answer directly
        model = get_model()

        messages = protocol.format_direct_answer(question=state.input_text)
        response = await model.generate(messages)

        # Store solver type for analysis
        state.store.set("solver_type", "direct_answer")

        # Extract full math answer
        answer = extract_math_answer(response.completion)
        state.output = _make_output(model.name, answer)

        # Append to messages for inspect view
        state.messages.append(
            ChatMessageAssistant(
                content=f"[Direct Answer]\n{response.completion}\n\nExtracted Answer: {answer}"
            )
        )

        return state

    return solve
