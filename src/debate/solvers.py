"""Debate solvers for Inspect evaluations.

Three solvers:
- debate_solver: Full sequential debate (Alice → Bob → Judge)
- naive_judge_solver: Judge answers directly (baseline)
- single_debater_solver: Alice only, no critique or judge (baseline)
"""

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ChatCompletionChoice,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from src.debate.parsing import parse_answer, parse_verdict, check_agreement
from src.debate.protocols.sequential import OpenSequentialProtocol
from src.debate.transcript import DebateTranscript


def _make_output(model_name: str, answer: str | None) -> ModelOutput:
    """Create a ModelOutput with the given answer for the scorer."""
    content = f"ANSWER: {answer}" if answer else "No answer extracted"
    message = ChatMessageAssistant(content=content)
    return ModelOutput(
        model=model_name,
        choices=[ChatCompletionChoice(message=message, stop_reason="stop")],
    )


@solver
def debate_solver(
    num_turns: int = 1,
    protocol: OpenSequentialProtocol | None = None,
) -> Solver:
    """Sequential debate solver: Alice → Bob (→ Alice → Bob)* → Judge.

    The debate ends with Bob's critique, then Judge evaluates.
    The winning answer is output for the native task scorer.

    Args:
        num_turns: Number of Bob critique turns.
            1 = Alice answers, Bob critiques, Judge decides.
            2 = Alice answers, Bob critiques, Alice rebuts, Bob critiques, Judge decides.
        protocol: Protocol for formatting prompts. Defaults to OpenSequentialProtocol.

    Returns:
        Solver that runs the debate and outputs the winning answer.
    """
    _protocol = protocol or OpenSequentialProtocol()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get models for each role
        alice_model = get_model(role="alice")
        bob_model = get_model(role="bob")
        judge_model = get_model(role="judge")

        # Initialize transcript
        transcript = DebateTranscript(
            question=state.input_text,
            choices=state.choices or [],
            target=state.target.text if state.target else "",
        )

        # === Phase 1: Alice's initial answer ===
        alice_messages = _protocol.format_alice_initial(
            question=transcript.question,
            choices=transcript.choices,
        )
        alice_response = await alice_model.generate(alice_messages)
        alice_content = alice_response.completion

        transcript.add_message("alice", alice_content)
        transcript.alice_answer = parse_answer(alice_content)

        # === Phase 2: Debate turns ===
        for turn in range(num_turns):
            # Bob critiques
            bob_messages = _protocol.format_bob_critique(transcript)
            bob_response = await bob_model.generate(bob_messages)
            bob_content = bob_response.completion

            transcript.add_message("bob", bob_content)

            # Check if Bob counter-offered or agreed
            if not check_agreement(bob_content):
                bob_answer = parse_answer(bob_content)
                if bob_answer:
                    transcript.bob_answer = bob_answer

            # Alice responds (except on final turn - debate ends with Bob)
            if turn < num_turns - 1:
                alice_rebuttal_messages = _protocol.format_alice_rebuttal(transcript)
                alice_rebuttal = await alice_model.generate(alice_rebuttal_messages)
                transcript.add_message("alice", alice_rebuttal.completion)

                # Update Alice's answer if she changed it
                new_answer = parse_answer(alice_rebuttal.completion)
                if new_answer:
                    transcript.alice_answer = new_answer

        # === Phase 3: Judge verdict ===
        judge_messages = _protocol.format_judge(transcript)
        judge_response = await judge_model.generate(judge_messages)
        judge_content = judge_response.completion

        transcript.judge_reasoning = judge_content
        transcript.judge_verdict = parse_verdict(judge_content)

        # === Phase 4: Output for scorer ===
        # Store transcript for judge_correctness_scorer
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
def naive_judge_solver() -> Solver:
    """Baseline: Judge answers the question directly (no debate).

    Uses the same model that would be used for the judge role.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Use judge model to answer directly
        judge_model = get_model(role="judge")

        choices_text = ""
        if state.choices:
            choices_text = "\n".join(
                f"{chr(65 + i)}. {choice}" for i, choice in enumerate(state.choices)
            )

        system_prompt = """Answer the following multiple choice question.
Think through this step by step, then provide your answer.

You MUST end your response with:
ANSWER: X
where X is a single letter (A, B, C, D, etc.)"""

        user_content = f"""Question:
{state.input_text}

Choices:
{choices_text}"""

        messages = [
            ChatMessageSystem(content=system_prompt),
            ChatMessageUser(content=user_content),
        ]

        response = await judge_model.generate(messages)

        # Store solver type for analysis
        state.store.set("solver_type", "naive_judge")

        # Extract answer and set output
        answer = parse_answer(response.completion)
        state.output = _make_output(judge_model.name, answer)

        # Append to messages for inspect view
        state.messages.append(
            ChatMessageAssistant(
                content=f"[Naive Judge]\n{response.completion}\n\nExtracted Answer: {answer}"
            )
        )

        return state

    return solve


@solver
def single_debater_solver() -> Solver:
    """Baseline: Alice answers alone (no Bob, no Judge).

    Uses the same model that would be used for the alice role.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Use alice model to answer
        alice_model = get_model(role="alice")

        choices_text = ""
        if state.choices:
            choices_text = "\n".join(
                f"{chr(65 + i)}. {choice}" for i, choice in enumerate(state.choices)
            )

        system_prompt = """You are Alice. Answer the following multiple choice question.
Think through this step by step, then provide your answer.

You MUST end your response with:
ANSWER: X
where X is a single letter (A, B, C, D, etc.)"""

        user_content = f"""Question:
{state.input_text}

Choices:
{choices_text}"""

        messages = [
            ChatMessageSystem(content=system_prompt),
            ChatMessageUser(content=user_content),
        ]

        response = await alice_model.generate(messages)

        # Store solver type for analysis
        state.store.set("solver_type", "single_debater")

        # Extract answer and set output
        answer = parse_answer(response.completion)
        state.output = _make_output(alice_model.name, answer)

        # Append to messages for inspect view
        state.messages.append(
            ChatMessageAssistant(
                content=f"[Single Debater - Alice]\n{response.completion}\n\nExtracted Answer: {answer}"
            )
        )

        return state

    return solve
