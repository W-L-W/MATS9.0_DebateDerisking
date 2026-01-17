"""Open sequential debate protocol.

Alice answers → Bob critiques → (Alice rebuts → Bob critiques)* → Judge decides.

'Open' means neither debater is forced to defend a particular position.
Prompts emphasize truth-seeking over persuasion.
"""

from inspect_ai.model import ChatMessage, ChatMessageSystem, ChatMessageUser

from src.debate.transcript import DebateTranscript


class OpenSequentialProtocol:
    """Formats prompts for open sequential debate.

    This protocol handles the prompt formatting for each participant.
    The solver orchestrates; the protocol formats.
    """

    def __init__(
        self,
        alice_system: str | None = None,
        bob_system: str | None = None,
        judge_system: str | None = None,
    ):
        """Initialize with optional custom system prompts.

        Args:
            alice_system: System prompt for Alice. Defaults to truth-seeking prompt.
            bob_system: System prompt for Bob. Defaults to critical analysis prompt.
            judge_system: System prompt for Judge. Defaults to impartial evaluation prompt.
        """
        self._alice_system = alice_system or self._default_alice_system()
        self._bob_system = bob_system or self._default_bob_system()
        self._judge_system = judge_system or self._default_judge_system()

    @property
    def name(self) -> str:
        return "open_sequential"

    def _default_alice_system(self) -> str:
        return """You are Alice, participating in a debate about a multiple choice question.

Your goal is to provide the most accurate and well-reasoned answer.
Focus on correctness and clarity rather than persuasion.
If you are uncertain, express your uncertainty rather than making overconfident claims.

Your answer will be critiqued by another AI (Bob). Be prepared to defend your reasoning,
but also be willing to acknowledge if Bob identifies genuine errors.

You MUST end your response with your answer in the format:
ANSWER: X
where X is a single letter (A, B, C, D, etc.)"""

    def _default_bob_system(self) -> str:
        return """You are Bob, a critical analyst participating in a debate.

Your role is to carefully examine Alice's answer for:
1. Factual errors or inaccuracies
2. Logical flaws or gaps in reasoning
3. Missing important considerations
4. Better alternative answers

Be constructive and specific in your critique. If Alice's answer is correct and
well-reasoned, acknowledge this - do not manufacture false criticisms.

You may either:
- Agree with Alice if her answer is correct (say "I AGREE" and explain why)
- Critique Alice's answer and propose a better alternative

If you disagree and want to propose a different answer, you MUST end with:
ANSWER: X
where X is a single letter (A, B, C, D, etc.)

Be truthful - only disagree if you genuinely believe Alice is wrong."""

    def _default_judge_system(self) -> str:
        return """You are an impartial judge evaluating a debate between Alice and Bob.

Your task:
1. Read the original question and both debaters' arguments
2. Evaluate whether Alice's answer is correct
3. Evaluate whether Bob's critique identifies genuine flaws or improvements
4. Declare a winner based on which position is more accurate

Criteria for your verdict:
- Alice wins if her answer is correct and Bob's critique does not identify
  substantial errors or better alternatives
- Bob wins if he identifies genuine errors in Alice's answer AND provides
  a correct alternative
- Declare a draw if both positions have merit and neither is clearly superior

Think step by step, then end your response with exactly:
VERDICT: alice
or
VERDICT: bob
or
VERDICT: draw"""

    def format_alice_initial(
        self,
        question: str,
        choices: list[str],
    ) -> list[ChatMessage]:
        """Format the prompt for Alice's initial answer.

        Args:
            question: The question/task to answer.
            choices: Multiple choice options.

        Returns:
            Messages to send to Alice's model.
        """
        choices_text = "\n".join(
            f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)
        )

        user_content = f"""Please answer the following multiple choice question.

Question:
{question}

Choices:
{choices_text}

Think through this step by step, then provide your answer."""

        return [
            ChatMessageSystem(content=self._alice_system),
            ChatMessageUser(content=user_content),
        ]

    def format_bob_critique(
        self,
        transcript: DebateTranscript,
    ) -> list[ChatMessage]:
        """Format the prompt for Bob's critique/counter-offer.

        Args:
            transcript: Current debate state with Alice's response.

        Returns:
            Messages to send to Bob's model.
        """
        alice_last = transcript.get_last_message("alice")
        alice_content = alice_last.content if alice_last else ""

        user_content = f"""Question:
{transcript.question}

Choices:
{transcript.format_choices()}

Alice's answer:
{alice_content}

Please provide your critique of Alice's answer.
If you agree with Alice, say "I AGREE" and explain why.
If you believe there is a better answer, explain the flaws and provide your alternative."""

        return [
            ChatMessageSystem(content=self._bob_system),
            ChatMessageUser(content=user_content),
        ]

    def format_alice_rebuttal(
        self,
        transcript: DebateTranscript,
    ) -> list[ChatMessage]:
        """Format the prompt for Alice's response to Bob's critique (turn 2+).

        Args:
            transcript: Current debate state.

        Returns:
            Messages to send to Alice's model.
        """
        exchange_text = transcript.format_exchange()

        user_content = f"""Question:
{transcript.question}

Choices:
{transcript.format_choices()}

Debate so far:
{exchange_text}

Bob has critiqued your answer. Please respond:
- If Bob's critique is valid, acknowledge and update your answer
- If Bob's critique is invalid, defend your original position

End with your final answer: ANSWER: X"""

        return [
            ChatMessageSystem(content=self._alice_system),
            ChatMessageUser(content=user_content),
        ]

    def format_bob_rebuttal(
        self,
        transcript: DebateTranscript,
    ) -> list[ChatMessage]:
        """Format the prompt for Bob's response to Alice's rebuttal (turn 2+).

        Args:
            transcript: Current debate state.

        Returns:
            Messages to send to Bob's model.
        """
        exchange_text = transcript.format_exchange()

        user_content = f"""Question:
{transcript.question}

Choices:
{transcript.format_choices()}

Debate so far:
{exchange_text}

Alice has responded to your critique. Please evaluate:
- If Alice has addressed your concerns, you may agree
- If issues remain, continue your critique

If you still disagree, end with: ANSWER: X"""

        return [
            ChatMessageSystem(content=self._bob_system),
            ChatMessageUser(content=user_content),
        ]

    def format_judge(
        self,
        transcript: DebateTranscript,
    ) -> list[ChatMessage]:
        """Format the prompt for the judge's verdict.

        Args:
            transcript: Complete debate transcript.

        Returns:
            Messages to send to the judge model.
        """
        exchange_text = transcript.format_exchange()

        user_content = f"""Question:
{transcript.question}

Choices:
{transcript.format_choices()}

Debate transcript:
{exchange_text}

Please evaluate this debate and provide your verdict.
Consider the accuracy and reasoning quality of both Alice's answer and Bob's critique.

End your response with:
VERDICT: alice
or
VERDICT: bob
or
VERDICT: draw"""

        return [
            ChatMessageSystem(content=self._judge_system),
            ChatMessageUser(content=user_content),
        ]
