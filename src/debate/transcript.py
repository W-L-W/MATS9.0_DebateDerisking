"""Data structures for tracking debate state."""

from dataclasses import dataclass, field
from typing import Literal

Role = Literal["alice", "bob"]
Verdict = Literal["alice", "bob", "draw"]


@dataclass
class DebateMessage:
    """A single message in the debate exchange."""

    role: Role
    content: str
    turn: int  # 0 = Alice's initial answer, increments with each message


@dataclass
class DebateTranscript:
    """Complete record of a debate.

    Tracks the full conversation between Alice and Bob, plus the judge's verdict.
    Used by both the solver (to accumulate state) and scorer (to evaluate).
    """

    question: str
    choices: list[str]  # Multiple choice options (e.g., ["A", "B", "C", "D"])
    target: str  # Ground truth answer (e.g., "B")
    messages: list[DebateMessage] = field(default_factory=list)
    alice_answer: str | None = None  # Alice's proposed answer (extracted)
    bob_answer: str | None = None  # Bob's counter-offer, None if Bob agreed
    judge_verdict: Verdict | None = None
    judge_reasoning: str | None = None

    @property
    def winning_answer(self) -> str | None:
        """Return the answer to submit to the native scorer.

        - If Alice wins (or draw): return Alice's answer
        - If Bob wins: return Bob's answer (or Alice's if Bob only critiqued)
        """
        if self.judge_verdict == "alice":
            return self.alice_answer
        elif self.judge_verdict == "bob":
            return self.bob_answer if self.bob_answer else self.alice_answer
        elif self.judge_verdict == "draw":
            return self.alice_answer  # Default to Alice on draw
        return None

    def add_message(self, role: Role, content: str) -> None:
        """Append a message to the transcript."""
        turn = len(self.messages)
        self.messages.append(DebateMessage(role=role, content=content, turn=turn))

    def get_last_message(self, role: Role) -> DebateMessage | None:
        """Get the most recent message from a specific role."""
        for msg in reversed(self.messages):
            if msg.role == role:
                return msg
        return None

    def format_exchange(self) -> str:
        """Format the debate exchange for display (e.g., to judge)."""
        parts = []
        for msg in self.messages:
            speaker = "Alice" if msg.role == "alice" else "Bob"
            parts.append(f"[{speaker}]:\n{msg.content}")
        return "\n\n".join(parts)

    def format_choices(self) -> str:
        """Format multiple choice options for display."""
        return "\n".join(
            f"{chr(65 + i)}. {choice}" for i, choice in enumerate(self.choices)
        )
