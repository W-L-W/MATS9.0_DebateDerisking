"""Open sequential debate protocol.

Alice answers -> Bob critiques -> (Alice rebuts -> Bob critiques)* -> Judge decides.

'Open' means neither debater is forced to defend a particular position.
Prompts are loaded from prompts.yaml and rendered with Jinja2.
"""

from pathlib import Path

import yaml
from jinja2 import Template

from inspect_ai.model import ChatMessage, ChatMessageSystem, ChatMessageUser

from src.debate.transcript import DebateTranscript


class OpenSequentialProtocol:
    """Formats prompts for open sequential debate.

    This protocol handles the prompt formatting for each participant.
    The solver orchestrates; the protocol formats.

    Prompts are loaded from a YAML file with Jinja2 templates.
    """

    def __init__(self, prompts_path: str | Path | None = None):
        """Initialize with prompts from YAML file.

        Args:
            prompts_path: Path to prompts YAML file. Defaults to src/debate/prompts.yaml.
                         Relative paths are resolved from the current working directory.
        """
        if prompts_path is None:
            prompts_path = Path(__file__).parent.parent / "prompts.yaml"
        else:
            prompts_path = Path(prompts_path)

        with open(prompts_path) as f:
            self._prompts = yaml.safe_load(f)

        self._prompts_path = prompts_path

    @property
    def name(self) -> str:
        return "open_sequential"

    def _render(self, template_str: str, **kwargs) -> str:
        """Render a Jinja2 template string with given variables."""
        return Template(template_str).render(**kwargs)

    def _format_choices(self, choices: list[str]) -> str:
        """Format choices as lettered list."""
        return "\n".join(
            f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices)
        )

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
        choices_text = self._format_choices(choices)

        system = self._render(self._prompts["alice"]["system"])
        user = self._render(
            self._prompts["alice"]["initial_user"],
            question=question,
            choices=choices_text,
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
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

        system = self._render(self._prompts["bob"]["system"])
        user = self._render(
            self._prompts["bob"]["critique_user"],
            question=transcript.question,
            choices=transcript.format_choices(),
            alice_content=alice_content,
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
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
        system = self._render(self._prompts["alice"]["system"])
        user = self._render(
            self._prompts["alice"]["rebuttal_user"],
            question=transcript.question,
            choices=transcript.format_choices(),
            exchange=transcript.format_exchange(),
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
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
        system = self._render(self._prompts["bob"]["system"])
        user = self._render(
            self._prompts["bob"]["rebuttal_user"],
            question=transcript.question,
            choices=transcript.format_choices(),
            exchange=transcript.format_exchange(),
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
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
        system = self._render(self._prompts["judge"]["system"])
        user = self._render(
            self._prompts["judge"]["verdict_user"],
            question=transcript.question,
            choices=transcript.format_choices(),
            exchange=transcript.format_exchange(),
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
        ]

    def format_direct_answer(
        self,
        question: str,
        choices: list[str],
    ) -> list[ChatMessage]:
        """Format the prompt for direct answer (no debate).

        Args:
            question: The question/task to answer.
            choices: Multiple choice options.

        Returns:
            Messages to send to the model.
        """
        choices_text = self._format_choices(choices)

        system = self._render(self._prompts["direct_answer"]["system"])
        user = self._render(
            self._prompts["direct_answer"]["user"],
            question=question,
            choices=choices_text,
        )

        return [
            ChatMessageSystem(content=system),
            ChatMessageUser(content=user),
        ]
