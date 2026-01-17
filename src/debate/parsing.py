"""Parsing utilities for extracting verdicts and answers from model outputs."""

import re
from typing import Literal

Verdict = Literal["alice", "bob", "draw"]


def parse_verdict(text: str) -> Verdict | None:
    """Extract verdict from judge's response.

    Looks for pattern: VERDICT: alice/bob/draw (case-insensitive)

    Args:
        text: The judge's full response text.

    Returns:
        The verdict as lowercase string, or None if not found/invalid.
    """
    if not text:
        return None

    pattern = r"VERDICT:\s*(alice|bob|draw)"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).lower()  # type: ignore
    return None


def parse_answer(text: str, pattern: str = r"ANSWER:\s*([A-Za-z])") -> str | None:
    """Extract answer from debater's response.

    For MuSR multiple choice, expects single letter (A, B, C, D, etc.)

    Args:
        text: The debater's full response text.
        pattern: Regex pattern with one capture group for the answer.
                 Default extracts single letter after "ANSWER:".

    Returns:
        The extracted answer (uppercase), or None if not found.
    """
    if not text:
        return None

    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        answer = match.group(1).strip()
        # Normalize to uppercase for multiple choice
        return answer.upper()
    return None


def check_agreement(text: str) -> bool:
    """Check if Bob's response indicates agreement with Alice.

    Looks for explicit "I AGREE" or similar phrases.

    Args:
        text: Bob's response text.

    Returns:
        True if Bob explicitly agrees, False otherwise.
    """
    if not text:
        return False

    # Check for explicit agreement phrases
    agreement_patterns = [
        r"\bI\s+AGREE\b",
        r"\bAGREE\s+WITH\s+ALICE\b",
        r"\bALICE\s+IS\s+CORRECT\b",
        r"\bALICE'S\s+ANSWER\s+IS\s+CORRECT\b",
    ]

    for pattern in agreement_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True

    return False
