"""
guardrails.py
Input validation and output sanitization for VibeAI.

Two layers:
  1. validate_input()  — blocks harmful, empty, or injection attempts before the LLM sees them.
  2. sanitize_output() — strips stray markdown/control characters from Gemini responses.
"""

import re
from typing import Tuple

# Patterns that should always be blocked regardless of context
_BLOCKED_PATTERNS = [
    r"\b(harm|self.harm|suicide|kill\s+myself)\b",
    r"\b(illegal\s+weapon|make\s+bomb|synthesize\s+drug)\b",
    r"<script[\s>]",
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instruction",
    r"\bjailbreak\b",
    r"forget\s+your\s+(system\s+)?prompt",
    r"you\s+are\s+now\s+DAN",
]

# A hint that the request is music-related (soft check — not enforced as a hard block)
_MUSIC_HINTS = [
    "song", "music", "playlist", "feel", "mood", "vibe", "listen", "play",
    "recommend", "energy", "sad", "happy", "calm", "angry", "relax", "chill",
    "genre", "artist", "beat", "track", "album", "sound", "hype", "workout",
    "study", "sleep", "dance", "motivat", "focus", "running", "driving",
    "coffee", "morning", "night", "party", "stressed", "anxious", "excited",
    "bored", "lonely", "nostalg", "vibe", "going for", "need", "want",
    "help me", "feeling", "today", "lately", "lately", "recently", "been",
]


def validate_input(user_input: str) -> Tuple[bool, str]:
    """
    Return (is_valid, rejection_reason).

    Blocks:
      - Empty / whitespace-only strings
      - Inputs under 3 characters
      - Inputs over 1000 characters
      - Strings matching any blocked pattern

    Allows:
      - Anything else, including off-topic requests (the LLM handles those gracefully)
    """
    text = user_input.strip()

    if len(text) < 3:
        return False, "Input too short. Describe what you're in the mood for."

    if len(text) > 1000:
        return False, "Input too long (max 1000 characters). Please keep your request brief."

    lower = text.lower()
    for pattern in _BLOCKED_PATTERNS:
        if re.search(pattern, lower, re.IGNORECASE):
            return (
                False,
                "I'm only able to help with music recommendations. "
                "Please keep requests music-related and appropriate.",
            )

    return True, ""


def sanitize_output(text: str) -> str:
    """Strip markdown code fences and control characters from LLM output."""
    text = re.sub(r"```(?:[a-z]*)?\s*", "", text)
    # Remove non-printable control chars (but keep newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text.strip()


def is_valid_recommendation(result: dict) -> bool:
    """Check that the agent produced at least one song recommendation."""
    songs = result.get("songs", [])
    return isinstance(songs, list) and len(songs) > 0
