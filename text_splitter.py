"""
M.A.X v4 — Text Splitter

Breaks compound commands into individual commands.
  "play lofi and turn up the volume" → ["play lofi", "turn up the volume"]
  "open youtube"                     → ["open youtube"]

Strategy: rule-based conjunction splitting first; LLM fallback for ambiguous cases.
"""

from __future__ import annotations

import re
import logging
from typing import List

logger = logging.getLogger("max.splitter")

# Conjunctions / connectors that typically separate two independent commands
_SPLIT_PATTERNS = [
    r"\band then\b",
    r",\s*then\b",
    r"\bthen\b",
    r"\bafter that\b",
    r"\bfollowed by\b",
]

# Phrases where "and" should NOT be split (query-internal patterns)
_NO_SPLIT_PHRASES = [
    r"search.*\band\b",
    r"play.*\band\b",
    r"open.*\band\b",
    r"find.*\band\b",
    r"\bsummariz(e|ing)\b.*\band\b",
    r"\bexplain\b.*\band\b",
    r"\bdraft\b.*\band\b",
    r"\bcreate\b.*\band\b",
    r"\bwrite\b.*\band\b",
    r"\banaly[sz]e\b.*\band\b",
    r"\bcompare\b.*\band\b",
    r"\bplan\b.*\band\b",
]

# Device/action control starters where splitting on "and" is usually correct.
_SYSTEM_CMD_STARTERS = {
    "open", "launch", "play", "pause", "resume", "skip", "search", "find",
    "locate", "set", "turn", "increase", "decrease", "mute", "unmute",
    "go", "show", "visit",
    "lock", "sleep", "shutdown", "restart", "close", "stop", "exit", "quit",
    "terminate", "volume", "brightness", "weather",
    "timer", "reminder", "remember", "recall",
}

# Conversational starters where "and" usually joins one single request.
_CONVERSATION_STARTERS = {
    "explain", "rewrite", "summarize", "create", "draft", "design", "analyze",
    "compare", "propose", "write", "give", "tell", "describe", "answer",
}


def _should_preserve(text: str) -> bool:
    """Return True if the 'and' is part of a query, not a separator."""
    lowered = text.lower()
    return any(re.search(p, lowered) for p in _NO_SPLIT_PHRASES)


def _looks_like_system_command(part: str) -> bool:
    """
    Heuristic: a short imperative phrase that starts with a device/action verb.
    """
    lowered = part.strip().lower()
    if not lowered:
        return False

    words = re.findall(r"[a-z0-9']+", lowered)
    if not words:
        return False

    if words[0] in _CONVERSATION_STARTERS:
        return False

    # Keep this strict to avoid splitting rich prompts into separate turns.
    if len(words) > 8:
        return False

    return words[0] in _SYSTEM_CMD_STARTERS


def _looks_like_conversation_prompt(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return False

    words = re.findall(r"[a-z0-9']+", lowered)
    first = words[0] if words else ""
    if first in _CONVERSATION_STARTERS or any(first.startswith(root) for root in _CONVERSATION_STARTERS):
        return True

    if lowered.endswith("?"):
        return True

    question_starts = ("what", "why", "how", "who", "when", "where", "can you", "could you")
    return lowered.startswith(question_starts)


def _split_on_bare_and_if_safe(text: str) -> List[str]:
    """
    Split on bare "and" only when both sides look like system control commands.
    """
    parts = re.split(r"\band\b", text, flags=re.IGNORECASE)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) != 2:
        return [text]

    left, right = parts
    # Prefer command-command splitting over generic "preserve" patterns.
    # This avoids cases like "open youtube and set volume to 40" being routed
    # as a single malformed command.
    if _looks_like_system_command(left) and _looks_like_system_command(right):
        return parts

    if _should_preserve(text):
        return [text]

    return [text]


def _split_colon_command_list(text: str) -> List[str]:
    """
    Split prompts like:
      "Do three things: open youtube, play music, and search google"
    """
    match = re.match(
        r"^\s*(?:do|perform|execute)\b[^:]{0,80}:\s*(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return [text]

    tail = match.group(1).strip()
    if not tail:
        return [text]

    parts = re.split(r",|\band\b", tail, flags=re.IGNORECASE)
    parts = [p.strip(" .,!?:;") for p in parts if p.strip()]
    if len(parts) < 2:
        return [text]

    if all(_looks_like_system_command(part) for part in parts):
        return parts
    return [text]


def split_commands(text: str) -> List[str]:
    """
    Split a compound utterance into a list of single-intent commands.
    Each returned string is stripped and non-empty.
    """
    text = text.strip()
    if not text:
        return []

    # Rich prompts should stay atomic; splitting them harms answer quality.
    if _looks_like_conversation_prompt(text):
        return [text.strip(" .,!?")]

    results: List[str] = []
    parts = _rule_split(text)

    for part in parts:
        cleaned = part.strip(" .,!?")
        if cleaned:
            results.append(cleaned)

    if not results:
        results = [text]

    logger.debug("Split %r → %s", text, results)
    return results


def _rule_split(text: str) -> List[str]:
    """
    Apply conjunction patterns progressively from most-specific to least.
    Stop as soon as a split produces 2+ meaningful parts.
    """
    list_parts = _split_colon_command_list(text)
    if len(list_parts) > 1:
        return list_parts

    # Try strong patterns first.
    for pattern in _SPLIT_PATTERNS:
        parts = re.split(pattern, text, flags=re.IGNORECASE)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) > 1:
            return parts

    # Bare "and" is intentionally conservative to avoid false splits.
    parts = _split_on_bare_and_if_safe(text)
    if len(parts) > 1:
        return parts

    return [text]
