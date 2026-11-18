"""Reason-string names: this package says what caused a decision; the research used codenames."""
from __future__ import annotations

import re

TO_RESEARCH = {"live_speech": "codex", "known_recording": "bank"}
_NAME = re.compile("|".join(rf"\b{name}\b" for name in TO_RESEARCH))


def research_reason(reason: str) -> str:
    """'grant:live_speech' -> 'grant:codex', 'revoke:music+known_recording' -> 'revoke:music+bank'."""
    return _NAME.sub(lambda match: TO_RESEARCH[match.group(0)], reason)
