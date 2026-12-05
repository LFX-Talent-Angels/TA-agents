"""Slash-command parsing for the interactive ta-agent TUI."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

_log = logging.getLogger(__name__)

CommandName = Literal[
    "help", "quit", "save", "resume", "reset", "reset-all", "model", "connect",
    "map", "discover", "roadmap", "successors", "predecessors",
    "tag",
]  # fmt: skip

_NAME_MAP: dict[str, CommandName] = {
    "help": "help",
    "quit": "quit",
    "exit": "quit",
    "save": "save",
    "resume": "resume",
    # `/clear` is kept as an alias for the session-scoped `/reset`: it did
    # exactly that job before the two scopes were named, and removing it would
    # break muscle memory for no gain.
    "clear": "reset",
    "reset": "reset",
    "reset-all": "reset-all",
    "resetall": "reset-all",
    "forget": "reset-all",
    "model": "model",
    "connect": "connect",
    "login": "connect",
    "map": "map",
    "discover": "discover",
    "roadmap": "roadmap",
    "successors": "successors",
    "predecessors": "predecessors",
    "tag": "tag",
}


class UnknownCommand(ValueError):
    """Raised when a slash line names a command that is not allowed."""


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    name: CommandName
    argument: str | None


def parse_command(text: str) -> ParsedCommand | None:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None

    parts = stripped.split(maxsplit=1)
    raw_name = parts[0][1:].lower()
    name = _NAME_MAP.get(raw_name)
    if name is None:
        raise UnknownCommand(parts[0])

    argument = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
    if name == "resume" and argument is None:
        argument = "last"
    return ParsedCommand(name=name, argument=argument)


_SLASH_WORD_RE = re.compile(r"(?<![\w/:.])/(?P<cmd>[a-z][a-z0-9_-]*)(?![\w./-])", re.I)


def sanitize_slash_commands(text: str) -> str:
    """Remove any invented ``/word`` slash command not in ``_NAME_MAP`` and log a warning."""
    removed: list[str] = []

    def _sub(match: re.Match[str]) -> str:
        cmd = match.group("cmd").lower()
        if cmd in _NAME_MAP:
            return match.group(0)
        removed.append(f"/{match.group('cmd')}")
        return ""

    cleaned = _SLASH_WORD_RE.sub(_sub, text)
    if removed:
        _log.warning(
            "stripped invented slash command(s) from model reply: %s",
            ", ".join(removed),
        )
        cleaned = re.sub(r"`\s*`", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;!?])", r"\1", cleaned)
    return cleaned.strip()
