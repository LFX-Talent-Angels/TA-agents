"""The web chat's own turn log: what a reloaded conversation needs to draw itself again.

The kernel's session file keeps the transcript text; the web also needs each reply's structured
result (a map's graph, a roadmap, picks) to re-render inline. One JSON line per turn, inside the
session's own folder, so erasing the session (or `/reset`) erases it too.
"""

from __future__ import annotations

import json
from typing import Any

from talent_angels.session.store import sessions_dir

FILE = "web_turns.jsonl"
#: A very large result is kept out of the log; the turn is still listed, without its graph.
MAX_OUTPUT_BYTES = 4_000_000


def append(session_id: str, text: str, response: dict[str, Any]) -> None:
    folder = sessions_dir() / session_id
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"text": text, "response": response}, ensure_ascii=False)
    if len(line) > MAX_OUTPUT_BYTES:
        line = json.dumps(
            {"text": text, "response": {**response, "output": None}}, ensure_ascii=False
        )
    with (folder / FILE).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read(session_id: str) -> list[dict[str, Any]]:
    path = sessions_dir() / session_id / FILE
    if not path.is_file():
        return []
    turns: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            turns.append(json.loads(line))
        except ValueError:
            continue  # a torn last line must not hide the rest
    return turns
