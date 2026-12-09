"""Where the agent's personal data lives on disk — one home, resolved per call.

Everything that holds a user's words lives under one directory: ``USER.md``,
``MEMORY.md``, ``memory.db``, ``checkpoints.db``, saved sessions, the run-log
and the query-detail dumps. One home means one erase story (ADR-0007).

Resolution order, evaluated on **every call** (never at import):

1. ``TA_AGENTS_HOME`` — the supported override (hosting volume, shared host).
   Because it is read per call, a value loaded from ``.env`` after import is
   honoured.
2. ``<repo>/.ta-agents`` when running from a source checkout (the directory
   holding this project's ``pyproject.toml``), so the memory sits next to the
   code a developer is working on and under the repo's ``.gitignore``.
3. ``~/.ta-agents`` for an installed (non-editable) package or a container —
   never a path inside ``site-packages``.

Nothing is created at import. Writers call :func:`ensure_home` (or create the
parent of the file they write); readers treat a missing home as empty.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path

# src/talent_angels/memory/paths.py → candidate repository root.
_CANDIDATE_ROOT = Path(__file__).resolve().parents[3]
_PROJECT_NAME_MARKER = 'name = "talent-angels"'


def _is_source_checkout(root: Path) -> bool:
    pyproject = root / "pyproject.toml"
    try:
        return _PROJECT_NAME_MARKER in pyproject.read_text(encoding="utf-8")
    except OSError:
        return False


def project_root() -> Path | None:
    """The repository root when running from a checkout, else ``None``."""
    return _CANDIDATE_ROOT if _is_source_checkout(_CANDIDATE_ROOT) else None


#: The profile id of the request being served, set by the identity middleware (`identity.py`).
#: None means "no per-user homes": today's one shared home. Context variables follow a request
#: into the threads it starts when they are started with `contextvars.copy_context().run`.
_USER: ContextVar[str | None] = ContextVar("ta_user", default=None)


def bind_user(profile_id: str | None) -> None:
    _USER.set(profile_id)


def current_user() -> str | None:
    return _USER.get()


def base_home() -> Path:
    """The server's own home, before any per-user folder."""
    override = os.environ.get("TA_AGENTS_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    root = project_root()
    if root is not None:
        return root / ".ta-agents"
    return Path.home() / ".ta-agents"


def users_root() -> Path:
    """Where the per-user homes live: ``<TA_USERS_ROOT or the server home>/users``."""
    override = os.environ.get("TA_USERS_ROOT", "").strip()
    return (Path(override).expanduser() if override else base_home()) / "users"


def user_home(profile_id: str) -> Path:
    return users_root() / profile_id


def home() -> Path:
    """The memory home for this call. Pure: never creates anything.

    Inside a request that carries a profile (`TA_AUTH_MODE=local`) this is that person's own
    folder, so every file below (profile, memory, sessions, run-log, outputs, jobs, model
    settings) is theirs alone; otherwise it is the one shared home.
    """
    user = _USER.get()
    return user_home(user) if user else base_home()


def ensure_home() -> Path:
    """The memory home, created if needed. Call from write paths only."""
    path = home()
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_md() -> Path:
    """The human profile (explicit-confirm writes only)."""
    return home() / "USER.md"


def memory_md() -> Path:
    """The agent's notes."""
    return home() / "MEMORY.md"


def db_path() -> Path:
    """``memory.db``: episodes, recall indexes, neighbour cache."""
    return home() / "memory.db"


def checkpoint_db_path() -> Path:
    """LangGraph per-thread checkpoints — personal data (questions, plans)."""
    return home() / "checkpoints.db"


def default_sessions_dir() -> Path:
    return home() / "sessions"


def default_runlog_path() -> Path:
    return home() / "runlog.jsonl"


def default_details_dir() -> Path:
    return home() / "query-details"


def outputs_dir() -> Path:
    """Where the chat's /map, /roadmap, /discover ... write their full results."""
    return home() / "outputs"
