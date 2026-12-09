"""Profiles and "what Talent Angels remembers about me" (`TA_AUTH_MODE=local` only).

A profile is a folder: `<users root>/users/<id>/`. Everything personal (USER.md, memory.db,
conversations, run-log, outputs, jobs, model settings) lives inside it, so erasing a profile is
erasing that folder. There is no password: the id picks the folder (see `identity.py`).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from datetime import UTC, datetime
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Path
from pydantic import BaseModel, Field

from talent_angels.identity import PROFILE_ID, auth_mode
from talent_angels.memory.episodes import episodes_db_path
from talent_angels.memory.erase import erase_all
from talent_angels.memory.paths import bind_user, current_user, user_home, users_root
from talent_angels.memory.profile import _card_line, _rewrite, read_user_profile
from talent_angels.session.store import session_exists, sessions_dir, validate_session_key
from talent_angels.tagging.projects import erase_owner as erase_projects

META = "profile.json"


class Profile(BaseModel):
    id: str
    display_name: str
    created_at: str


class NewProfile(BaseModel):
    display_name: str = Field(min_length=1, max_length=60)


class Fact(BaseModel):
    key: str
    kind: str  # goal | current | rejected | other
    text: str


class Me(BaseModel):
    profile: Profile
    facts: list[Fact]
    sessions: int
    remembered_turns: int


class SessionInfo(BaseModel):
    id: str
    title: str
    updated_at: str


def _local_only() -> None:
    if auth_mode() != "local":
        raise HTTPException(
            status_code=404, detail="Profiles need TA_AUTH_MODE=local on the server."
        )


def _read(profile_id: str) -> Profile | None:
    try:
        return Profile.model_validate_json((user_home(profile_id) / META).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def _slug(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")[:40].strip("-")
    return base or "user"


def _fact(line: str) -> Fact:
    head = line.partition(":")[0]
    kind = (
        "goal"
        if head == "GOAL"
        else "rejected"
        if head == "REJECTED"
        else "current"
        if head.startswith("STANDING[")
        else "other"
    )
    return Fact(
        key=hashlib.sha1(line.encode()).hexdigest()[:10], kind=kind, text=_card_line(line, you=True)
    )


def _count_turns() -> int:
    try:
        with sqlite3.connect(episodes_db_path()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
    except sqlite3.Error:
        return 0


#: A name the app gives a conversation that began with an attached file, which never passes
#: through chat and so has no first line to be named after.
_TITLE = "title.txt"


class SessionTitle(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def _sessions() -> list[SessionInfo]:
    root = sessions_dir()
    found: list[SessionInfo] = []
    if not root.is_dir():
        return found
    for folder in root.iterdir():
        meta = folder / "meta.json"
        if not folder.is_dir() or not meta.is_file():
            continue
        try:
            info = json.loads(meta.read_text("utf-8"))
            first = ""
            lines = (folder / "transcript.jsonl").read_text("utf-8").splitlines()
            for raw in lines:
                row = json.loads(raw)
                if row.get("role") == "user":
                    first = str(row.get("text", ""))
                    break
        except (OSError, ValueError):
            continue
        titled = folder / _TITLE
        title = (titled.read_text("utf-8").strip() if titled.is_file() else "") or first.strip()
        if not title:  # nothing was said here (a stopped first turn, a page opened and left)
            continue
        found.append(
            SessionInfo(
                id=folder.name,
                title=title[:80],
                updated_at=str(info.get("updated_at", "")),
            )
        )
    return sorted(found, key=lambda s: s.updated_at, reverse=True)


def _me() -> Profile:
    pid = current_user()
    profile = _read(pid) if pid else None
    if profile is None:
        raise HTTPException(status_code=404, detail="That profile does not exist.")
    return profile


def add_profile_routes(app: FastAPI) -> None:
    @app.get("/v1/profiles", response_model=list[Profile])
    def list_profiles() -> list[Profile]:
        _local_only()
        root = users_root()
        found = (
            [p for d in root.iterdir() if root.is_dir() and (p := _read(d.name))]
            if root.is_dir()
            else []
        )
        return sorted(found, key=lambda p: p.created_at)

    @app.post("/v1/profiles", response_model=Profile, status_code=201)
    def create_profile(body: NewProfile) -> Profile:
        _local_only()
        base = _slug(body.display_name)
        pid, n = base, 1
        while user_home(pid).exists():
            n += 1
            tail = f"-{n}"
            pid = base[: 40 - len(tail)].rstrip("-") + tail
        profile = Profile(
            id=pid, display_name=body.display_name.strip(), created_at=datetime.now(UTC).isoformat()
        )
        user_home(pid).mkdir(parents=True)
        (user_home(pid) / META).write_text(profile.model_dump_json(indent=2) + "\n", "utf-8")
        return profile

    @app.delete("/v1/profiles/{profile_id}")
    def delete_profile(
        profile_id: str = Path(pattern=PROFILE_ID.pattern), confirm: str = Body(embed=True)
    ) -> dict[str, Any]:
        """Erase one profile's whole folder. `{"confirm": "<id>"}` must repeat the id."""
        _local_only()
        if _read(profile_id) is None:
            raise HTTPException(status_code=404, detail="That profile does not exist.")
        if confirm != profile_id:
            raise HTTPException(status_code=422, detail="confirm must repeat the profile id.")
        previous = current_user()
        bind_user(profile_id)  # erase_all works on the current home
        try:
            erase_all()
        finally:
            bind_user(previous)
        shutil.rmtree(user_home(profile_id), ignore_errors=True)
        erase_projects(profile_id)  # uploads live under TA_TAG_ROOT, not in the profile folder
        app.state.user_llm.pop(profile_id, None)
        return {"id": profile_id, "erased": True}

    @app.get("/v1/me", response_model=Me)
    def me() -> Me:
        _local_only()
        profile = _me()
        facts = [_fact(line) for line in read_user_profile().splitlines() if line.strip()]
        return Me(
            profile=profile, facts=facts, sessions=len(_sessions()), remembered_turns=_count_turns()
        )

    @app.delete("/v1/me/facts/{key}")
    def forget_fact(key: str = Path(pattern=r"^[0-9a-f]{10}$")) -> dict[str, bool]:
        _local_only()
        _me()
        removed = False

        def drop(lines: list[str]) -> list[str]:
            nonlocal removed
            kept = [ln for ln in lines if not (ln.strip() and _fact(ln).key == key)]
            removed = len(kept) != len(lines)
            return kept

        _rewrite(drop)
        if not removed:
            raise HTTPException(status_code=404, detail="No such fact.")
        return {"forgotten": True}

    @app.get("/v1/sessions", response_model=list[SessionInfo])
    def list_sessions() -> list[SessionInfo]:
        _local_only()
        _me()
        return _sessions()

    @app.put("/v1/sessions/{session_id}/title")
    def name_session(session_id: str, body: SessionTitle) -> dict[str, str]:
        _local_only()
        _me()
        try:
            validate_session_key(session_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="No such conversation.") from None
        if not session_exists(session_id):
            raise HTTPException(status_code=404, detail="No such conversation.")
        (sessions_dir() / session_id / _TITLE).write_text(body.title.strip() + "\n", "utf-8")
        return {"title": body.title.strip()}
