"""The model a request uses: the server's own, or a profile's.

In `TA_AUTH_MODE=local` each profile may have its own `<its home>/llm.env`. It is read over the
server's environment (the server `.env` and shell), and the client built from it is kept per
profile, keyed by the file's modification time, so a saved change applies to the next request.
Nothing per-profile is ever written to `os.environ`.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from dotenv import dotenv_values
from fastapi import FastAPI

from talent_angels.llm.factory import ModelRole, get_answer_mode, get_llm_client
from talent_angels.llm.protocol import LLMClient
from talent_angels.llm.stub_client import StubLLMClient
from talent_angels.memory.paths import current_user
from talent_angels.session.credentials import settings_path

_lock = threading.Lock()


def user_env() -> dict[str, str]:
    """The server's environment with the calling profile's `llm.env` laid over it."""
    env = dict(os.environ)
    path = settings_path()  # the profile's own home inside a request
    if current_user() and path.is_file():
        env.update({k: v for k, v in dotenv_values(path).items() if v is not None})
    return env


def llm_client(app: FastAPI, *, role: ModelRole = "default") -> LLMClient:
    user = current_user()
    if user is None:
        default_client: LLMClient = app.state.llm_client
        if role == "default":
            return default_client
        env_key = "LLM_MODEL_INTENT" if role == "intent" else "LLM_MODEL_ANSWER"
        override = os.environ.get(env_key, "").strip()
        if not override or override == getattr(default_client, "model", ""):
            return default_client
        role_cache: dict[str, LLMClient] = getattr(app.state, "role_llm", {})
        with _lock:
            cached = role_cache.get(role)
            if cached is not None and getattr(cached, "model", "") == override:
                return cached
            try:
                built_role: LLMClient = get_llm_client(role=role)
            except ValueError:
                return default_client
            role_cache[role] = built_role
            app.state.role_llm = role_cache
            return built_role
    path = settings_path()
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    cache: dict[tuple[str, str], tuple[int, Any]] = app.state.user_llm
    cache_key = (user, role)
    with _lock:
        hit = cache.get(cache_key)
        if hit is not None and hit[0] == stamp:
            return hit[1]  # type: ignore[no-any-return]
        try:
            built: LLMClient = get_llm_client(env=user_env(), role=role)
        except ValueError:  # a bad setting must not stop the profile from chatting
            built = StubLLMClient()
        cache[cache_key] = (stamp, built)
        return built


def answer_mode(app: FastAPI) -> str:
    return get_answer_mode(user_env()) if current_user() else str(app.state.answer_mode)
