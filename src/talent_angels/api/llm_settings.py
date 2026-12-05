"""Model settings for the web UI: `/v1/settings/llm`.

Reuses `session.credentials` (the same providers, test call and `<TA home>/llm.env` file the
terminal's `/connect` uses). Allowed only when the operator opted in (`TA_SETTINGS_ENABLED=1`)
and the caller is on the same machine. Key values are write-only: nothing here returns one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from talent_angels.api.chat import admin_allowed
from talent_angels.api.llm_state import user_env
from talent_angels.env import load_local_dotenv, local_dotenv_candidates
from talent_angels.llm.factory import get_answer_mode, get_llm_client
from talent_angels.llm.stub_client import StubLLMClient
from talent_angels.memory.paths import current_user
from talent_angels.session import credentials
from talent_angels.session.credentials import CredentialError, all_providers

DISABLED = (
    "Model settings are off on this server. The operator can turn them on with "
    "TA_SETTINGS_ENABLED=1, and only requests from the same machine are accepted."
)
#: Everything the settings page can write; used to clear the process before reloading `.env`.
_ANSWER_MODES = ("structured", "natural")


class LlmSettingsIn(BaseModel):
    """`provider` is a preset id (see GET) or "none". `litellm` takes any LiteLLM model string."""

    provider: str
    model: str = ""
    #: Write-only. Omit to keep the key already set for this provider.
    key: str | None = Field(default=None, repr=False)
    extras: dict[str, str] = {}
    answer_mode: str | None = None
    reasoning: bool | None = None
    intent_model: str | None = None
    answer_model: str | None = None


def _require_admin(request: Request) -> None:
    if not admin_allowed(request):
        raise HTTPException(status_code=403, detail=DISABLED)


def _file_values(path: Any) -> dict[str, str | None]:
    return dict(dotenv_values(path)) if path.is_file() else {}


def _source(app: FastAPI, name: str) -> str:
    if current_user() and name in _file_values(credentials.settings_path()):
        return "llm.env"
    if name in app.state.shell_env:
        return "shell"
    if name in _file_values(credentials.settings_path()):
        return "llm.env"
    for path in local_dotenv_candidates():
        if name in _file_values(path):
            return ".env"
    return "none"


def _preset(model: str, provider: str) -> str:
    if provider == "none":
        return "none"
    if provider == "anthropic":
        return "anthropic"
    for key, spec in all_providers().items():
        if spec.prefix and model.startswith(spec.prefix):
            return key
    return "litellm"


def _env() -> Mapping[str, str]:
    """The settings this request sees: the profile's own over the server's, or the process."""
    return user_env() if current_user() else os.environ


def _describe(app: FastAPI) -> dict[str, Any]:
    env = _env()
    provider = env.get("LLM_PROVIDER", "none").strip().lower() or "none"
    model = "" if provider == "none" else env.get("LLM_MODEL", "").strip()
    providers: list[dict[str, Any]] = []
    keys: dict[str, dict[str, Any]] = {}
    for pid, spec in all_providers().items():
        providers.append(
            {
                "id": pid,
                "label": spec.label,
                "default_model": ""
                if spec.default_model.endswith("<your deployment>")
                else spec.default_model,
                "model_hint": spec.default_model,
                "key_env": spec.key_env,
                "extras": [{"name": n, "default": d} for n, d in spec.extras],
            }
        )
        if spec.key_env:
            keys[spec.key_env] = {
                "set": bool(env.get(spec.key_env, "").strip()),
                "source": _source(app, spec.key_env),
            }
        for name, _ in spec.extras:  # base URLs and versions: configuration, not secrets
            keys[name] = {
                "set": bool(env.get(name, "").strip()),
                "source": _source(app, name),
                "value": env.get(name, ""),
            }
    return {
        "enabled": True,
        "providers": providers,
        "current": {
            "provider": provider,
            "preset": _preset(model, provider),
            "model": model,
            "intent_model": "" if provider == "none" else env.get("LLM_MODEL_INTENT", "").strip(),
            "answer_model": "" if provider == "none" else env.get("LLM_MODEL_ANSWER", "").strip(),
            "answer_mode": get_answer_mode(env),
            "reasoning": env.get("LLM_REASONING_ENABLED", "false").strip().lower()
            in {"1", "true", "yes", "on"},
        },
        "keys": keys,
        "llm_error": getattr(app.state, "llm_error", None),
        "saved_file": credentials.settings_path().is_file(),
    }


def _build(body: LlmSettingsIn) -> tuple[str, dict[str, str]]:
    """The env settings to test or save. A key left out keeps the one already set."""
    if body.provider == "none":
        return "none", {"LLM_PROVIDER": "none"}
    specs = all_providers()
    if body.provider not in specs:
        raise HTTPException(status_code=422, detail=f"unknown provider {body.provider!r}")
    spec = specs[body.provider]
    key = body.key
    if not (key and key.strip()) and spec.key_env:
        key = _env().get(spec.key_env) or None
    extras = {n: _env().get(n, "") for n, _ in spec.extras} | {
        k: v for k, v in body.extras.items() if v.strip()
    }
    try:
        settings = credentials.settings_for(body.provider, body.model, key, extras)
    except CredentialError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if body.answer_mode is not None:
        if body.answer_mode not in _ANSWER_MODES:
            raise HTTPException(
                status_code=422, detail=f"answer_mode must be one of {_ANSWER_MODES}"
            )
        settings["ANSWER_MODE"] = body.answer_mode
    if body.reasoning is not None:
        settings["LLM_REASONING_ENABLED"] = "true" if body.reasoning else "false"
    if body.intent_model is not None:
        settings["LLM_MODEL_INTENT"] = body.intent_model.strip()
    if body.answer_model is not None:
        settings["LLM_MODEL_ANSWER"] = body.answer_model.strip()
    return body.provider, settings


def _rebuild(app: FastAPI) -> None:
    try:
        app.state.llm_client = get_llm_client()
        app.state.llm_error = None
    except ValueError as exc:
        app.state.llm_client = StubLLMClient()
        app.state.llm_error = str(exc)
    app.state.role_llm = {}
    app.state.answer_mode = get_answer_mode()


def add_settings_routes(app: FastAPI) -> None:
    @app.get("/v1/settings/llm")
    def get_settings(request: Request) -> dict[str, Any]:
        _require_admin(request)
        return _describe(app)

    @app.post("/v1/settings/llm/test")
    def test_settings(body: LlmSettingsIn, request: Request) -> dict[str, Any]:
        _require_admin(request)
        provider, settings = _build(body)
        try:
            message = credentials.verify_model(provider, settings)
        except CredentialError as exc:
            return {"ok": False, "message": str(exc)}
        return {"ok": True, "message": message}

    @app.put("/v1/settings/llm")
    def save_settings(body: LlmSettingsIn, request: Request) -> dict[str, Any]:
        _require_admin(request)
        _, settings = _build(body)
        mine = current_user() is not None
        try:
            # A profile's file is read per request; only the shared home changes the environment.
            credentials.save_settings(settings, apply_env=not mine)
        except CredentialError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from None
        if not mine:
            _rebuild(app)
        warnings = [
            f"{name} is also set in the shell that started the server, and it wins after a restart."
            for name in settings
            if name in app.state.shell_env and not mine
        ]
        return {**_describe(app), "warnings": warnings}

    @app.delete("/v1/settings/llm")
    def revert_settings(request: Request) -> dict[str, Any]:
        _require_admin(request)
        credentials.settings_path().unlink(missing_ok=True)
        if current_user():  # the profile falls back to the server's settings on its next request
            return _describe(app)
        # Forget what the saved file set, then read `.env` again: shell > .env, as at startup.
        managed = {
            "LLM_PROVIDER",
            "LLM_MODEL",
            "LLM_MODEL_INTENT",
            "LLM_MODEL_ANSWER",
            "ANSWER_MODE",
            "LLM_REASONING_ENABLED",
        }
        for spec in all_providers().values():
            managed.update(n for n in [spec.key_env, *(e for e, _ in spec.extras)] if n)
        for name in managed - app.state.shell_env:
            os.environ.pop(name, None)
        load_local_dotenv()
        _rebuild(app)
        return _describe(app)
