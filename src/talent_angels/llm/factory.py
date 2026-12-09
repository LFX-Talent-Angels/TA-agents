"""Build an `LLMClient` from environment variables (`LLM_PROVIDER`, `LLM_MODEL`).

This is the only place in the codebase that chooses a provider implementation
by name. Everything else — assistant, skills — depends on `LLMClient` only.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal

from talent_angels.llm.protocol import LLMClient
from talent_angels.llm.stub_client import StubLLMClient

SUPPORTED_PROVIDERS = ("none", "anthropic", "litellm")
KEY_PLACEHOLDER = "ADD_REPLACEMENT_KEY_HERE"
ModelRole = Literal["default", "intent", "answer"]


def get_answer_mode(env: Mapping[str, str] | None = None) -> str:
    """Return the configured answer shape; default is zero-token structured text."""
    return (env if env is not None else os.environ).get(
        "ANSWER_MODE", "structured"
    ).strip() or "structured"


def _credentials(model: str, env: Mapping[str, str]) -> dict[str, object]:
    """api_key / api_base / api_version for `model`, read from `env` (a profile's own settings)."""
    from talent_angels.session.credentials import _kwargs, all_providers

    for pid, spec in all_providers().items():
        if spec.prefix and model.startswith(spec.prefix):
            return _kwargs(pid, env)
    return _kwargs("litellm", env)


def _model_for_role(source: Mapping[str, str], role: ModelRole) -> str:
    default_model = source.get("LLM_MODEL", "").strip()
    if role == "intent":
        return source.get("LLM_MODEL_INTENT", "").strip() or default_model
    if role == "answer":
        return source.get("LLM_MODEL_ANSWER", "").strip() or default_model
    return default_model


def get_llm_client(
    *,
    reasoning_enabled: bool | None = None,
    env: Mapping[str, str] | None = None,
    role: ModelRole = "default",
) -> LLMClient:
    """Build the configured client; `reasoning_enabled` overrides the env flag.

    `None` keeps today's behaviour (`LLM_REASONING_ENABLED`). Tagging passes
    `False`: `max_tokens` is fixed at 1024 and reasoning tokens can eat the
    whole budget, truncating the JSON a model-step prompt expects back.
    `role` selects ``LLM_MODEL_INTENT`` or ``LLM_MODEL_ANSWER`` when set, falling
    back to ``LLM_MODEL`` when empty.
    """
    # `env` is a profile's own settings (see api/llm_state.py); None means the process environment.
    source: Mapping[str, str] = os.environ if env is None else env
    provider = source.get("LLM_PROVIDER", "none").strip().lower()
    model = _model_for_role(source, role)

    if provider == "none":
        return StubLLMClient(model=model or "stub")

    if provider == "anthropic":
        if not model:
            raise ValueError("LLM_MODEL must be set when LLM_PROVIDER=anthropic")
        from talent_angels.llm.anthropic_client import AnthropicLLMClient

        return AnthropicLLMClient(model=model)

    if provider == "litellm":
        if not model:
            raise ValueError("LLM_MODEL must be set when LLM_PROVIDER=litellm")
        if model.startswith("openrouter/"):
            openrouter_key = source.get("OPENROUTER_API_KEY", "").strip()
            if not openrouter_key or openrouter_key == KEY_PLACEHOLDER:
                raise ValueError("LiteLLM OpenRouter models require OPENROUTER_API_KEY to be set")
        from talent_angels.llm.litellm_client import LiteLLMClient

        if reasoning_enabled is None:
            env_flag = source.get("LLM_REASONING_ENABLED", "false").strip().lower()
            reasoning_enabled = env_flag in {"1", "true", "yes", "on"}
        return LiteLLMClient(
            model=model,
            reasoning_enabled=reasoning_enabled,
            credentials=_credentials(model, source) if env is not None else None,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={provider!r}; supported: {', '.join(SUPPORTED_PROVIDERS)}"
    )
