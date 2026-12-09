"""Unified LiteLLM adapter behind TA-agents' internal LLMClient protocol."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from talent_angels.llm.protocol import (
    Effort,
    LLMError,
    LLMResult,
    LLMUsage,
    Message,
    ToolInvocation,
    llm_num_retries,
    llm_timeout_seconds,
)

DEFAULT_MAX_TOKENS = 1024
LOCAL_MODEL_COST_MAP_ENV = "LITELLM_LOCAL_MODEL_COST_MAP"
_THINKING_BUDGETS = {"low": 1024, "high": 4096}
_log = logging.getLogger(__name__)

CompletionFn = Callable[..., object]


def reasoning_kwargs(model: str, effort: Effort | str = "none") -> dict[str, object]:
    """Return provider-specific reasoning kwargs proved safe in W1.1, or ``{}``."""
    level = str(effort or "none").strip().lower()
    if level == "none":
        return {}
    lowered = (model or "").strip().lower()
    if lowered.startswith("openrouter/"):
        return {"extra_body": {"reasoning": {"enabled": True}}}
    if (lowered.startswith("azure_ai/") and "claude" in lowered) or lowered.startswith(
        "anthropic/"
    ):
        budget = _THINKING_BUDGETS.get(level, 1024)
        # Anthropic/Azure extended thinking rejects temperature=0 and requires max_tokens > budget.
        return {
            "thinking": {"type": "enabled", "budget_tokens": budget},
            "temperature": 1,
            "max_tokens": max(DEFAULT_MAX_TOKENS, budget + 1024),
        }
    return {}


def ensure_local_model_cost_map() -> None:
    """Force LiteLLM to use its bundled cost map.

    TA-agents prices calls from ``runlog/rate_card.yaml``. LiteLLM otherwise
    fetches a remote model-cost JSON during ``import litellm``, which is unused
    here and fails offline. The env var is read at import time, so this must
    run before LiteLLM is imported.
    """

    os.environ[LOCAL_MODEL_COST_MAP_ENV] = "True"


ensure_local_model_cost_map()


class _MuteThreads:
    """A stdout/stderr stand-in that drops writes from muted threads only.

    LiteLLM prints a provider banner during a completion. Swapping
    ``sys.stdout`` per call is unsafe on the API threadpool: two overlapping
    calls each save and restore the global, and the second restore can leave a
    stale wrapper installed forever. Instead one wrapper per stream is
    installed while *any* call is in flight, and it mutes exactly the threads
    currently inside a completion.
    """

    def __init__(self, target: object) -> None:
        self._target = target

    def write(self, text: str) -> int:
        if threading.get_ident() in _MUTED_THREADS:
            return len(text)
        return int(self._target.write(text))  # type: ignore[attr-defined]

    def flush(self) -> None:
        if threading.get_ident() not in _MUTED_THREADS:
            self._target.flush()  # type: ignore[attr-defined]

    def __getattr__(self, name: str) -> object:
        return getattr(self._target, name)

    def isatty(self) -> bool:
        return bool(self._target.isatty())  # type: ignore[attr-defined]

    def fileno(self) -> int:
        return int(self._target.fileno())  # type: ignore[attr-defined]

    @property
    def encoding(self) -> str | None:
        return self._target.encoding  # type: ignore[attr-defined,no-any-return]


_MUTE_LOCK = threading.Lock()
_MUTED_THREADS: set[int] = set()
_SAVED_STREAMS: list[object] = []


@contextlib.contextmanager
def quiet_stdio() -> Iterator[None]:
    """Hide LiteLLM's banners without hiding anyone else's output."""
    here = threading.get_ident()
    with _MUTE_LOCK:
        if not _MUTED_THREADS:
            _SAVED_STREAMS[:] = [sys.stdout, sys.stderr]
            sys.stdout = _MuteThreads(sys.stdout)  # type: ignore[assignment]
            sys.stderr = _MuteThreads(sys.stderr)  # type: ignore[assignment]
        _MUTED_THREADS.add(here)
    try:
        yield
    finally:
        with _MUTE_LOCK:
            _MUTED_THREADS.discard(here)
            if not _MUTED_THREADS and _SAVED_STREAMS:
                sys.stdout, sys.stderr = _SAVED_STREAMS  # type: ignore[assignment]
                _SAVED_STREAMS.clear()


_quiet_stdio = quiet_stdio  # the old private name, kept for callers and tests


def _silence_litellm_runtime() -> None:
    os.environ.setdefault("LITELLM_LOG", "ERROR")
    try:
        import litellm
    except Exception:
        return
    if hasattr(litellm, "suppress_debug_info"):
        litellm.suppress_debug_info = True
    if hasattr(litellm, "set_verbose"):
        litellm.set_verbose = False


def _mapping(value: object) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    raise ValueError("LiteLLM response must be a mapping or model response")


def _required_int(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"LiteLLM response requires non-negative integer {field}")
    return value


def _optional_int(value: object, field: str) -> int:
    if value is None:
        return 0
    return _required_int(value, field)


def _parse_tool_calls(value: object) -> list[ToolInvocation]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("LiteLLM response tool_calls must be a list")
    parsed: list[ToolInvocation] = []
    for item in value:
        payload = _mapping(item)
        function = payload.get("function", payload)
        fn = _mapping(function) if function is not None else {}
        name = fn.get("name") or payload.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("LiteLLM tool call requires a name")
        raw_args = fn.get("arguments", payload.get("arguments", {}))
        arguments: dict[str, object]
        if raw_args is None or raw_args == "":
            arguments = {}
        elif isinstance(raw_args, dict):
            arguments = dict(raw_args)
        elif isinstance(raw_args, str):
            loaded = json.loads(raw_args) if raw_args.strip() else {}
            if not isinstance(loaded, dict):
                raise ValueError("LiteLLM tool call arguments must be an object")
            arguments = loaded
        else:
            raise ValueError("LiteLLM tool call arguments must be an object")
        call_id = payload.get("id")
        parsed.append(
            ToolInvocation(
                id=call_id if isinstance(call_id, str) else "",
                name=name,
                arguments=arguments,
            )
        )
    return parsed


class LiteLLMClient:
    """Call any LiteLLM-supported provider and preserve measurable usage."""

    provider = "litellm"

    def __init__(
        self,
        model: str,
        *,
        reasoning_enabled: bool = False,
        completion_fn: CompletionFn | None = None,
        credentials: Mapping[str, object] | None = None,
    ) -> None:
        self.model = model
        #: api_key / api_base / api_version for this client alone (a profile's own model), so
        #: nothing per-user has to be written into the process environment.
        self._credentials = dict(credentials or {})
        self.reasoning_enabled = reasoning_enabled
        self._reasoning_lock = threading.Lock()
        self._reasoning_rejected = False
        if completion_fn is None:
            ensure_local_model_cost_map()
            os.environ.setdefault("LITELLM_LOG", "ERROR")
            with quiet_stdio():
                from litellm import completion

                _silence_litellm_runtime()
            completion_fn = completion
        self._completion = completion_fn

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, object]] | None = None,
        effort: Effort = "none",
    ) -> LLMResult:
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [message.model_dump(exclude_none=True) for message in messages],
            "max_tokens": DEFAULT_MAX_TOKENS,
            "timeout": llm_timeout_seconds(),
            "num_retries": llm_num_retries(),
            # Reproducible prose where the model allows it; drop_params lets LiteLLM drop
            # `temperature` for a model that rejects it instead of failing the call.
            "temperature": 0,
            "drop_params": True,
        }
        api_key = os.environ.get("TA_LLM_API_KEY", "").strip()
        api_base = os.environ.get("TA_LLM_API_BASE", "").strip()
        if api_key:
            kwargs["api_key"] = api_key
        if api_base:
            kwargs["api_base"] = api_base
        kwargs.update(self._credentials)
        if tools:
            # OpenAI-shaped tools only. Do not send tool_choice="auto": some
            # OpenRouter upstreams (Nvidia) parse that as a named function call
            # and return 400 "missing field `function`".
            kwargs["tools"] = tools

        base_kwargs = dict(kwargs)
        r_kwargs: dict[str, object] = {}
        with self._reasoning_lock:
            rejected = self._reasoning_rejected
        # LLM_REASONING_ENABLED is a ceiling: false means never reason regardless of effort.
        effective_effort: Effort = effort if self.reasoning_enabled else "none"
        if effective_effort != "none" and not tools and not rejected:
            # Reasoning parameters plus tools have broken several OpenRouter
            # providers; keep reasoning for plain completions only.
            r_kwargs = reasoning_kwargs(self.model, effective_effort)
            kwargs.update(r_kwargs)

        try:
            with quiet_stdio():
                raw = self._completion(**kwargs)
        except Exception as first:
            if r_kwargs:
                with self._reasoning_lock:
                    already_logged = self._reasoning_rejected
                    self._reasoning_rejected = True
                if not already_logged:
                    _log.warning(
                        "Provider rejected reasoning kwargs (%s) for %s; disabling for client: %s",
                        ", ".join(sorted(r_kwargs)),
                        self.model,
                        first,
                    )
                try:
                    with quiet_stdio():
                        raw = self._completion(**base_kwargs)
                except Exception as exc:
                    raise LLMError(f"LiteLLM provider request failed: {exc}") from exc
            else:
                raise LLMError(f"LiteLLM provider request failed: {first}") from first
        try:
            return self._parse(raw)
        except LLMError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise LLMError(f"LiteLLM response unusable: {exc}") from exc

    def _parse(self, raw: object) -> LLMResult:
        body = _mapping(raw)
        if body.get("error") is not None:
            raise LLMError("LiteLLM response contained a provider generation error")

        response_model = body.get("model")
        if not isinstance(response_model, str) or not response_model:
            raise ValueError("LiteLLM response requires the actual model name")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("LiteLLM response did not contain a text choice")
        first_choice = _mapping(choices[0])
        if first_choice.get("finish_reason") == "error" or first_choice.get("error") is not None:
            raise LLMError("LiteLLM response contained a provider generation error")
        message = _mapping(first_choice.get("message"))
        text = message.get("content")
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise ValueError("LiteLLM response did not contain a text choice")
        tool_calls = _parse_tool_calls(message.get("tool_calls"))
        if not text and not tool_calls:
            raise ValueError("LiteLLM response did not contain a text choice")

        usage = _mapping(body.get("usage"))
        prompt_tokens = _required_int(usage.get("prompt_tokens"), "prompt_tokens")
        output_tokens = _required_int(usage.get("completion_tokens"), "completion_tokens")
        prompt_details_value = usage.get("prompt_tokens_details")
        prompt_details = _mapping(prompt_details_value) if prompt_details_value is not None else {}
        completion_details_value = usage.get("completion_tokens_details")
        completion_details = (
            _mapping(completion_details_value) if completion_details_value is not None else {}
        )
        cache_read = _optional_int(
            usage.get("cache_read_input_tokens", prompt_details.get("cached_tokens")),
            "cache_read_input_tokens",
        )
        cache_creation = _optional_int(
            usage.get("cache_creation_input_tokens", usage.get("cache_write_tokens")),
            "cache_creation_input_tokens",
        )
        uncached_input = prompt_tokens - cache_read - cache_creation
        if uncached_input < 0:
            raise ValueError("LiteLLM response cache token details exceed prompt_tokens")
        reasoning_tokens = _optional_int(
            completion_details.get("reasoning_tokens", usage.get("reasoning_tokens")),
            "reasoning_tokens",
        )

        return LLMResult(
            text=text,
            provider=self.provider,
            model=response_model,
            usage=LLMUsage(
                input_tokens=uncached_input,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                cache_read_input_tokens=cache_read,
                cache_creation_input_tokens=cache_creation,
            ),
            tool_calls=tool_calls,
        )
