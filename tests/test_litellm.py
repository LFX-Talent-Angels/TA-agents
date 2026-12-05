"""LiteLLM adapter tests without making provider requests."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from talent_angels.llm import LLMError, Message
from talent_angels.llm.litellm_client import (
    LOCAL_MODEL_COST_MAP_ENV,
    LiteLLMClient,
    _quiet_stdio,
    ensure_local_model_cost_map,
    reasoning_kwargs,
)
from talent_angels.llm.protocol import DEFAULT_LLM_TIMEOUT_SECONDS
from talent_angels.runlog import estimate_llm_cost_usd

MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"


class _Terminal:
    encoding = "utf-8"

    def __init__(self) -> None:
        self.text = ""

    def write(self, text: str) -> int:
        self.text += text
        return len(text)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return 1


def test_mute_hides_only_the_calling_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    target = _Terminal()
    monkeypatch.setattr(sys, "stdout", target)
    other_result: list[int] = []

    with _quiet_stdio():
        sys.stdout.write("hidden")
        assert sys.stdout.isatty() is True
        assert sys.stdout.fileno() == 1
        assert sys.stdout.encoding == "utf-8"
        thread = threading.Thread(target=lambda: other_result.append(sys.stdout.write("visible")))
        thread.start()
        thread.join()

    assert other_result == [7]
    assert target.text == "visible"
    assert sys.stdout is target


def test_overlapping_calls_restore_the_real_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two in-flight completions used to leave a stale wrapper installed forever."""
    target = _Terminal()
    monkeypatch.setattr(sys, "stdout", target)
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()

    def call_a() -> None:
        with _quiet_stdio():
            a_in.set()
            b_in.wait()
        a_out.set()

    def call_b() -> None:
        a_in.wait()
        with _quiet_stdio():
            b_in.set()
            a_out.wait()

    threads = [threading.Thread(target=call_a), threading.Thread(target=call_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sys.stdout is target


def test_litellm_maps_request_text_and_exclusive_usage_buckets() -> None:
    captured: dict[str, Any] = {}

    def complete(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Found it."},
                }
            ],
            "usage": {
                "prompt_tokens": 21,
                "completion_tokens": 13,
                "prompt_tokens_details": {"cached_tokens": 5},
                "cache_write_tokens": 2,
                "completion_tokens_details": {"reasoning_tokens": 8},
            },
        }

    client = LiteLLMClient(
        model=MODEL,
        reasoning_enabled=True,
        completion_fn=complete,
    )

    result = client.complete(
        [
            Message(role="system", content="Return only grounded facts."),
            Message(role="user", content="Find software developer."),
        ],
        effort="low",
    )

    assert captured == {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Return only grounded facts."},
            {"role": "user", "content": "Find software developer."},
        ],
        "max_tokens": 1024,
        "timeout": DEFAULT_LLM_TIMEOUT_SECONDS,
        "num_retries": 1,
        "temperature": 0,
        "drop_params": True,
        "extra_body": {"reasoning": {"enabled": True}},
    }
    assert result.text == "Found it."
    assert result.provider == "litellm"
    assert result.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert result.usage.input_tokens == 14
    assert result.usage.output_tokens == 13
    assert result.usage.cache_read_input_tokens == 5
    assert result.usage.cache_creation_input_tokens == 2
    assert result.usage.reasoning_tokens == 8

    cost = estimate_llm_cost_usd(
        result.usage,
        "priced-test-model",
        rate_card={
            "version": "test",
            "models": {
                "priced-test-model": {
                    "input_per_million": 1_000_000.0,
                    "output_per_million": 2_000_000.0,
                    "cache_read_per_million": 100_000.0,
                    "cache_write_5m_per_million": 1_250_000.0,
                }
            },
        },
    )
    assert cost.total == 43.0
    assert cost.llm == 47.0


def test_litellm_passes_ta_llm_key_and_base_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, object]] = []

    def complete(**kwargs: object) -> dict[str, object]:
        captured.append(dict(kwargs))
        return {
            "model": "custom/model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    client = LiteLLMClient(model="custom/model", completion_fn=complete)
    monkeypatch.delenv("TA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("TA_LLM_API_BASE", raising=False)
    client.complete([Message(role="user", content="hi")])
    assert "api_key" not in captured[0] and "api_base" not in captured[0]

    monkeypatch.setenv("TA_LLM_API_KEY", "ta-key")
    monkeypatch.setenv("TA_LLM_API_BASE", "http://localhost:9000/v1")
    client.complete([Message(role="user", content="hi")])
    assert captured[1]["api_key"] == "ta-key"
    assert captured[1]["api_base"] == "http://localhost:9000/v1"


def test_litellm_accepts_model_response_objects() -> None:
    class Response:
        def model_dump(self) -> dict[str, object]:
            return {
                "model": "actual-model",
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2},
            }

    def completion_fn(**_kwargs: object) -> object:
        return Response()

    result = LiteLLMClient(model=MODEL, completion_fn=completion_fn).complete(
        [Message(role="user", content="hello")]
    )

    assert result.text == "ok"
    assert result.model == "actual-model"
    assert result.usage.input_tokens == 1
    assert result.usage.output_tokens == 2


def test_litellm_maps_tool_calls() -> None:
    def complete(**kwargs: object) -> dict[str, object]:
        assert kwargs.get("tools")
        assert "tool_choice" not in kwargs
        assert "extra_body" not in kwargs
        return {
            "model": "actual-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "search_nodes",
                                    "arguments": '{"text":"software developer"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 4, "completion_tokens": 3},
        }

    result = LiteLLMClient(model=MODEL, completion_fn=complete).complete(
        [Message(role="user", content="skills?")],
        tools=[{"type": "function", "function": {"name": "search_nodes"}}],
    )

    assert result.text == ""
    assert result.tool_calls[0].name == "search_nodes"
    assert result.tool_calls[0].arguments == {"text": "software developer"}


def test_litellm_omits_reasoning_when_disabled() -> None:
    def complete(**kwargs: object) -> dict[str, object]:
        assert "reasoning" not in kwargs
        assert "extra_body" not in kwargs
        return {
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    result = LiteLLMClient(model=MODEL, completion_fn=complete).complete(
        [Message(role="user", content="hello")]
    )

    assert result.text == "ok"


def test_litellm_rejects_provider_error_choice() -> None:
    def complete(**_kwargs: object) -> dict[str, object]:
        return {
            "model": "actual-model",
            "choices": [
                {
                    "finish_reason": "error",
                    "message": {"content": "partial"},
                    "error": {"message": "upstream failed"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    with pytest.raises(RuntimeError, match="generation error"):
        LiteLLMClient(model=MODEL, completion_fn=complete).complete(
            [Message(role="user", content="hello")]
        )


@pytest.mark.parametrize(
    "response",
    [
        {"model": "actual-model", "choices": []},
        {
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        },
        {
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": "one", "completion_tokens": 2},
        },
    ],
)
def test_litellm_rejects_malformed_measurement_response(
    response: dict[str, object],
) -> None:
    with pytest.raises(LLMError, match="LiteLLM response"):
        LiteLLMClient(model=MODEL, completion_fn=lambda **_kwargs: response).complete(
            [Message(role="user", content="hello")]
        )


def test_litellm_rejects_provider_error_envelope() -> None:
    def complete(**_kwargs: object) -> dict[str, object]:
        return {
            "error": {"message": "upstream failed"},
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "partial"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    with pytest.raises(RuntimeError, match="generation error"):
        LiteLLMClient(model=MODEL, completion_fn=complete).complete(
            [Message(role="user", content="hello")]
        )


def test_litellm_rejects_cache_tokens_exceeding_prompt() -> None:
    def complete(**_kwargs: object) -> dict[str, object]:
        return {
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": 5},
            },
        }

    with pytest.raises(LLMError, match="cache token"):
        LiteLLMClient(model=MODEL, completion_fn=complete).complete(
            [Message(role="user", content="hello")]
        )


def test_ensure_local_model_cost_map_sets_litellm_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(LOCAL_MODEL_COST_MAP_ENV, raising=False)

    ensure_local_model_cost_map()

    assert os.environ[LOCAL_MODEL_COST_MAP_ENV].lower() == "true"


def test_litellm_complete_does_not_print_provider_list(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def complete(**_kwargs: object) -> dict[str, object]:
        print("Provider List: OpenAI, Anthropic")
        return {
            "model": "actual-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    result = LiteLLMClient(model=MODEL, completion_fn=complete).complete(
        [Message(role="user", content="hello")]
    )

    captured = capsys.readouterr()
    assert result.text == "ok"
    assert "Provider List" not in captured.out
    assert "Provider List" not in captured.err


def test_importing_litellm_uses_bundled_cost_map_without_network() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(src), env.get("PYTHONPATH", "")])
    env.pop(LOCAL_MODEL_COST_MAP_ENV, None)
    env.pop("OPENROUTER_API_KEY", None)
    env.pop("LLM_API_KEY", None)
    script = (
        "import httpx\n"
        "def _blocked(*_args, **_kwargs):\n"
        "    raise AssertionError('LiteLLM attempted a remote cost-map fetch')\n"
        "httpx.get = _blocked\n"
        "from talent_angels.llm.litellm_client import LiteLLMClient\n"
        "LiteLLMClient(model='openrouter/test-model')\n"
        # Public getter: the private `_cost_map_source_info` was renamed in litellm 1.111.
        "from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map_source_info\n"
        "info = get_model_cost_map_source_info()\n"
        "assert info['source'] == 'local'\n"
        "assert info['is_env_forced'] is True\n"
        "print('ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "ok" in completed.stdout


def test_openrouter_transform_forwards_reasoning_extra_body() -> None:
    ensure_local_model_cost_map()
    from litellm.llms.openrouter.chat.transformation import OpenrouterConfig

    body = OpenrouterConfig().transform_request(
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        messages=[{"role": "user", "content": "ping"}],
        optional_params={
            "max_tokens": 16,
            "extra_body": {"reasoning": {"enabled": True}},
        },
        litellm_params={},
        headers={},
    )

    assert body["reasoning"] == {"enabled": True}
    assert body["usage"] == {"include": True}
    assert body["max_tokens"] == 16


@pytest.mark.parametrize(
    ("model", "effort", "expected"),
    [
        (
            "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
            "low",
            {"extra_body": {"reasoning": {"enabled": True}}},
        ),
        (
            "azure_ai/claude-sonnet-4-6",
            "low",
            {
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "temperature": 1,
                "max_tokens": 2048,
            },
        ),
        (
            "anthropic/claude-sonnet-4-6",
            "high",
            {
                "thinking": {"type": "enabled", "budget_tokens": 4096},
                "temperature": 1,
                "max_tokens": 5120,
            },
        ),
        ("openai/gpt-4o-mini", "low", {}),
        ("gemini/gemini-2.5-flash", "low", {}),
        ("ollama/llama3.2", "low", {}),
        ("azure_ai/claude-sonnet-4-6", "none", {}),
    ],
)
def test_reasoning_kwargs_per_provider(
    model: str, effort: str, expected: dict[str, object]
) -> None:
    assert reasoning_kwargs(model, effort) == expected


def test_reasoning_rejection_is_remembered_and_warned_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[dict[str, object]] = []

    def complete(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        if "thinking" in kwargs:
            raise RuntimeError("thinking unsupported")
        return {
            "model": "azure_ai/claude-sonnet-4-6",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }

    client = LiteLLMClient(
        model="azure_ai/claude-sonnet-4-6",
        reasoning_enabled=True,
        completion_fn=complete,
    )
    with caplog.at_level("WARNING"):
        first = client.complete([Message(role="user", content="one")], effort="low")
        second = client.complete([Message(role="user", content="two")], effort="low")

    assert first.text == "ok" and second.text == "ok"
    # First turn: rejected with thinking, retried once without. Second turn: direct call, no retry.
    assert len(calls) == 3
    assert "thinking" in calls[0]
    assert "thinking" not in calls[1] and calls[1]["temperature"] == 0
    assert "thinking" not in calls[2] and calls[2]["temperature"] == 0
    warnings = [r for r in caplog.records if "rejected reasoning" in r.message]
    assert len(warnings) == 1


def test_effort_defaults_to_none_and_reasoning_enabled_is_a_ceiling() -> None:
    calls: list[dict[str, object]] = []

    def complete(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        return {
            "model": "azure_ai/claude-sonnet-4-6",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    # Ceiling enabled, default effort="none": no reasoning sent.
    enabled = LiteLLMClient(
        model="azure_ai/claude-sonnet-4-6", reasoning_enabled=True, completion_fn=complete
    )
    enabled.complete([Message(role="user", content="hi")])
    assert "thinking" not in calls[0]

    # Ceiling disabled, effort="low": ceiling wins, no reasoning sent.
    disabled = LiteLLMClient(
        model="azure_ai/claude-sonnet-4-6", reasoning_enabled=False, completion_fn=complete
    )
    disabled.complete([Message(role="user", content="hi")], effort="low")
    assert "thinking" not in calls[1]
