"""LLM layer tests — stub client behavior and provider factory selection."""

import pytest

from talent_angels.llm import Message, get_llm_client
from talent_angels.llm.factory import get_answer_mode
from talent_angels.llm.litellm_client import LiteLLMClient
from talent_angels.llm.stub_client import StubLLMClient


def test_stub_client_echoes_last_user_message_with_zero_usage() -> None:
    client = StubLLMClient()
    messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="software developer"),
    ]

    result = client.complete(messages)

    assert result.text == "software developer"
    assert result.provider == "none"
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0


def test_stub_client_handles_no_user_message() -> None:
    client = StubLLMClient()
    result = client.complete([Message(role="system", content="system only")])
    assert result.text == ""


def test_answer_mode_defaults_to_structured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANSWER_MODE", raising=False)
    assert get_answer_mode() == "structured"


def test_answer_mode_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANSWER_MODE", "natural")
    assert get_answer_mode() == "natural"


def test_factory_defaults_to_stub_when_provider_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    client = get_llm_client()
    assert isinstance(client, StubLLMClient)
    assert client.provider == "none"


def test_factory_returns_stub_for_explicit_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")
    client = get_llm_client()
    assert isinstance(client, StubLLMClient)


def test_factory_rejects_unsupported_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "not-a-real-provider")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        get_llm_client()


def test_factory_reasoning_enabled_override_beats_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL", "anthropic/claude-test")
    monkeypatch.setenv("LLM_REASONING_ENABLED", "true")

    # The env says reasoning on; tagging's explicit `False` must win (fixed
    # `max_tokens` + reasoning tokens can truncate a model-step JSON reply).
    client = get_llm_client(reasoning_enabled=False)
    assert isinstance(client, LiteLLMClient)
    assert client.reasoning_enabled is False

    # `None` (the default) keeps today's env-driven behaviour.
    client_default = get_llm_client()
    assert isinstance(client_default, LiteLLMClient)
    assert client_default.reasoning_enabled is True


def test_factory_requires_model_for_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(ValueError, match="LLM_MODEL must be set"):
        get_llm_client()


def test_factory_requires_api_key_for_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="requires LLM_API_KEY or ANTHROPIC_API_KEY"):
        get_llm_client()


def test_factory_requires_model_for_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    with pytest.raises(ValueError, match="LLM_MODEL must be set"):
        get_llm_client()


def test_factory_requires_openrouter_key_for_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL", "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ValueError, match="require OPENROUTER_API_KEY"):
        get_llm_client()


def test_factory_returns_litellm_for_openrouter_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL", "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("LLM_REASONING_ENABLED", "true")

    client = get_llm_client()

    assert isinstance(client, LiteLLMClient)
    assert client.provider == "litellm"
    assert client.model == "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
    assert client.reasoning_enabled is True


def test_factory_rejects_openrouter_key_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL", "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ADD_REPLACEMENT_KEY_HERE")

    with pytest.raises(ValueError, match="require OPENROUTER_API_KEY"):
        get_llm_client()


def test_factory_reads_role_models_with_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL", "azure_ai/claude-sonnet-4-6")
    monkeypatch.delenv("LLM_MODEL_INTENT", raising=False)
    monkeypatch.delenv("LLM_MODEL_ANSWER", raising=False)

    assert get_llm_client(role="intent").model == "azure_ai/claude-sonnet-4-6"
    assert get_llm_client(role="answer").model == "azure_ai/claude-sonnet-4-6"

    monkeypatch.setenv("LLM_MODEL_INTENT", "openai/gpt-4o-mini")
    monkeypatch.setenv("LLM_MODEL_ANSWER", "azure_ai/claude-haiku-4-5")
    assert get_llm_client(role="default").model == "azure_ai/claude-sonnet-4-6"
    assert get_llm_client(role="intent").model == "openai/gpt-4o-mini"
    assert get_llm_client(role="answer").model == "azure_ai/claude-haiku-4-5"

    # Empty strings fall back to LLM_MODEL.
    monkeypatch.setenv("LLM_MODEL_INTENT", "   ")
    assert get_llm_client(role="intent").model == "azure_ai/claude-sonnet-4-6"
