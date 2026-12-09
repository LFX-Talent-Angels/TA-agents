"""Time one LLM completion and record it as a run-log stage.

The single entry point for model calls: every call is metered here, and every
provider failure leaves here as :class:`~talent_angels.llm.LLMError`.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from talent_angels.llm import Effort, LLMClient, LLMError, LLMResult, Message
from talent_angels.llm.protocol import seconds_left, turn_cancelled
from talent_angels.runlog import StageUsage

#: Stage names of phrasing calls made *after* a turn's record is built (TUI).
PHRASING_STAGES = frozenset({"phrase", "synthesize"})


class _Stages(list[StageUsage]):
    """The calls of one context, and whether a model's phrasing was thrown away for the template."""

    phrasing_rejected = False


_SINK: ContextVar[_Stages | None] = ContextVar("llm_stage_sink", default=None)
_OBSERVERS_LOCK = threading.Lock()
_OBSERVERS: list[Callable[[StageUsage], None]] = []


@contextmanager
def observe_stages(callback: Callable[[StageUsage], None]) -> Iterator[None]:
    """Subscribe to every ``StageUsage`` recorded across threads (used by evals)."""
    with _OBSERVERS_LOCK:
        _OBSERVERS.append(callback)
    try:
        yield
    finally:
        with _OBSERVERS_LOCK:
            if callback in _OBSERVERS:
                _OBSERVERS.remove(callback)


@contextmanager
def collect_stages() -> Iterator[_Stages]:
    """Collect every metered call made in this context (and copies of it).

    Lets an edge account for calls that happen outside ``run_turn`` — the
    TUI's phrasing — so the run-log's token and cost totals are complete.
    """
    sink = _Stages()
    token = _SINK.set(sink)
    try:
        yield sink
    finally:
        _SINK.reset(token)


def mark_phrasing_rejected() -> None:
    """The model's wording failed a check and the fixed template answers: say so to the edge."""
    sink = _SINK.get()
    if sink is not None:
        sink.phrasing_rejected = True


def _accepts_effort(complete_fn: Callable[..., object]) -> bool:
    try:
        params = inspect.signature(complete_fn).parameters
    except (TypeError, ValueError):
        return False
    return "effort" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def measure_complete(
    client: LLMClient,
    messages: list[Message],
    *,
    stage: str,
    tools: list[dict[str, object]] | None = None,
    effort: Effort = "none",
) -> tuple[LLMResult, StageUsage]:
    left = seconds_left()
    if turn_cancelled():
        raise LLMError(f"{stage}: turn cancelled")
    if left is not None and left <= 1.0:
        # Past the turn's deadline: the caller's code fallback answers instead.
        raise LLMError(f"{stage}: turn deadline passed")
    started = perf_counter()
    call_kwargs: dict[str, object] = {}
    if tools is not None:
        call_kwargs["tools"] = tools
    if effort != "none" and _accepts_effort(client.complete):
        call_kwargs["effort"] = effort
    try:
        result = client.complete(messages, **call_kwargs)  # type: ignore[arg-type]
    except LLMError:
        raise
    except Exception as exc:  # noqa: BLE001 — every provider failure becomes one type
        raise LLMError(f"{stage}: {type(exc).__name__}: {exc}") from exc
    latency_ms = (perf_counter() - started) * 1000
    usage = result.usage
    stage_usage = StageUsage(
        stage=stage,
        provider_name=result.provider,
        request_model=getattr(client, "model", "") or "",
        response_model=result.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_creation_input_tokens=usage.cache_creation_input_tokens,
        latency_ms=latency_ms,
        calls=1,
    )
    sink = _SINK.get()
    if sink is not None:
        sink.append(stage_usage)
    with _OBSERVERS_LOCK:
        observers = list(_OBSERVERS)
    for observer in observers:
        observer(stage_usage)
    return result, stage_usage
