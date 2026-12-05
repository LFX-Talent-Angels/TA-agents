"""Tests for W1.5 parallel per-suite phrasing and API suite warm-up."""

from __future__ import annotations

import threading
import time

from fastapi.testclient import TestClient

from talent_angels.api.app import create_app
from talent_angels.assistant.llm_call import collect_stages
from talent_angels.assistant.planning import build_plan_for_capability
from talent_angels.assistant.turn import TurnOutcome
from talent_angels.contracts import AgentResult, NodeRef
from talent_angels.llm import LLMResult, LLMUsage, Message
from talent_angels.llm.protocol import turn_deadline
from talent_angels.runlog import GenAIUsage, ResultSummary, RunLogRecord
from talent_angels.session.kernel import _from_outcome
from talent_angels.session.models import SessionState
from tests.fakes.suite import fake_registry


class _ParallelRealClient:
    provider = "litellm"
    model = "fake-parallel-model"

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def complete(self, messages: list[Message], **_kwargs: object) -> LLMResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(0.05)
            del messages
            # Return grounded text naming the title in the card so grounding keeps it.
            title = "software developer"
            return LLMResult(
                text=f"{title} is listed here.",
                provider=self.provider,
                model=self.model,
                usage=LLMUsage(input_tokens=5, output_tokens=5),
            )
        finally:
            with self._lock:
                self.active -= 1


def _outcome_two_suites() -> TurnOutcome:
    node_a = NodeRef(
        id="esco:occ:1",
        suite="esco",
        source="esco",
        source_id="urn:1",
        kind="Occupation",
        pref_label="software developer",
    )
    node_b = NodeRef(
        id="onet:occ:1",
        suite="onet",
        source="onet",
        source_id="urn:2",
        kind="Occupation",
        pref_label="software developer",
    )
    amb_c = NodeRef(
        id="bls:occ:1",
        suite="bls",
        source="bls",
        source_id="urn:3",
        kind="Occupation",
        pref_label="Software Developers",
    )
    r_a = AgentResult(capability="locate", suite="esco", nodes=[node_a])
    r_b = AgentResult(capability="locate", suite="onet", nodes=[node_b])
    r_c = AgentResult(capability="locate", suite="bls", nodes=[amb_c], warnings=["ambiguous"])
    plan = build_plan_for_capability("locate", suites=("esco", "onet", "bls"))
    record = RunLogRecord(
        suite="esco,onet,bls",
        plan=["locate"],
        question="software developer",
        gen_ai=GenAIUsage(),
        result=ResultSummary(capability="locate"),
    )
    return TurnOutcome(
        capability="locate",
        plan=plan,
        result=r_a,
        answer="",
        record=record,
        results=(r_a, r_b, r_c),
    )


def test_parallel_phrasing_runs_concurrently_and_collects_stages() -> None:
    client = _ParallelRealClient()
    state = SessionState(session_id="s1")
    with turn_deadline(10.0), collect_stages() as stages:
        reply = _from_outcome(
            state,
            _outcome_two_suites(),
            question="software developer",
            llm_client=client,  # type: ignore[arg-type]
        )
    assert client.max_active >= 2
    assert len(stages) == 2
    assert "## ESCO" in reply.text and "## O*NET" in reply.text
    assert reply.text.index("## ESCO") < reply.text.index("## O*NET")


def test_api_lifespan_warms_reachable_suites() -> None:
    reg = fake_registry()
    with TestClient(create_app(registry=reg)) as client:
        thread = client.app.state.warmup_thread  # type: ignore[union-attr]
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert client.get("/v1/health").status_code == 200
