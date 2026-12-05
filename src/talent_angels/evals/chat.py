"""Chat golden-set evaluation runner (`POST /v1/chat` path, one fresh session per line)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Literal

from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from talent_angels.api.app import create_app
from talent_angels.assistant.llm_call import observe_stages
from talent_angels.env import load_local_dotenv
from talent_angels.runlog import StageUsage
from talent_angels.suites import SuiteRegistry, SuiteRuntime, default_suite_registry
from talent_angels.suites.schema import SuiteSchema

DEFAULT_GOLDEN_PATH = Path("tests/evals/chat_golden.jsonl")
DEFAULT_OUT_DIR = Path("evals-out")


class GoldenCase(BaseModel):
    """One golden question in ``tests/evals/chat_golden.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    attachment: str | None = None
    expect_level: Literal[0, 1, 2, 3]
    expect_capability: str = Field(min_length=1)
    max_model_calls: int = Field(ge=0)
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)


class CaseEvalResult(BaseModel):
    id: str
    text: str
    expect_level: int
    expect_capability: str
    max_model_calls: int
    chosen_capability: str | None = None
    response_kind: str | None = None
    level: int | None = None
    understand_by: str | None = None
    model_calls: int = 0
    provider_calls: int = 0
    failed_calls: int = 0
    latency_ms: float = 0.0
    status_code: int = 200
    passed: bool = False
    failures: list[str] = Field(default_factory=list)
    reply_excerpt: str = ""
    stages: list[dict[str, Any]] = Field(default_factory=list)


class ChatEvalReport(BaseModel):
    mode: Literal["stub", "live"]
    timestamp: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    total_model_calls: int
    total_provider_calls: int
    total_failed_calls: int
    p50_latency_ms: float
    p95_latency_ms: float
    results: list[CaseEvalResult]


def load_golden_cases(path: Path = DEFAULT_GOLDEN_PATH) -> list[GoldenCase]:
    """Load and validate every non-empty line from ``chat_golden.jsonl``."""
    cases: list[GoldenCase] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            cases.append(GoldenCase.model_validate_json(stripped))
        except Exception as exc:
            raise ValueError(f"{path}:{lineno}: invalid golden case: {exc}") from exc
    return cases


@dataclass
class _StubNode:
    id: str
    kind: str
    label: str
    source: str
    source_id: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StubCandidate:
    node: _StubNode
    confidence: float
    method: str


@dataclass
class _StubEdge:
    type: str
    from_id: str
    to_id: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class _StubPath:
    node_ids: list[str]
    edges: list[_StubEdge]


@dataclass
class _StubToolResult:
    candidates: list[_StubCandidate] = field(default_factory=list)
    nodes: list[_StubNode] = field(default_factory=list)
    edges: list[_StubEdge] = field(default_factory=list)
    paths: list[_StubPath] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    pruning: Any = None


_STUB_SCHEMA = SuiteSchema(
    skill_rel_types=("HAS_SKILL", "USES_SOFTWARE"),
    optional_rel_values=frozenset({"optional", "transferable"}),
    group_rel_type="CLASSIFIED_UNDER",
    group_node_kinds=frozenset({"ISCOGroup", "isco group"}),
)


class _StubSuite:
    """Minimal offline suite for ``--stub`` eval runs without Neo4j."""

    def __init__(self, suite_name: str = "esco") -> None:
        self.name = suite_name
        self._nodes: dict[str, _StubNode] = {
            "chef": _StubNode(
                id=f"{suite_name}:occupation:chef",
                kind="Occupation",
                label="chef",
                source=suite_name,
                source_id="urn:stub:chef",
            ),
            "software developer": _StubNode(
                id=f"{suite_name}:occupation:software-developer",
                kind="Occupation",
                label="software developer",
                source=suite_name,
                source_id="urn:stub:software-developer",
                properties={"median_wage_annual": 130000, "wage_period": "May 2025"},
            ),
            "web developer": _StubNode(
                id=f"{suite_name}:occupation:web-developer",
                kind="Occupation",
                label="web developer",
                source=suite_name,
                source_id="urn:stub:web-developer",
            ),
            "data analyst": _StubNode(
                id=f"{suite_name}:occupation:data-analyst",
                kind="Occupation",
                label="data analyst",
                source=suite_name,
                source_id="urn:stub:data-analyst",
            ),
            "data scientist": _StubNode(
                id=f"{suite_name}:occupation:data-scientist",
                kind="Occupation",
                label="data scientist",
                source=suite_name,
                source_id="urn:stub:data-scientist",
            ),
            "nurse": _StubNode(
                id=f"{suite_name}:occupation:nurse",
                kind="Occupation",
                label="nurse",
                source=suite_name,
                source_id="urn:stub:nurse",
            ),
            "midwife": _StubNode(
                id=f"{suite_name}:occupation:midwife",
                kind="Occupation",
                label="midwife",
                source=suite_name,
                source_id="urn:stub:midwife",
            ),
            "python": _StubNode(
                id=f"{suite_name}:skill:python",
                kind="Skill",
                label="Python",
                source=suite_name,
                source_id="urn:stub:python",
            ),
            "sql": _StubNode(
                id=f"{suite_name}:skill:sql",
                kind="Skill",
                label="SQL",
                source=suite_name,
                source_id="urn:stub:sql",
            ),
            "statistics": _StubNode(
                id=f"{suite_name}:skill:statistics",
                kind="Skill",
                label="statistics",
                source=suite_name,
                source_id="urn:stub:statistics",
            ),
            "marketing principles": _StubNode(
                id=f"{suite_name}:skill:marketing-principles",
                kind="Skill",
                label="marketing principles",
                source=suite_name,
                source_id="urn:stub:marketing-principles",
            ),
            "machine learning": _StubNode(
                id=f"{suite_name}:skill:machine-learning",
                kind="Skill",
                label="machine learning",
                source=suite_name,
                source_id="urn:stub:machine-learning",
            ),
            "use object-oriented programming": _StubNode(
                id="esco:skill:5b9cde20-f1b9-4adc-bfb3-dbf70b14138d",
                kind="Skill",
                label="use object-oriented programming",
                source="esco",
                source_id="http://data.europa.eu/esco/skill/5b9cde20-f1b9-4adc-bfb3-dbf70b14138d",
            ),
        }

    @property
    def suite_schema(self) -> SuiteSchema:
        return _STUB_SCHEMA

    def search_nodes(self, text: str, kind: str | None = None) -> _StubToolResult:
        del kind
        key = text.strip().casefold()
        for node in self._nodes.values():
            if node.id.casefold() == key or node.label.casefold() == key:
                return _StubToolResult(
                    candidates=[_StubCandidate(node=node, confidence=0.95, method="exact_pref")],
                    nodes=[node],
                    evidence=[f"{self.name}:search:exact_pref:{node.label}"],
                )
        if key == "software developers":
            node = self._nodes["software developer"]
            return _StubToolResult(
                candidates=[_StubCandidate(node=node, confidence=0.9, method="exact_alt")],
                nodes=[node],
                evidence=[f"{self.name}:search:exact_alt:{node.label}"],
            )
        return _StubToolResult(
            warnings=["not_found"], evidence=[f"{self.name}:search:not_found:{text}"]
        )

    def get_neighbors(self, node_id: str, rel_types: list[str] | None = None) -> _StubToolResult:
        del rel_types
        node = next((n for n in self._nodes.values() if n.id == node_id), None)
        if node is None:
            return _StubToolResult(warnings=["node_not_found"])
        skill = self._nodes["python"]
        if node.id == skill.id:
            return _StubToolResult(
                nodes=[node], edges=[], evidence=[f"{self.name}:neighbors:{node_id}"]
            )
        edge = _StubEdge(
            type="HAS_SKILL",
            from_id=node.id,
            to_id=skill.id,
            properties={"relation_type": "essential"},
        )
        return _StubToolResult(
            nodes=[node, skill],
            edges=[edge],
            evidence=[f"{self.name}:neighbors:{node_id}"],
        )

    def enumerate_paths(
        self,
        from_id: str,
        to_id: str,
        *,
        max_depth: int = 4,
        max_paths: int = 20,
    ) -> _StubToolResult:
        del max_depth, max_paths
        start = next((n for n in self._nodes.values() if n.id == from_id), None)
        end = next((n for n in self._nodes.values() if n.id == to_id), None)
        if start is None or end is None:
            return _StubToolResult(warnings=["node_not_found"])
        if from_id == to_id:
            return _StubToolResult(nodes=[start], warnings=["same_start_and_target"])
        edge = _StubEdge(type="REQUIRES", from_id=start.id, to_id=end.id)
        return _StubToolResult(
            nodes=[start, end],
            edges=[edge],
            paths=[_StubPath(node_ids=[start.id, end.id], edges=[edge])],
            evidence=[f"{self.name}:paths:{from_id}:{to_id}"],
        )


def offline_stub_registry() -> SuiteRegistry:
    """Offline multi-suite stub registry for ``--stub`` runs without Neo4j."""

    def make(name: str) -> Any:
        suite = _StubSuite(name)

        @contextmanager
        def _open() -> Iterator[SuiteRuntime]:
            yield SuiteRuntime(name=name, suite=suite, health_check=lambda: True)

        return _open

    return SuiteRegistry(
        {name: make(name) for name in ("esco", "onet", "sfia", "bls", "jobtech")},
        default="esco",
    )


def _evaluate_case(
    case: GoldenCase,
    *,
    status_code: int,
    body: dict[str, Any],
    stages: list[StageUsage],
    provider_calls: int,
    failed_calls: int,
    latency_ms: float,
) -> CaseEvalResult:
    text = str(body.get("text") or "")
    folded = text.casefold()
    model_calls = sum(s.calls for s in stages)
    failures: list[str] = []
    if status_code != 200:
        failures.append(f"HTTP {status_code}")
    for needle in case.must_contain:
        if needle.casefold() not in folded:
            failures.append(f"missing {needle!r}")
    for needle in case.must_not_contain:
        if needle.casefold() in folded:
            failures.append(f"forbidden {needle!r}")
    if model_calls > case.max_model_calls:
        failures.append(f"model_calls {model_calls} > {case.max_model_calls}")

    return CaseEvalResult(
        id=case.id,
        text=case.text,
        expect_level=case.expect_level,
        expect_capability=case.expect_capability,
        max_model_calls=case.max_model_calls,
        chosen_capability=body.get("capability"),
        response_kind=body.get("kind"),
        level=body.get("level"),
        understand_by=body.get("understand_by"),
        model_calls=model_calls,
        provider_calls=provider_calls,
        failed_calls=failed_calls,
        latency_ms=round(latency_ms, 1),
        status_code=status_code,
        passed=not failures,
        failures=failures,
        reply_excerpt=text[:240].replace("\n", " "),
        stages=[
            {
                "stage": s.stage,
                "model": s.response_model,
                "calls": s.calls,
                "latency_ms": round(s.latency_ms, 1),
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "reasoning_tokens": s.reasoning_tokens,
            }
            for s in stages
        ],
    )


def run_chat_eval(
    cases: Sequence[GoldenCase],
    *,
    live: bool = False,
    registry: SuiteRegistry | None = None,
) -> ChatEvalReport:
    """Run ``cases`` through ``POST /v1/chat`` (one fresh session per line)."""
    saved_env = dict(os.environ)
    results: list[CaseEvalResult] = []
    try:
        with tempfile.TemporaryDirectory(prefix="ta-chat-eval-") as tmp:
            os.environ["TA_AGENTS_HOME"] = str(Path(tmp) / "home")
            os.environ["TA_TAG_ROOT"] = str(Path(tmp) / "tag")
            os.environ["TA_AUTH_MODE"] = "none"
            if live:
                load_local_dotenv()
            else:
                os.environ["LLM_PROVIDER"] = "none"
                os.environ["ANSWER_MODE"] = "structured"

            active_registry = registry or (
                default_suite_registry() if live else offline_stub_registry()
            )
            app = create_app(registry=active_registry)
            with TestClient(app, client=("127.0.0.1", 50000)) as client:
                if live and getattr(app.state, "llm_error", None):
                    raise RuntimeError(f"Live LLM unavailable: {app.state.llm_error}")
                if live and getattr(app.state.llm_client, "provider", "none") == "none":
                    raise RuntimeError("Live eval requested, but LLM_PROVIDER resolved to 'none'")

                # Instrument underlying LiteLLM completion calls to count failed/retried calls.
                call_lock = threading.Lock()
                provider_counter = {"calls": 0, "failed": 0}
                llm = app.state.llm_client
                orig_completion = getattr(llm, "_completion", None)
                if callable(orig_completion):

                    def _counted_completion(*args: Any, **kwargs: Any) -> Any:
                        with call_lock:
                            provider_counter["calls"] += 1
                        try:
                            return orig_completion(*args, **kwargs)
                        except Exception:
                            with call_lock:
                                provider_counter["failed"] += 1
                            raise

                    llm._completion = _counted_completion

                for case in cases:
                    case_stages: list[StageUsage] = []
                    with call_lock:
                        before_provider = provider_counter["calls"]
                        before_failed = provider_counter["failed"]
                    started = perf_counter()
                    with observe_stages(case_stages.append):
                        resp = client.post("/v1/chat", json={"text": case.text})
                    elapsed_ms = (perf_counter() - started) * 1000
                    with call_lock:
                        delta_provider = provider_counter["calls"] - before_provider
                        delta_failed = provider_counter["failed"] - before_failed

                    body = (
                        resp.json()
                        if resp.headers.get("content-type", "").startswith("application/json")
                        else {}
                    )
                    results.append(
                        _evaluate_case(
                            case,
                            status_code=resp.status_code,
                            body=body,
                            stages=case_stages,
                            provider_calls=delta_provider,
                            failed_calls=delta_failed,
                            latency_ms=elapsed_ms,
                        )
                    )
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    latencies = sorted(r.latency_ms for r in results)
    p50 = float(median(latencies)) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, max(0, int(round(0.95 * (len(latencies) - 1)))))
    p95 = float(latencies[p95_idx]) if latencies else 0.0
    passed_count = sum(1 for r in results if r.passed)
    total = len(results)
    return ChatEvalReport(
        mode="live" if live else "stub",
        timestamp=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        total=total,
        passed=passed_count,
        failed=total - passed_count,
        pass_rate=round(passed_count / total, 4) if total else 0.0,
        total_model_calls=sum(r.model_calls for r in results),
        total_provider_calls=sum(r.provider_calls for r in results),
        total_failed_calls=sum(r.failed_calls for r in results),
        p50_latency_ms=round(p50, 1),
        p95_latency_ms=round(p95, 1),
        results=results,
    )


def format_report_table(report: ChatEvalReport) -> str:
    """Render a compact ASCII summary table for terminal output."""
    header = (
        f"Chat Eval ({report.mode}) — {report.passed}/{report.total} passed "
        f"({report.pass_rate * 100:.1f}%), model_calls={report.total_model_calls}, "
        f"provider_calls={report.total_provider_calls}, failed_calls={report.total_failed_calls}, "
        f"p50={report.p50_latency_ms:.1f}ms, p95={report.p95_latency_ms:.1f}ms"
    )
    cols = (
        f"{'ID':<26} {'EXP_CAP':<12} {'GOT_CAP':<12} {'LVL':>3} "
        f"{'CALLS':>7} {'FAIL':>4} {'MS':>7} {'OK':<4} {'NOTE'}"
    )
    rows = [header, "-" * len(cols), cols, "-" * len(cols)]
    for r in report.results:
        got_cap = r.chosen_capability or r.response_kind or "-"
        lvl = "-" if r.level is None else str(r.level)
        calls = f"{r.model_calls}/{r.max_model_calls}"
        ok = "PASS" if r.passed else "FAIL"
        note = "; ".join(r.failures) if r.failures else ""
        rows.append(
            f"{r.id:<26} {r.expect_capability:<12} {got_cap:<12} {lvl:>3} "
            f"{calls:>7} {r.failed_calls:>4} {r.latency_ms:>7.1f} {ok:<4} {note}"
        )
    return "\n".join(rows)


def write_report(report: ChatEvalReport, out_path: Path | None = None) -> Path:
    """Write JSON report to ``evals-out/chat-<timestamp>.json`` (or ``out_path``)."""
    target = out_path or (DEFAULT_OUT_DIR / f"chat-{report.timestamp}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target
