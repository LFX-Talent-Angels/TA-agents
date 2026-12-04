"""Locate skill: free text -> node candidates + confidence (ARCHITECTURE.md).

A skill is a passive procedure, not an agent — it never decides the plan or
talks to the user (rule #3, ARCHITECTURE.md). This module only converts a
suite tool's `search_nodes` result (deterministic; confidence policy owned by
the suite, see `ta_taxonomies.suites.esco.config`) into TA-agents'
`AgentResult`. It never invents or adjusts confidence itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from talent_angels.contracts import AgentResult, EvidencePointer, NodeRef


class TaxonomyNode(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def label(self) -> str: ...

    @property
    def source(self) -> str: ...

    @property
    def source_id(self) -> str: ...

    @property
    def properties(self) -> Mapping[str, object]: ...


class SearchCandidate(Protocol):
    @property
    def node(self) -> TaxonomyNode: ...

    @property
    def confidence(self) -> float: ...

    # The match rule the confidence stands for (exact_pref, contains, ...).
    # Locate folds it away into a single turn-level confidence; the MCP edge
    # hands it to the client, which has no other way to read the number.
    @property
    def method(self) -> str: ...


class SearchResult(Protocol):
    @property
    def candidates(self) -> Sequence[SearchCandidate]: ...

    @property
    def evidence(self) -> Sequence[str]: ...

    @property
    def warnings(self) -> Sequence[str]: ...


class SearchableSuite(Protocol):
    """The slice of the suite contract Locate needs — any suite qualifies."""

    def search_nodes(self, text: str, kind: str | None = None) -> SearchResult: ...


#: Node properties carried onto ``NodeRef.facts``: the published facts a suite
#: puts on a node (today BLS's Employment Projections), so a card can state
#: pay or outlook from the graph instead of from the model's memory.
FACT_KEYS: tuple[str, ...] = (
    "ssyk_code",
    "median_wage_annual",
    "wage_period",
    "employment_change_pct",
    "openings_annual",
    "projection_cycle",
    "projection_code",
    "projection_aggregate",
    "entry_education",
    "work_experience",
    "job_training",
)


def node_ref(node: TaxonomyNode, suite: str) -> NodeRef:
    alt_labels = cast(Sequence[str], node.properties.get("alt_labels") or ())
    raw_description = node.properties.get("description")
    description = raw_description.strip() if isinstance(raw_description, str) else None
    return NodeRef(
        id=node.id,
        suite=suite,
        source=node.source,
        source_id=node.source_id,
        kind=node.kind,
        pref_label=node.label,
        alt_labels=list(alt_labels),
        description=description or None,
        facts={
            key: value
            for key in FACT_KEYS
            if isinstance(value := node.properties.get(key), (str, int, float, bool))
        },
    )


#: Back-compat alias — `rank.py` and `connect/reveal.py` import this name.
_node_ref = node_ref


#: Kinds that name a tool or an activity, not a job. A job-like query ("chef") can match one of
#: them by label ("Chef" the software) and the suite then returns that alone, even when an
#: occupation matches at least as well by alias.
_TOOL_KINDS = frozenset({"software", "task", "tool", "technology"})


class _Merged:
    """Candidates and notes from two searches, in the order they should be offered."""

    def __init__(
        self,
        candidates: Sequence[SearchCandidate],
        evidence: Sequence[str],
        warnings: Sequence[str],
    ) -> None:
        self.candidates = candidates
        self.evidence = evidence
        self.warnings = warnings


def _occupation_first(suite: SearchableSuite, text: str, result: SearchResult) -> SearchResult:
    """When the best hit is a tool or task, offer an occupation that matches as well ahead of it.

    A suite whose first hit is not an occupation is searched once more for occupations only; if
    that finds one at least as confident, it leads and the tool hit follows. A job-like title
    never resolves to a tool silently. The suite keeps its own ambiguity warnings.
    """
    top = result.candidates[0] if result.candidates else None
    if top is None or top.node.kind.casefold() not in _TOOL_KINDS:
        return result
    try:
        jobs = suite.search_nodes(text, kind="occupation")
    except Exception:  # noqa: BLE001 - a suite that cannot filter by kind keeps its first answer
        return result
    lead = jobs.candidates[0] if jobs.candidates else None
    if lead is None or lead.confidence < top.confidence:
        return result
    seen = {c.node.id for c in jobs.candidates}
    rest = [c for c in result.candidates if c.node.id not in seen]
    return _Merged(
        [*jobs.candidates, *rest],
        [*jobs.evidence, *result.evidence],
        list(dict.fromkeys([*jobs.warnings, *result.warnings])),
    )


def locate(
    suite: SearchableSuite, suite_name: str, text: str, *, kind: str | None = None
) -> AgentResult:
    """Resolve free text to node candidates via `suite.search_nodes`.

    `suite_name` is passed separately (rather than read off `suite`) so this
    stays agnostic to how each suite implementation names itself.
    """
    result = suite.search_nodes(text, kind=kind)
    if kind is None:
        result = _occupation_first(suite, text, result)

    nodes = [_node_ref(candidate.node, suite_name) for candidate in result.candidates]
    confidence = result.candidates[0].confidence if result.candidates else None
    evidence = [EvidencePointer(suite=suite_name, pointer=pointer) for pointer in result.evidence]

    return AgentResult(
        capability="locate",
        suite=suite_name,
        nodes=nodes,
        edges=[],
        evidence=evidence,
        confidence=confidence,
        warnings=list(result.warnings),
    )
