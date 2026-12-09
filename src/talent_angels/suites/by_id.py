"""A suite that also answers a node ID as an exact hit.

Every caller that turns a name into a node (locate, chat, pathfind, roadmap, map's route mode,
connect, discover, tagging) goes through `registry.open(name).suite.search_nodes`. Wrapping the
suite there gives all of them one rule: a suite-scoped ID (`bls:occupation:35-1011`) is the node
itself, with confidence 1.0, never a text search for the ID's characters. The rule lives here, not
in each caller, and not in `ta-taxonomies` (its `search_nodes` only reads names).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from talent_angels.skills.connect.reveal import NeighborResult, TaxonomyNode
from talent_angels.skills.locate.resolve import SearchResult
from talent_angels.suites.protocol import SuiteTools
from talent_angels.suites.schema import SuiteSchema

ID_CONFIDENCE = 1.0
ID_METHOD = "id"


@dataclass(frozen=True)
class _Candidate:
    node: TaxonomyNode
    confidence: float = ID_CONFIDENCE
    method: str = ID_METHOD


@dataclass(frozen=True)
class _Hit:
    candidates: tuple[_Candidate, ...]
    evidence: tuple[str, ...]
    warnings: tuple[str, ...] = field(default=())

    @property
    def nodes(self) -> tuple[TaxonomyNode, ...]:
        return tuple(c.node for c in self.candidates)


class IdLookupSuite:
    """Transparent wrapper: `search_nodes("<suite>:<kind>:<id>")` is an exact lookup."""

    def __init__(self, suite: SuiteTools, name: str) -> None:
        self._suite = suite
        self._prefix = f"{name}:"
        self._name = name

    @property
    def inner(self) -> SuiteTools:
        """The wrapped suite, for callers that look at its concrete type (the cache)."""
        return self._suite

    @property
    def suite_schema(self) -> SuiteSchema:
        return self._suite.suite_schema

    def search_nodes(self, text: str, kind: str | None = None) -> SearchResult:
        node_id = text.strip()
        if node_id.startswith(self._prefix) and not any(ch.isspace() for ch in node_id):
            # One neighbour fetch returns the node itself (with its published facts) among the
            # results. It goes through the suite's own cache, so a later Connect reuses it.
            found = self._suite.get_neighbors(node_id)
            node = next((n for n in found.nodes if n.id == node_id), None)
            if node is not None:
                return _Hit((_Candidate(node),), (f"{self._name}:search:id:{node_id}",))
        return self._suite.search_nodes(text, kind=kind)

    def get_neighbors(self, node_id: str, rel_types: list[str] | None = None) -> NeighborResult:
        return self._suite.get_neighbors(node_id, rel_types)

    def __getattr__(self, name: str) -> Any:
        # search_group, enumerate_paths, score_paths, ...: whatever the concrete suite offers.
        return getattr(self._suite, name)
