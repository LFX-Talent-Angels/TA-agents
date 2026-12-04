"""A job-like title must not resolve to a tool that shares its name ("chef" -> the software).

O*NET's unfiltered search returns "Chef" (Software, 0.85) alone, although "Chefs and Head Cooks"
(Occupation) matches at 0.9 by alias when searched by kind. Evidence for the report to
ta-taxonomies; `locate` offers the occupation first meanwhile.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from talent_angels.skills.locate.resolve import locate


@dataclass
class _Node:
    id: str
    kind: str
    label: str
    source: str = "onet"
    source_id: str = ""
    properties: dict[str, object] = field(default_factory=dict)


@dataclass
class _Cand:
    node: _Node
    confidence: float
    method: str


@dataclass
class _Res:
    candidates: list[_Cand]
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


SOFT = _Node("onet:software:chef", "Software", "Chef")
JOB = _Node("onet:occupation:35-1011.00", "Occupation", "Chefs and Head Cooks")


class _Suite:
    def __init__(self, job_conf: float) -> None:
        self.job_conf = job_conf
        self.calls: list[str | None] = []

    def search_nodes(self, text: str, kind: str | None = None) -> _Res:
        self.calls.append(kind)
        if kind == "occupation":
            return _Res([_Cand(JOB, self.job_conf, "exact_alt")], ["onet:search:exact_alt:chef"])
        return _Res([_Cand(SOFT, 0.85, "casefold_pref")], ["onet:search:casefold_pref:chef"])


def test_an_occupation_that_matches_as_well_leads_the_tool() -> None:
    suite = _Suite(job_conf=0.9)
    found = locate(suite, "onet", "chef")
    assert [n.id for n in found.nodes] == [JOB.id, SOFT.id]
    assert found.confidence == 0.9
    assert suite.calls == [None, "occupation"]


def test_a_weaker_occupation_does_not_displace_the_tool() -> None:
    found = locate(_Suite(job_conf=0.7), "onet", "chef")
    assert [n.id for n in found.nodes] == [SOFT.id]


def test_an_explicit_kind_is_left_alone() -> None:
    suite = _Suite(job_conf=0.9)
    assert [n.id for n in locate(suite, "onet", "chef", kind="software").nodes] == [SOFT.id]
    assert suite.calls == ["software"]
