"""A suite-scoped node ID is an exact hit (confidence 1.0) in every capability.

The rule lives in `suites/by_id.py`, applied by `SuiteRegistry.open`, so locate, chat, connect,
pathfind, roadmap and map's route mode all get it from one place.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from talent_angels.api.app import create_app
from talent_angels.engine import run
from tests.fakes.suite import fake_registry

DEV = "fake:occupation:dev"
PYTHON = "fake:skill:python"


@pytest.fixture(autouse=True)
def _stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(registry=fake_registry())) as c:
        yield c


def _fake(name: str, payload: dict[str, object]) -> dict[str, object]:
    out = run(name, {**payload, "suites": ["fake"]}, registry=fake_registry()).output
    assert out is not None
    return out["suites"]["fake"]  # type: ignore[index, no-any-return]


def test_locate_takes_an_id_as_the_node_itself() -> None:
    out = run("locate", {"text": DEV, "suite": "fake"}, registry=fake_registry()).output
    assert out is not None
    (hit,) = out["candidates"]
    assert hit["node"]["id"] == DEV and hit["confidence"] == 1.0 and hit["method"] == "id"
    assert "ambiguous" not in out["warnings"]


def test_an_unknown_id_is_a_miss_not_a_text_search() -> None:
    out = run("locate", {"text": "fake:occupation:nope", "suite": "fake"}, registry=fake_registry())
    assert out.status == "no_result" and "not_found" in (out.output or {})["warnings"]


def test_another_suites_id_is_not_taken_as_this_suites_node() -> None:
    out = run("locate", {"text": "esco:occupation:dev", "suite": "fake"}, registry=fake_registry())
    assert out.status == "no_result"


def test_pathfind_resolves_ids_on_both_sides() -> None:
    part = _fake("pathfind", {"from": DEV, "to": DEV})
    assert part["status"] == "same_start_and_target"  # both sides resolved, never not_found


def test_map_route_mode_resolves_ids() -> None:
    part = _fake("map", {"route_from": DEV, "route_to": DEV})
    assert part["status"] == "no_route" and "not_found" not in part["warnings"]  # type: ignore[operator]


def test_roadmap_resolves_ids() -> None:
    part = _fake("roadmap", {"from": DEV, "to": DEV})
    assert part["status"] not in ("not_found", "ambiguous")


def test_a_plain_chat_line_that_is_an_id_finds_the_node(client: TestClient) -> None:
    body = client.post("/v1/chat", json={"text": DEV}).json()
    nodes = [n for r in body["results"] for n in r["nodes"]]
    assert [n["id"] for n in nodes if n["suite"] == "fake"] == [DEV]


def test_query_takes_an_id_and_connect_follows_it(client: TestClient) -> None:
    located = client.post("/v1/query", json={"question": DEV, "suite": "fake"}).json()
    assert [n["id"] for n in located["result"]["nodes"]] == [DEV]
    # The bound node lets the next turn ask for its skills, as after a name.
    follow = client.post(
        "/v1/query",
        json={
            "question": "what skills does it need",
            "suite": "fake",
            "session_id": located["session_id"],
        },
    ).json()
    assert PYTHON in {n["id"] for n in follow["result"]["nodes"]}
