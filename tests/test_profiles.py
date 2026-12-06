"""TA_AUTH_MODE=local: every profile has its own home, and nothing crosses between them."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from talent_angels.api.app import create_app
from talent_angels.engine import jobs
from talent_angels.memory.paths import bind_user
from tests.fakes.suite import fake_registry

SECRET = "sk-test-PROFILE-SECRET-1234567890abcdef"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    before = dict(os.environ)
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("ANSWER_MODE", "structured")
    monkeypatch.setenv("TA_SETTINGS_ENABLED", "1")
    monkeypatch.setattr("talent_angels.env.local_dotenv_candidates", lambda: ())
    monkeypatch.setattr("talent_angels.api.llm_settings.local_dotenv_candidates", lambda: ())
    for name in ("OPENAI_API_KEY", "TA_USERS_ROOT", "RUNLOG_PATH", "TA_SESSIONS_DIR"):
        monkeypatch.delenv(name, raising=False)
    yield
    bind_user(None)
    os.environ.clear()
    os.environ.update(before)


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("TA_AUTH_MODE", "local")
    with TestClient(create_app(registry=fake_registry()), client=("127.0.0.1", 5000)) as c:
        yield c


def _make(c: TestClient, name: str) -> str:
    return str(c.post("/v1/profiles", json={"display_name": name}).json()["id"])


def _as(pid: str) -> dict[str, str]:
    return {"X-TA-User": pid}


def _users(tmp_path: Path) -> Path:
    return tmp_path / "home" / "users"


# --- modes and the header ----------------------------------------------------------------


def test_none_mode_is_today_one_shared_home(tmp_path: Path) -> None:
    with TestClient(create_app(registry=fake_registry())) as c:
        assert c.get("/v1/profiles").status_code == 404
        assert c.get("/v1/me").status_code == 404
        r = c.post("/v1/chat", json={"text": "software developer"}, headers=_as("someone"))
        assert r.status_code == 200  # the header means nothing here
    assert (tmp_path / "home" / "sessions").is_dir() and not _users(tmp_path).exists()


def test_a_bad_mode_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TA_AUTH_MODE", "other")
    with TestClient(create_app(registry=fake_registry())) as c, pytest.raises(ValueError):
        c.get("/v1/health")


def test_local_mode_needs_a_profile_except_on_the_open_paths(local: TestClient) -> None:
    assert local.get("/v1/health").status_code == 200
    assert local.get("/v1/profiles").status_code == 200
    assert local.post("/v1/chat", json={"text": "hi"}).status_code == 401
    assert local.get("/v1/me").status_code == 401


def test_the_header_is_checked_and_trusted_only_from_this_machine(
    monkeypatch: pytest.MonkeyPatch, local: TestClient
) -> None:
    assert local.get("/v1/me", headers=_as("Not A Slug")).status_code == 400
    assert local.get("/v1/me", headers=_as("-x")).status_code == 400
    forwarded = {**_as("a"), "X-Forwarded-For": "203.0.113.9"}
    assert local.get("/v1/me", headers=forwarded).status_code == 403
    with TestClient(create_app(registry=fake_registry()), client=("203.0.113.9", 1)) as remote:
        assert remote.get("/v1/me", headers=_as("a")).status_code == 403


# --- isolation ---------------------------------------------------------------------------


def test_each_profile_has_its_own_conversations_memory_and_run_log(
    local: TestClient, tmp_path: Path
) -> None:
    a, b = _make(local, "Ana Lee"), _make(local, "Bo")
    assert (a, b) == ("ana-lee", "bo")
    sid = local.post("/v1/chat", json={"text": "software developer"}, headers=_as(a)).json()[
        "session_id"
    ]

    assert [s["id"] for s in local.get("/v1/sessions", headers=_as(a)).json()] == [sid]
    assert local.get("/v1/sessions", headers=_as(b)).json() == []
    # B cannot open, continue or read A's conversation
    assert (
        local.post("/v1/chat", json={"text": "x", "session_id": sid}, headers=_as(b)).status_code
        == 404
    )
    assert local.get(f"/v1/chat/{sid}/turns", headers=_as(b)).status_code == 404

    assert (_users(tmp_path) / a / "sessions" / sid).is_dir()
    assert (_users(tmp_path) / a / "runlog.jsonl").is_file()
    assert not (_users(tmp_path) / b / "sessions").exists()
    assert (
        not (tmp_path / "home" / "sessions").exists()
        and not (tmp_path / "home" / "runlog.jsonl").exists()
    )


def test_profile_facts_are_one_persons_and_can_be_forgotten(
    local: TestClient, tmp_path: Path
) -> None:
    a, b = _make(local, "A"), _make(local, "B")
    (_users(tmp_path) / a / "USER.md").write_text(
        "GOAL: data scientist [esco:occupation:1]\n"
        "STANDING[esco]: data analyst [esco:occupation:2]\n",
        encoding="utf-8",
    )
    mine = local.get("/v1/me", headers=_as(a)).json()
    assert {f["kind"] for f in mine["facts"]} == {"goal", "current"}
    assert any("data analyst" in f["text"] for f in mine["facts"])
    assert local.get("/v1/me", headers=_as(b)).json()["facts"] == []

    key = next(f["key"] for f in mine["facts"] if f["kind"] == "current")
    assert local.delete(f"/v1/me/facts/{key}", headers=_as(b)).status_code == 404  # not B's fact
    assert local.delete(f"/v1/me/facts/{key}", headers=_as(a)).status_code == 200
    assert [f["kind"] for f in local.get("/v1/me", headers=_as(a)).json()["facts"]] == ["goal"]


def test_model_settings_are_per_profile_and_never_touch_the_environment(
    local: TestClient, tmp_path: Path
) -> None:
    a, b = _make(local, "A"), _make(local, "B")
    r = local.put(
        "/v1/settings/llm",
        json={"provider": "openai", "model": "gpt-4o-mini", "key": SECRET},
        headers=_as(a),
    )
    assert r.status_code == 200 and SECRET not in r.text
    saved = _users(tmp_path) / a / "llm.env"
    assert saved.is_file() and stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert (
        not (_users(tmp_path) / b / "llm.env").exists()
        and not (tmp_path / "home" / "llm.env").exists()
    )
    assert "OPENAI_API_KEY" not in os.environ and os.environ["LLM_PROVIDER"] == "none"

    mine = local.get("/v1/settings/llm", headers=_as(a)).json()
    theirs = local.get("/v1/settings/llm", headers=_as(b)).json()
    assert (
        mine["current"]["model"] == "openai/gpt-4o-mini" and mine["keys"]["OPENAI_API_KEY"]["set"]
    )
    assert theirs["current"]["provider"] == "none" and not theirs["keys"]["OPENAI_API_KEY"]["set"]
    assert local.get("/v1/health", headers=_as(a)).json()["llm_provider"] == "litellm"
    assert local.get("/v1/health", headers=_as(b)).json()["llm_provider"] == "none"

    assert local.delete("/v1/settings/llm", headers=_as(a)).status_code == 200
    assert not saved.exists()
    assert local.get("/v1/health", headers=_as(a)).json()["llm_provider"] == "none"


def test_switching_the_model_by_number_is_refused_in_local_mode(local: TestClient) -> None:
    a = _make(local, "A")
    body = local.post("/v1/chat", json={"text": "/model 3"}, headers=_as(a)).json()
    assert "whole server" in body["text"]
    assert os.environ["LLM_PROVIDER"] == "none"


def test_a_job_belongs_to_the_profile_that_started_it(local: TestClient, tmp_path: Path) -> None:
    a, b = _make(local, "A"), _make(local, "B")
    job = jobs.JobState(id="a" * 32, capability="tag", status="running", pid=os.getpid(), owner=a)
    bind_user(a)
    jobs._write(job)
    assert jobs.job_status(job.id).status != "not_found"
    bind_user(b)
    assert jobs.job_status(job.id).status == "not_found"
    assert jobs.cancel_job(job.id).status == "not_found"
    bind_user(None)
    assert (_users(tmp_path) / a / "jobs" / f"{job.id}.json").is_file()
    assert local.get(f"/v1/jobs/{job.id}", headers=_as(b)).status_code == 404
    bind_user(a)  # the owner's job still runs on its record
    assert jobs.job_status(job.id).owner == a


def test_concurrent_requests_from_two_profiles_land_in_their_own_homes(
    local: TestClient, tmp_path: Path
) -> None:
    a, b = _make(local, "A"), _make(local, "B")

    def turn(pid: str) -> str:
        r = local.post("/v1/chat", json={"text": "software developer"}, headers=_as(pid))
        assert r.status_code == 200
        return str(r.json()["session_id"])

    with ThreadPoolExecutor(8) as pool:
        mine = list(pool.map(turn, [a, b] * 8))
    ids_a, ids_b = set(mine[0::2]), set(mine[1::2])
    assert len(ids_a) == len(ids_b) == 8 and not ids_a & ids_b
    for pid, ids in ((a, ids_a), (b, ids_b)):
        on_disk = {p.name for p in (_users(tmp_path) / pid / "sessions").iterdir() if p.is_dir()}
        assert on_disk == ids


# --- profiles ----------------------------------------------------------------------------


def test_deleting_a_profile_needs_its_id_and_erases_the_whole_folder(
    local: TestClient, tmp_path: Path
) -> None:
    a, b = _make(local, "A"), _make(local, "B")
    local.post("/v1/chat", json={"text": "software developer"}, headers=_as(a))
    local.post("/v1/chat", json={"text": "software developer"}, headers=_as(b))
    assert local.request("DELETE", f"/v1/profiles/{a}", json={"confirm": "nope"}).status_code == 422
    assert (_users(tmp_path) / a).exists()
    assert local.request("DELETE", f"/v1/profiles/{a}", json={"confirm": a}).status_code == 200
    assert not (_users(tmp_path) / a).exists() and (_users(tmp_path) / b / "sessions").is_dir()
    assert [p["id"] for p in local.get("/v1/profiles").json()] == [b]


def test_two_people_with_one_name_get_two_profiles(local: TestClient) -> None:
    assert [_make(local, "Sam"), _make(local, "Sam"), _make(local, "!!!")] == [
        "sam",
        "sam-2",
        "user",
    ]


def test_empty_conversations_are_hidden_and_a_file_conversation_can_be_named(
    local: TestClient,
) -> None:
    pid = _make(local, "Ana")
    h = _as(pid)
    sid = local.post("/v1/sessions", headers=h).json()["session_id"]
    url = f"/v1/sessions/{sid}/title"
    assert local.get("/v1/sessions", headers=h).json() == []  # nothing said yet
    assert local.put(url, json={"title": "Tag: a.xlsx"}, headers=h).status_code == 200
    listed = local.get("/v1/sessions", headers=h).json()
    assert [(s["id"], s["title"]) for s in listed] == [(sid, "Tag: a.xlsx")]
    # Another profile cannot name it, and a bad id is a 404, not a path.
    other = _as(_make(local, "Bo"))
    assert local.put(url, json={"title": "x"}, headers=other).status_code == 404
    bad = "/v1/sessions/..%2f..%2fx/title"
    assert local.put(bad, json={"title": "x"}, headers=h).status_code == 404
    assert local.put(url, json={"title": ""}, headers=h).status_code == 422
