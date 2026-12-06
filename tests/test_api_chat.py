"""`/v1/chat`, `/v1/chat/commands` and `/v1/settings/llm`: the terminal chat and its model
settings over HTTP. Stub LLM only; no provider is ever called."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from talent_angels.api.app import create_app
from talent_angels.api.chat import command_list, path_output, web_text
from talent_angels.contracts import AgentResult, NodeRef
from talent_angels.session.commands import _NAME_MAP
from tests.fakes.suite import fake_registry

SECRET = "sk-test-SECRETVALUE-1234567890abcdef"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    before = dict(os.environ)
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("ANSWER_MODE", "structured")
    monkeypatch.delenv("TA_SETTINGS_ENABLED", raising=False)
    # No repo `.env` in these tests: a developer's real keys must not leak into the assertions.
    monkeypatch.setattr("talent_angels.env.local_dotenv_candidates", lambda: ())
    monkeypatch.setattr("talent_angels.api.llm_settings.local_dotenv_candidates", lambda: ())
    for name in ("OPENAI_API_KEY", "AZURE_AI_API_KEY", "AZURE_AI_API_BASE", "TA_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    yield
    os.environ.clear()
    os.environ.update(before)


def _client(*, host: str = "127.0.0.1") -> TestClient:
    return TestClient(create_app(registry=fake_registry()), client=(host, 50000))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with _client() as c:
        yield c


@pytest.fixture
def admin(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("TA_SETTINGS_ENABLED", "1")
    with _client() as c:
        yield c


# --- chat -------------------------------------------------------------------------------


def test_a_plain_turn_returns_text_results_and_a_session(client: TestClient) -> None:
    first = client.post("/v1/chat", json={"text": "software developer"}).json()
    assert first["kind"] == "chat"
    assert first["text"] and first["session_id"]
    assert first["results"] and first["results"][0]["nodes"]
    again = client.post(
        "/v1/chat", json={"text": "what skills does it need", "session_id": first["session_id"]}
    )
    assert again.status_code == 200
    assert again.json()["session_id"] == first["session_id"]
    assert client.get(f"/v1/sessions/{first['session_id']}/history").status_code == 200


def test_web_help_drops_what_only_a_terminal_has(client: TestClient) -> None:
    from talent_angels.session.copy import COMMANDS_BLOCK, HELP_TEXT

    body = client.post("/v1/chat", json={"text": "/help"}).json()
    text = body["text"]
    assert body["kind"] == "command" and "`/map NAME" in text and "`/successors" in text
    assert "predecessors" in [c.name for c in command_list()]
    assert "/quit" not in text and "/exit" not in text and "esc" not in text.lower()
    assert "TA home" not in text and "your own folder on the server" in text
    # the terminal's own text is untouched
    assert "`/quit` or `/exit`" in COMMANDS_BLOCK and "Press `esc`" in HELP_TEXT


def test_an_unknown_command_is_answered_not_raised(client: TestClient) -> None:
    body = client.post("/v1/chat", json={"text": "/nope"}).json()
    assert "isn't a command" in body["text"]


def test_a_capability_command_hands_back_the_engine_dict(client: TestClient) -> None:
    body = client.post("/v1/chat", json={"text": "/map software developer --depth 1"}).json()
    assert body["kind"] == "capability" and body["capability"] == "map"
    assert {"nodes", "edges", "suites", "summary"} <= set(body["output"])
    assert "map.json" in body["files"] and "map.html" in body["files"]
    assert all("/" not in name for name in body["files"])  # names, never server paths


def test_unknown_session_is_404_and_empty_text_is_422(client: TestClient) -> None:
    assert client.post("/v1/chat", json={"text": "x", "session_id": "nope123"}).status_code == 404
    assert client.post("/v1/chat", json={"text": ""}).status_code == 422


def test_a_key_pasted_into_chat_is_refused_and_never_kept(client: TestClient) -> None:
    body = client.post("/v1/chat", json={"text": f"my key is {SECRET}"}).json()
    assert SECRET not in body["text"]
    history = client.get(f"/v1/sessions/{body['session_id']}/history")
    assert SECRET not in history.text


def test_commands_list_matches_help_and_the_parser(client: TestClient) -> None:
    listed = client.get("/v1/chat/commands").json()
    names = {c["name"] for c in listed}
    assert names == {n for n in _NAME_MAP.values() if n != "quit"}
    by = {c["name"]: c for c in listed}
    assert by["map"]["args"].startswith("NAME ")
    assert by["help"]["description"]


def test_global_commands_are_refused_unless_the_operator_allows_them(client: TestClient) -> None:
    for line in ("/connect", "/login", "/model", "/reset-all", "/discover x.txt", "/tag ./folder"):
        body = client.post("/v1/chat", json={"text": line}).json()
        assert body["request"] is None, line
        assert "TA_SETTINGS_ENABLED" in body["text"], line


def test_allowed_connect_and_model_become_requests_for_the_ui(admin: TestClient) -> None:
    assert admin.post("/v1/chat", json={"text": "/connect"}).json()["request"] == "login"
    assert admin.post("/v1/chat", json={"text": "/model"}).json()["request"] == "model_pick"
    # a key after /connect is still refused by the kernel, as in the terminal
    body = admin.post("/v1/chat", json={"text": f"/connect {SECRET}"}).json()
    assert SECRET not in body["text"] and body["request"] is None


def test_health_reports_no_model_name_when_there_is_no_model(client: TestClient) -> None:
    h = client.get("/v1/health").json()
    assert h["llm_provider"] == "none" and h["llm_model"] == ""


# --- model settings ---------------------------------------------------------------------


def test_settings_need_the_flag_and_a_local_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client() as off:  # flag off
        for call in (off.get, off.delete):
            assert call("/v1/settings/llm").status_code == 403
        assert off.put("/v1/settings/llm", json={"provider": "none"}).status_code == 403
        assert off.post("/v1/settings/llm/test", json={"provider": "none"}).status_code == 403
    monkeypatch.setenv("TA_SETTINGS_ENABLED", "1")
    with _client(host="203.0.113.9") as remote:  # flag on, not this machine
        assert remote.get("/v1/settings/llm").status_code == 403
    with _client() as local:
        assert (
            local.get("/v1/settings/llm", headers={"X-Forwarded-For": "203.0.113.9"}).status_code
            == 403
        )
        assert local.get("/v1/settings/llm").status_code == 200


def test_settings_never_return_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TA_SETTINGS_ENABLED", "1")
    monkeypatch.setenv("AZURE_AI_API_KEY", SECRET)
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://example.invalid/models")
    with _client() as admin:
        r = admin.get("/v1/settings/llm")
    assert SECRET not in r.text
    body = r.json()
    assert body["keys"]["AZURE_AI_API_KEY"] == {"set": True, "source": "shell"}
    assert body["keys"]["OPENAI_API_KEY"]["set"] is False
    ids = {p["id"] for p in body["providers"]}
    assert {"openai", "anthropic", "azure_ai", "litellm", "ollama"} <= ids


def test_test_endpoint_reports_the_category_and_never_the_key(
    admin: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talent_angels.session import credentials

    seen: list[dict[str, str]] = []

    def fake(provider: str, settings: dict[str, str]) -> str:
        seen.append(dict(settings))
        return "the model answered"

    monkeypatch.setattr(credentials, "verify_model", fake)
    body = {"provider": "openai", "model": "gpt-4o-mini", "key": SECRET}
    r = admin.post("/v1/settings/llm/test", json=body)
    assert r.json() == {"ok": True, "message": "the model answered"}
    assert seen[0]["LLM_MODEL"] == "openai/gpt-4o-mini" and seen[0]["OPENAI_API_KEY"] == SECRET

    def fail(provider: str, settings: dict[str, str]) -> str:
        raise credentials.CredentialError("the provider rejected the key")

    monkeypatch.setattr(credentials, "verify_model", fail)
    r = admin.post("/v1/settings/llm/test", json=body)
    assert r.json() == {"ok": False, "message": "the provider rejected the key"}
    assert SECRET not in r.text


def test_save_writes_a_private_file_rebuilds_the_client_and_revert_removes_it(
    admin: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "none")
    r = admin.put(
        "/v1/settings/llm",
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "key": SECRET,
            "answer_mode": "structured",
            "reasoning": False,
        },
    )
    assert r.status_code == 200 and SECRET not in r.text
    body = r.json()
    assert (
        body["current"]["provider"] == "litellm"
        and body["current"]["model"] == "openai/gpt-4o-mini"
    )
    assert body["keys"]["OPENAI_API_KEY"] == {"set": True, "source": "llm.env"}
    saved = tmp_path / "home" / "llm.env"
    assert saved.is_file() and stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert admin.get("/v1/health").json()["llm_provider"] != "none"
    # changing only the model keeps the key that is already set
    r2 = admin.put("/v1/settings/llm", json={"provider": "openai", "model": "gpt-4.1-mini"})
    assert r2.status_code == 200 and r2.json()["keys"]["OPENAI_API_KEY"]["set"] is True

    gone = admin.delete("/v1/settings/llm")
    assert gone.status_code == 200 and not saved.exists()
    assert gone.json()["keys"]["OPENAI_API_KEY"]["set"] is False
    assert SECRET not in gone.text


def test_save_warns_when_the_shell_would_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-the-shell")
    monkeypatch.setenv("TA_SETTINGS_ENABLED", "1")
    with _client() as c:  # an app made now records that export as the shell's
        r = c.put(
            "/v1/settings/llm", json={"provider": "openai", "model": "gpt-4o-mini", "key": SECRET}
        )
    assert any("OPENAI_API_KEY" in w for w in r.json()["warnings"])
    assert SECRET not in r.text


def test_azure_ai_and_free_text_presets_are_accepted(admin: TestClient) -> None:
    r = admin.put(
        "/v1/settings/llm",
        json={
            "provider": "azure_ai",
            "model": "azure_ai/claude-sonnet-4-6",
            "key": SECRET,
            "extras": {"AZURE_AI_API_BASE": "https://example.invalid/models"},
            "intent_model": "openai/gpt-4o-mini",
            "answer_model": "azure_ai/claude-haiku-4-5",
        },
    )
    assert r.status_code == 200
    assert r.json()["current"]["preset"] == "azure_ai"
    assert r.json()["current"]["intent_model"] == "openai/gpt-4o-mini"
    assert r.json()["current"]["answer_model"] == "azure_ai/claude-haiku-4-5"
    r = admin.put(
        "/v1/settings/llm",
        json={"provider": "litellm", "model": "groq/llama-3.1-8b-instant", "key": SECRET},
    )
    assert r.status_code == 200 and r.json()["current"]["model"] == "groq/llama-3.1-8b-instant"
    assert admin.put("/v1/settings/llm", json={"provider": "nope"}).status_code == 422
    assert (
        admin.put("/v1/settings/llm", json={"provider": "openai"}).status_code == 422
    )  # no key anywhere


# --- history, cancel ---------------------------------------------------------------------


def test_a_reloaded_conversation_gets_every_turn_with_its_structured_result(
    client: TestClient,
) -> None:
    first = client.post("/v1/chat", json={"text": "/map software developer --depth 1"}).json()
    sid = first["session_id"]
    client.post("/v1/chat", json={"text": "/help", "session_id": sid})
    client.post("/v1/chat", json={"text": "software developer", "session_id": sid})
    turns = client.get(f"/v1/chat/{sid}/turns").json()
    assert [t["text"] for t in turns] == [
        "/map software developer --depth 1",
        "/help",
        "software developer",
    ]
    assert {"nodes", "edges"} <= set(turns[0]["response"]["output"])  # the graph can be redrawn
    assert turns[1]["response"]["kind"] == "command"
    assert client.get("/v1/chat/nope123/turns").status_code == 404
    client.delete(f"/v1/sessions/{sid}")  # erasing the session erases its log
    assert client.get(f"/v1/chat/{sid}/turns").status_code == 404


def test_stop_cancels_the_running_turn_and_nothing_is_saved(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    from talent_angels.api import chat as chat_module
    from talent_angels.llm.protocol import check_cancelled

    started = threading.Event()

    def slow(*args: object, **kwargs: object) -> None:
        started.set()
        for _ in range(200):  # up to ~10 s, stopping at the first look after the cancel
            check_cancelled()
            time.sleep(0.05)
        raise AssertionError("the turn was never cancelled")

    monkeypatch.setattr(chat_module, "handle_line", slow)
    sid = client.post("/v1/sessions").json()["session_id"]
    result: dict[str, object] = {}
    worker = threading.Thread(
        target=lambda: result.update(
            client.post("/v1/chat", json={"text": "x", "session_id": sid}).json()
        )
    )
    worker.start()
    assert started.wait(5)
    assert client.post(f"/v1/chat/{sid}/cancel").json() == {"cancelled": True}
    worker.join(10)
    assert result["text"] == "Stopped. Nothing was written." and result["session_id"] == sid
    assert client.post(f"/v1/chat/{sid}/cancel").json() == {"cancelled": False}  # nothing running


def test_a_stop_that_arrives_as_the_turn_finishes_still_drops_the_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talent_angels.api import chat as chat_module
    from talent_angels.session.kernel import ChatReply

    sid = client.post("/v1/sessions").json()["session_id"]

    def finishes(state: object, text: str, **kwargs: object) -> ChatReply:
        client.post(f"/v1/chat/{sid}/cancel")  # Stop lands while the last call is in flight
        return ChatReply(text="an answer that must not be kept")

    monkeypatch.setattr(chat_module, "handle_line", finishes)
    body = client.post("/v1/chat", json={"text": "x", "session_id": sid}).json()
    assert body["text"] == "Stopped. Nothing was written."


def test_web_text_drops_server_paths_and_keeps_the_rest() -> None:
    paths = "- json: /tmp/d.json\nhtml: /tmp/x.html\n- xlsx: /a b/d.xlsx"
    text = f"3 items\n- 0 links\n{paths}\nnext: json: data"
    assert web_text(text) == "3 items\n- 0 links\nnext: json: data"


def _occupation(suite: str, label: str) -> NodeRef:
    return NodeRef(
        id=f"{suite}:occupation:{label}", suite=suite, source=suite,
        source_id=f"urn:{label}", kind="occupation", pref_label=label,
    )  # fmt: skip


def test_a_plain_path_question_gets_the_capability_shape() -> None:
    ok = AgentResult(
        capability="pathfind", suite="esco",
        nodes=[_occupation("esco", "web developer"), _occupation("esco", "software developer")],
        warnings=["ranked:route-rank-v1", "route_scores:"],
    )  # fmt: skip
    missing = AgentResult(capability="pathfind", suite="sfia", nodes=[])
    out = path_output([ok, missing])
    assert out is not None
    assert (out["start"], out["target"]) == ("web developer", "software developer")
    assert (
        out["suites"]["esco"]["status"] == "ok" and out["suites"]["sfia"]["status"] == "not_found"
    )
    assert "route_scores:" not in out["suites"]["esco"]["warnings"]
    assert path_output([missing]) is None
    assert path_output([AgentResult(capability="locate", suite="esco")]) is None


def test_web_text_hides_node_ids_and_terminal_wording() -> None:
    text = (
        "5 nodes, 4 edges in 1 taxonomies\n"
        "- onet: ambiguous, rerun with an id: Web Developers = onet:occupation:15-1254.00; "
        "Programmers = onet:occupation:15-1251.00\n"
        "- sfia several matches, pick an id, bls no clear match\n"
        "Say “map Python 2 levels”, or “tag ./my-folder”."
    )
    assert web_text(text) == (
        "5 nodes, 4 edges in 1 taxonomy\n"
        "- O*NET: several matches: Web Developers; Programmers\n"
        "- SFIA several matches, BLS no clear match\n"
        "Say “map Python 2 levels”, or attach a file with the paperclip."
    )


def test_web_text_keeps_lines_that_only_mention_a_file() -> None:
    text = "warning: /esco/x skipped, see README.md\n- error: /tmp/upload.csv"
    assert web_text(text) == text
    assert web_text("(Chef = esco:occupation:1.2).") == "(Chef)."


def test_web_names_both_sources_of_an_order() -> None:
    from talent_angels.api.chat import web_text

    assert web_text('What comes after "SQL" (learn-order-v1):\nesco: ok') == (
        'What comes after "SQL", stated links plus the Talent Angels rule (learn-order-v1):\n'
        "ESCO: ok"
    )


def test_web_text_drops_picker_hints_and_names_taxonomies() -> None:
    text = (
        "BLS\n1. Cooks\n2. Chefs\n\nI won't pick for you — reply with 1–2.\n"
        "You can pick one title from each list in one reply, e.g. 1 4.\n"
        "No elegiré por ti: responde con 7.\n"
        "esco ok, onet: none; see esco:skill:1 and http://x/esco/y"
    )
    out = web_text(text)
    assert "pick for you" not in out and "reply" not in out and "elegiré" not in out
    assert "ESCO ok, O*NET: none" in out
    assert "esco:skill:1" in out and "x/esco/y" in out
