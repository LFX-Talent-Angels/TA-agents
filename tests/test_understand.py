"""Tests for W2.1 unified ``understand()`` front door with levels 0-3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from talent_angels.evals.chat import DEFAULT_GOLDEN_PATH, load_golden_cases
from talent_angels.llm.protocol import LLMResult, Message
from talent_angels.llm.stub_client import StubLLMClient
from talent_angels.runlog.writer import runlog_path
from talent_angels.session import kernel
from talent_angels.session.models import SessionState
from talent_angels.session.store import new_session
from talent_angels.session.understand import understand, understand_enabled
from tests.fakes.order_suite import registry as order_registry
from tests.test_roadmap import A, B
from tests.test_roadmap import _esco as roadmap_esco

AVAILABLE = ("esco", "onet", "sfia", "bls", "jobtech")


class _ScriptedUnderstandLLM:
    provider = "litellm"
    model = "fake-intent-model"

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        tools: object = None,
        effort: str = "none",
    ) -> LLMResult:
        del tools
        self.calls.append({"messages": messages, "effort": effort})
        return LLMResult(text=self.replies.pop(0), provider=self.provider, model=self.model)


def test_understand_flag_defaults_on_and_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TA_UNDERSTAND", raising=False)
    assert understand_enabled() is True
    monkeypatch.setenv("TA_UNDERSTAND", "0")
    assert understand_enabled() is False
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    assert understand_enabled() is True


def test_rule_covered_golden_lines_match_expected_level_and_capability_in_stub_mode() -> None:
    cases = {c.id: c for c in load_golden_cases(DEFAULT_GOLDEN_PATH)}
    rule_ids = (
        "smalltalk_hi",
        "smalltalk_hello",
        "smalltalk_thanks",
        "about_ta_what",
        "about_ta_who",
        "about_ta_how",
        "help_how",
        "help_what",
        "help_slash",
        "refuse_syllabus",
        "refuse_invent",
        "refuse_advice",
        "refuse_catalogue",
        "locate_id",
        "bls_pay",
        "bls_outlook",
        "successors_marketing",
        "predecessors_ml",
        "predecessors_oop",
        "roadmap_analyst_scientist",
        "map_python_2_6",
        "map_route_nurse_midwife",
        "discover_three",
        "discover_seven",
        "clarify_map",
        "clarify_after",
        "clarify_before",
        "clarify_roadmap",
        "clarify_vague",
        "clarify_skills",
    )
    state = SessionState(session_id="eval")
    stub = StubLLMClient()
    for cid in rule_ids:
        case = cases[cid]
        dec = understand(case.text, None, state, stub, AVAILABLE)
        assert dec.by == "rule", f"{cid}: expected rule, got {dec}"
        assert dec.level == case.expect_level, f"{cid}: level {dec.level} != {case.expect_level}"
        got_cap = dec.capability or dec.intent
        assert got_cap == case.expect_capability, f"{cid}: {got_cap} != {case.expect_capability}"


def test_understand_model_json_validation_and_unknown_capability_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path))
    state = SessionState(session_id="s1")

    good_llm = _ScriptedUnderstandLLM(
        [
            json.dumps(
                {
                    "level": 2,
                    "intent": "connect_items",
                    "capability": "discover",
                    "args": {"items": [{"item": "SQL"}, {"item": "Python"}]},
                    "language": "en",
                }
            )
        ]
    )
    dec = understand(
        "find the overlap across SQL and Python for me", None, state, good_llm, AVAILABLE
    )  # type: ignore[arg-type]
    assert dec.by == "model"
    assert dec.level == 2
    assert dec.capability == "discover"
    assert dec.args["items"] == [{"item": "SQL"}, {"item": "Python"}]
    assert good_llm.calls[0]["effort"] == "none"

    bad_llm = _ScriptedUnderstandLLM(
        [
            json.dumps(
                {
                    "level": 1,
                    "intent": "invented",
                    "capability": "search",
                    "args": {},
                }
            )
        ]
    )
    bad_dec = understand(
        "I have a question that is not clear yet?", None, state, bad_llm, AVAILABLE
    )  # type: ignore[arg-type]
    assert bad_dec.by == "model"
    assert bad_dec.level == 0
    assert bad_dec.intent == "clarify"
    assert bad_dec.clarify


def test_level_3_large_discover_asks_confirmation_and_logs_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path))
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    reg = order_registry(esco=roadmap_esco())
    state = new_session()
    items = ", ".join(f"skill{i}" for i in range(1, 22))
    reply = kernel.handle_line(
        state,
        f"connect these: {items}",
        runner=lambda *_a, **_k: pytest.fail("should not call chat runner"),  # type: ignore[arg-type]
        llm_client=StubLLMClient(),
        registry=reg,
    )
    assert reply.level == 3
    assert reply.understand_by == "rule"
    assert reply.pending == "confirm"
    assert state.pending_call is not None

    records = [
        json.loads(line)
        for line in runlog_path().read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records[-1]["decision"] == {
        "by": "rule",
        "level": 3,
        "intent": "discover",
        "capability": "discover",
    }

    # Confirming runs the pending call.
    reply_yes = kernel.handle_line(
        state,
        "yes",
        runner=lambda *_a, **_k: pytest.fail("should not call chat runner"),  # type: ignore[arg-type]
        llm_client=StubLLMClient(),
        registry=reg,
    )
    assert state.pending_call is None
    assert "discover" in reply_yes.text.lower()


def test_kernel_understand_runs_routed_roadmap_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path))
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    reg = order_registry(esco=roadmap_esco())
    state = new_session()
    reply = kernel.handle_line(
        state,
        f"Roadmap from {A.id} to {B.id}",
        runner=lambda *_a, **_k: pytest.fail("should not call chat runner"),  # type: ignore[arg-type]
        llm_client=StubLLMClient(),
        registry=reg,
    )
    assert reply.level == 1
    assert reply.understand_by == "rule"
    assert reply.text.startswith("Running **roadmap**")


def test_level_0_fixed_texts_and_from_talent_angels_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from talent_angels.api.app import create_app
    from talent_angels.api.chat import command_list
    from talent_angels.evals.chat import offline_stub_registry

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    monkeypatch.setenv("LLM_PROVIDER", "none")

    with TestClient(create_app(registry=offline_stub_registry())) as client:
        for msg, expected_snippet in (
            ("hi", "Try a job title"),
            ("thanks!", "welcome"),
            ("hey there", "Try a job title"),
            ("Good morning team", "Try a job title"),
            ("hola", "Prueba con un título"),
            ("gracias", "De nada"),
            ("hej", "Testa en yrkestitel"),
            ("bye", "Goodbye"),
            ("what is Talent Angels?", "five job and skill taxonomies"),
            ("how can you help?", "/map"),
        ):
            res = client.post("/v1/chat", json={"text": msg})
            assert res.status_code == 200
            body = res.json()
            assert body["level"] == 0
            assert body["source_note"] == "From Talent Angels"
            assert expected_snippet.lower() in body["text"].lower()

        help_text = client.post("/v1/chat", json={"text": "how can you help?"}).json()["text"]
        cmd_names = {c.name for c in command_list()}
        assert all(f"/{name}" in help_text for name in ("map", "discover", "roadmap", "successors"))
        assert "/quit" not in help_text
        assert "help" in cmd_names


def test_model_reply_post_check_strips_invented_commands_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from talent_angels.assistant.answer import build_answer
    from talent_angels.assistant.synthesize import synthesize
    from talent_angels.contracts import AgentResult, NodeRef
    from talent_angels.session.commands import sanitize_slash_commands
    from talent_angels.session.phrase import phrase_chat

    class _BadCmdLLM:
        provider = "litellm"
        model = "bad-cmd-model"

        def complete(self, messages: list[Message], **_kwargs: object) -> LLMResult:
            del messages
            return LLMResult(
                text="Try `/search` or /skills for software developer. Or use /map.",
                provider=self.provider,
                model=self.model,
            )

    with caplog.at_level("WARNING"):
        cleaned = sanitize_slash_commands(
            "Use /search and /skills or /map; see https://example.com/docs and a/b."
        )
        assert "/search" not in cleaned
        assert "/skills" not in cleaned
        assert "/map" in cleaned
        assert "https://example.com/docs" in cleaned
        assert "a/b" in cleaned

        phrased = phrase_chat(
            _BadCmdLLM(),  # type: ignore[arg-type]
            user_text="hi",
            fallback="Try /map for software developer.",
            hint="software developer",
        )
        assert "/search" not in phrased and "/skills" not in phrased

        res = AgentResult(
            capability="locate",
            suite="esco",
            nodes=[
                NodeRef(
                    id="esco:occ:1",
                    suite="esco",
                    source="esco",
                    source_id="urn:1",
                    kind="Occupation",
                    pref_label="software developer",
                )
            ],
        )
        synth = synthesize([res], question="software developer", llm_client=_BadCmdLLM())  # type: ignore[arg-type]
        assert "/search" not in synth and "/skills" not in synth

        ans, _ = build_answer(res, llm_client=_BadCmdLLM(), mode="natural")  # type: ignore[arg-type]
        assert "/search" not in ans and "/skills" not in ans

    assert any("stripped invented slash command" in r.message for r in caplog.records)


def test_new_intents_connect_items_and_have_want_record_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talent_angels.assistant.planning import build_plan_for_capability
    from talent_angels.assistant.turn import TurnOutcome
    from talent_angels.contracts import AgentResult, NodeRef
    from talent_angels.memory.profile import profile_facts, profile_skills
    from talent_angels.runlog import GenAIUsage, ResultSummary, RunLogRecord

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path))
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    state = new_session()
    stub = StubLLMClient()

    # connect_items -> discover
    for text, expected in (
        ("what connects SQL and Python?", ["SQL", "Python"]),
        ("what skills connect JavaScript, HTML, and CSS?", ["JavaScript", "HTML", "CSS"]),
        (
            "how do data analyst and software developer relate?",
            ["data analyst", "software developer"],
        ),
    ):
        dec = understand(text, None, state, stub, AVAILABLE)
        assert dec.intent == "connect_items"
        assert dec.capability == "discover"
        assert [x["item"] for x in dec.args["items"]] == expected

    # have_want -> records known skill in USER.md and runs target lookup with known skill noted
    captured_questions: list[str] = []

    def fake_runner(question: str, **_kwargs: object) -> TurnOutcome:
        captured_questions.append(question)
        node = NodeRef(
            id="esco:occ:ds",
            suite="esco",
            source="esco",
            source_id="urn:ds",
            kind="Occupation",
            pref_label="data scientist",
        )
        res = AgentResult(capability="connect", suite="esco", nodes=[node])
        plan = build_plan_for_capability("connect", suites=("esco",))
        record = RunLogRecord(
            suite="esco",
            plan=["connect"],
            question=question,
            gen_ai=GenAIUsage(),
            result=ResultSummary(capability="connect"),
        )
        return TurnOutcome(
            capability="connect",
            plan=plan,
            result=res,
            answer="data scientist",
            record=record,
            results=(res,),
        )

    reply = kernel.handle_line(
        state,
        "I know SQL and want to move into data science",
        runner=fake_runner,  # type: ignore[arg-type]
        llm_client=stub,
        registry=order_registry(esco=roadmap_esco()),
    )
    assert reply.level == 2
    assert "SQL" in reply.text
    assert profile_skills() == ["SQL"]
    assert any("Skills you know: SQL" in line for line in profile_facts())
    assert captured_questions == ["data science"]


class _Scripted:
    """A model that answers every understand call with one fixed text (or fails)."""

    provider = "litellm"
    model = "scripted"

    def __init__(self, text: str | None) -> None:
        self.text = text
        self.calls = 0

    def complete(self, messages: list[Message], **_kwargs: object) -> LLMResult:
        del messages
        self.calls += 1
        if self.text is None:
            from talent_angels.llm import LLMError

            raise LLMError("down")
        return LLMResult(text=self.text, model="scripted", provider="litellm")


def _decide(text: str, client: object, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from talent_angels.session.understand import understand

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    return understand(text, None, SessionState(session_id="t"), client, ["esco", "onet"])  # type: ignore[arg-type]


def test_with_a_model_it_decides_and_words_a_greeting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _Scripted(
        '{"level":0,"intent":"smalltalk","capability":null,"args":{},'
        '"language":"es","reply":"¡Hola! Dime un empleo o una habilidad."}'
    )
    for text in ("hola", "good morning team", "ey que tal"):
        d = _decide(text, client, monkeypatch, tmp_path)
        assert (d.by, d.intent, d.level) == ("model", "smalltalk", 0)
        assert d.reply == "¡Hola! Dime un empleo o una habilidad."
    assert client.calls == 3


def test_a_failed_model_call_falls_back_to_the_rule_not_to_i_couldnt_tell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    d = _decide("hello", _Scripted(None), monkeypatch, tmp_path)
    assert (d.by, d.intent, d.reply) == ("rule", "smalltalk", None)
    d = _decide("design a syllabus for data science", _Scripted(None), monkeypatch, tmp_path)
    assert (d.intent, d.args.get("reason")) == ("refuse", "scope")


def test_a_reply_that_names_an_id_or_an_unknown_command_is_cleaned_or_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ids = '{"intent":"about_ta","reply":"Try esco:occupation:abc for that."}'
    assert _decide("what is TA", _Scripted(ids), monkeypatch, tmp_path).reply is None
    cmd = '{"intent":"help","reply":"Use /map or /search to explore."}'
    reply = _decide("help me out", _Scripted(cmd), monkeypatch, tmp_path).reply
    assert reply is not None and "/map" in reply and "/search" not in reply


def test_the_web_shows_the_models_reply_for_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from talent_angels.api.app import create_app
    from talent_angels.evals.chat import offline_stub_registry

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TA_UNDERSTAND", "1")
    client = _Scripted(
        '{"level":0,"intent":"refuse","args":{"reason":"scope"},'
        '"reply":"I don\'t write syllabi, but name a skill and I\'ll show what it links to."}'
    )
    app = create_app(registry=offline_stub_registry())
    with TestClient(app) as http:
        app.state.llm_client = client
        body = http.post("/v1/chat", json={"text": "build me a 12 week syllabus"}).json()
    assert body["text"].startswith("I don't write syllabi")
    assert body["level"] == 0 and body["understand_by"] == "model"


def test_an_open_picker_does_not_swallow_a_new_explicit_question(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from talent_angels.contracts import NodeRef
    from talent_angels.session.models import PendingChoice
    from talent_angels.session.understand import understand

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    node = NodeRef(
        id="esco:occupation:chef",
        suite="esco",
        source="esco",
        source_id="chef",
        kind="Occupation",
        pref_label="chef",
    )
    state = SessionState(session_id="t", pending=[PendingChoice(number=1, node=node)])
    available = ["esco", "onet"]
    for text in ("what comes after marketing principles", "map Python"):
        d = understand(text, None, state, None, available)
        assert d.intent != "followup", text
    d = understand("what comes after marketing principles", None, state, None, available)
    assert d.capability == "successors"
    # A reply to the picker is still a reply to the picker.
    for text in ("1", "chef"):
        assert understand(text, None, state, None, available).intent in ("pick", "followup"), text


def test_prompt_sends_a_current_job_and_a_wanted_job_to_a_path() -> None:
    from talent_angels.session.understand import UNDERSTAND_SYSTEM

    assert "is asking for a path" in UNDERSTAND_SYSTEM
    assert "It is not have_want" in UNDERSTAND_SYSTEM
