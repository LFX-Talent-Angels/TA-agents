"""Conversation kernel: classify a line, mutate session, call run_turn only for map-work."""

from __future__ import annotations

import contextvars
import copy
import inspect
import json
import logging
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from talent_angels.assistant.answer import CONNECT_PREVIEW_CAP, summarize_result
from talent_angels.assistant.connect_request import (
    followup_connect_request,
    is_describe_followup,
    is_facts_followup,
)
from talent_angels.assistant.intent import CAPABILITY_CONNECT
from talent_angels.assistant.llm_plan import PlanDraft, denied_subject, is_statement
from talent_angels.assistant.merge import suite_heading
from talent_angels.assistant.suite_select import SUITE_ALIASES, named_suites, resolve_show_token
from talent_angels.assistant.synthesize import synthesize
from talent_angels.assistant.turn import MAX_QUESTION_CHARS, TurnOutcome, with_extra_stages
from talent_angels.contracts import AgentResult, NodeRef
from talent_angels.engine import Call
from talent_angels.llm import LLMClient
from talent_angels.llm.protocol import TurnCancelled, turn_cancelled, turn_deadline
from talent_angels.memory.episodes import recent_episodes
from talent_angels.memory.erase import erase_all, erase_session, erase_summary
from talent_angels.memory.profile import (
    drop_standing_matching,
    profile_entries,
    profile_titles,
    write_goal,
    write_rejected,
    write_skill,
    write_standing,
)
from talent_angels.runlog import EfficiencyInfo, GenAIUsage, RunLogRecord, append_record
from talent_angels.session.advice import advice_plan
from talent_angels.session.budget import model_view
from talent_angels.session.catalog import FreeModel
from talent_angels.session.commands import UnknownCommand, parse_command
from talent_angels.session.compare_view import render_compare
from talent_angels.session.copy import (
    ABOUT_TA,
    ADVICE_REFUSE,
    BYE_REPLY,
    CATALOGUE_REFUSE,
    COMMANDS_BLOCK,
    CONNECT_MORE_HINT,
    GREETING,
    GREETING_ES,
    GREETING_SV,
    HELP_INTRO,
    HELP_TEXT,
    ROUTE_CLARIFY,
    SALARY_NOTE,
    SALARY_REFUSE,
    SCOPE_REFUSE,
    SECRET_REFUSE,
    STOPPED,
    TAG_CANCELLED,
    TAG_CONFIRM,
    TAG_NO_MODEL,
    THANKS_REPLY,
    THANKS_REPLY_ES,
    THANKS_REPLY_SV,
    UNKNOWN_COMMAND,
    what_can_do_text,
)
from talent_angels.session.followup import (
    can_expand_connect,
    can_expand_locate,
    is_bare_yes,
    is_expand_list,
    parse_skill_mention,
    render_connect_list,
    skill_from_connect,
    skill_index_by_label,
)
from talent_angels.session.i18n import frame_language, normalize_language, set_language, t
from talent_angels.session.lead import (
    compare_side_subject,
    lead,
    pathfind_side_subject,
    pick_intent,
)
from talent_angels.session.models import (
    AreaChoice,
    LastBinding,
    PendingChoice,
    SessionState,
    TranscriptLine,
)
from talent_angels.session.narrow import area_by_letter, area_choices, narrow_decision, render_areas
from talent_angels.session.pathfind_view import render_pathfind
from talent_angels.session.phrase import (
    connect_card,
    locate_card,
    phrase_chat,
    phrase_map,
    skill_card,
    uses_chat_phrasing,
)
from talent_angels.session.picker import PICKER_LIMIT, bind_pick, choices_from_result, render_picker
from talent_angels.session.recall import recall_reply
from talent_angels.session.route import Clarify, Routed, route
from talent_angels.session.router import route_line
from talent_angels.session.scope import out_of_scope, salary_subject
from talent_angels.session.slash import capability_command, run_call, run_slash
from talent_angels.session.store import (
    clear_conversation,
    load_last,
    load_session,
    new_session,
    save_session,
    sessions_dir,
)
from talent_angels.session.switch import SwitchError, apply, current_choice, load_catalogue, resolve
from talent_angels.session.understand import Decision, understand, understand_enabled
from talent_angels.session.working_set import pair_followup, refers_to_one, remember
from talent_angels.skills.connect.compare import CAPABILITY_COMPARE
from talent_angels.skills.locate.areas import AreaRequest
from talent_angels.skills.locate.rank import published_facts
from talent_angels.skills.pathfind.dispatch import CAPABILITY_PATHFIND
from talent_angels.suites import SuiteRegistry, default_suite_registry
from talent_angels.tagging.runner import default_tag_suites
from talent_angels.tagging.runner import discover as discover_tag_files

_log = logging.getLogger(__name__)
# OpenAI/Anthropic/OpenRouter, Google, Groq, Hugging Face, and Azure's bare 32-hex key.
_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{30,}|(?:gsk|hf)_[A-Za-z0-9]{20,})"
    r"|(?<![\w-])[0-9a-f]{32}(?![\w-])"
)
_BARE_NO = re.compile(r"^\s*(?:no|nope|cancel|stop)\s*[.!]?\s*$", re.I)

_NO_PENDING = "There's no numbered list to pick from. Type a job title first."
_BAD_PICK = "That number isn't in the list. Reply with a number from the options."
_BAD_SKILL = "There's no skill {number} in that list. Use a number from the skills I just listed."
_PICKER_EVENTS = "picker-events.jsonl"
_PAYLOAD_CLAUSE = "full list is in the result payload"
_DETAILS_CLAUSE = "full list is in query details"


def _session_dir_for(state: SessionState) -> Path:
    """Where this session's files live — the same key save_session() writes to.

    Resolved before the state is replaced by a fresh session, so a reset
    deletes the files of the conversation being discarded rather than the new
    empty one's, which does not exist on disk yet.
    """
    return sessions_dir() / (state.name or state.session_id)


@dataclass(frozen=True)
class ChatReply:
    text: str
    quit: bool = False
    source_note: str | None = None  # e.g. "ESCO" only for map facts
    bound_label: str | None = None
    pending_count: int = 0
    #: What *this* reply asks the user for: "choice" (it just offered a numbered list) or
    #: "confirm" (a yes/no is waiting). `pending_count` stays the number of options still open,
    #: which survives a pick so the user can pick another; this field does not.
    pending: Literal["choice", "confirm"] | None = None
    # Set by /model. The caller owns the client for the process lifetime, so a
    # switch has to travel back out rather than be applied in here.
    new_llm_client: LLMClient | None = None
    # /login. The kernel has no console, and the key must not travel through
    # the normal input path, so the prompt is the caller's job.
    request_key: bool = False
    # /model with no argument. The picker needs a terminal, which the kernel
    # does not have, so the caller runs it and reports back.
    request_model_pick: bool = False
    #: Populated when ``TA_UNDERSTAND`` is on (Task W2.1).
    level: Literal[0, 1, 2, 3] | None = None
    understand_by: Literal["rule", "model"] | None = None
    clarify_options: tuple[str, ...] = ()


class TurnRunner(Protocol):
    def __call__(
        self,
        question: str,
        *,
        bound_node: NodeRef | None = None,
        bound_nodes: dict[str, NodeRef] | None = None,
        force_capability: str | None = None,
        area: AreaRequest | None = None,
        suite: str | None = None,
    ) -> TurnOutcome: ...


def handle_line(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None = None,
    intent_llm_client: LLMClient | None = None,
    answer_llm_client: LLMClient | None = None,
    registry: SuiteRegistry | None = None,
    on_capability: Callable[[], None] | None = None,
    web: bool = False,
) -> ChatReply:
    """One line in, one reply out, and what the reply asks for (`ChatReply.pending`)."""
    listed_before = state.pending  # a new list object means this turn made a new list
    reply = _handle_line_core(
        state, text, runner=runner, llm_client=llm_client,
        intent_llm_client=intent_llm_client, answer_llm_client=answer_llm_client,
        registry=registry, on_capability=on_capability, web=web,
    )  # fmt: skip
    asks: Literal["choice", "confirm"] | None = None
    if state.pending_call is not None:
        asks = "confirm"
    elif state.pending and state.pending is not listed_before:
        asks = "choice"
    return replace(reply, pending=asks)


def _handle_line_core(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None = None,
    intent_llm_client: LLMClient | None = None,
    answer_llm_client: LLMClient | None = None,
    registry: SuiteRegistry | None = None,
    on_capability: Callable[[], None] | None = None,
    web: bool = False,
) -> ChatReply:
    """Mutate state (transcript, binding, pending). Never search for a bare number.

    One line is one turn with one clock (``turn_deadline``): every model call it
    makes, from narrowing to phrasing, shares it. ``on_capability`` is called when a
    plain-language line starts a capability, so Esc can wait for it as for a slash command.
    """
    if _SECRET.search(text) and not text.lstrip().startswith(("/connect", "/login")):
        # Never recorded, sent or logged: a pasted API key cannot reach history or a model.
        # (/connect and /login with an arg record only the command word in their own branch.)
        return _reply(state, SECRET_REFUSE)
    capability = capability_command(text)
    if capability is not None:
        # /map /discover /roadmap /successors /predecessors /tag: batch work that runs for minutes.
        # No turn clock, no model call, never a chat turn (no runner, no run-log record).
        # It does run under the reader's cancel scope: Esc stops it at the next item, and a
        # stopped command writes nothing and leaves the session as it was (no transcript line).
        name, argument = capability
        try:
            reply = run_slash(name, argument, registry or default_suite_registry())
        except TurnCancelled:
            return _reply(state, STOPPED)
        return _finish(state, text, reply)

    def start(call: Call, *, prefix: str = "", **how: Any) -> ChatReply:
        if on_capability is not None:
            on_capability()
        try:
            if web:
                how["web"] = True
            reply = run_call(call, registry or default_suite_registry(), **how)
        except TurnCancelled:
            return _reply(state, STOPPED)
        return _finish(state, text, prefix + reply)

    held = state.pending_call
    if held is not None:
        state.pending_call = None
        if is_bare_yes(text):
            return start(Call.model_validate(held))
        if _BARE_NO.match(text):
            return _finish(state, text, TAG_CANCELLED)
    with turn_deadline():
        set_language(state.language)
        decided = _decide(
            state,
            text,
            runner=runner,
            llm_client=answer_llm_client or llm_client,
            intent_llm_client=intent_llm_client or llm_client,
            registry=registry,
            web=web,
        )
        if not isinstance(decided, Routed):
            return decided or _handle_line(
                state,
                text,
                runner=runner,
                llm_client=answer_llm_client or llm_client,
            )
    # Outside the turn clock: a capability can run for minutes (the slash-command rule).
    call = decided.call
    if call.capability == "tag" and call.input.get("no_llm") is False:
        if not uses_chat_phrasing(llm_client):
            call = call.model_copy(update={"input": {**call.input, "no_llm": True}})
            return start(call, prefix=TAG_NO_MODEL + "\n", by=decided.by)
        state.pending_call = call.model_dump(mode="json")
        return _finish(state, text, _tag_confirm(call, registry or default_suite_registry()))
    if (
        understand_enabled()
        and call.capability == "discover"
        and len(call.input.get("items") or []) > 20
    ):
        state.pending_call = call.model_dump(mode="json")
        count = len(call.input.get("items") or [])
        return replace(
            _finish(
                state,
                text,
                f"Found {count} items to map across the taxonomies. Reply **yes** to start.",
            ),
            level=3,
            understand_by="rule" if decided.by == "keyword" else "model",
        )
    started_reply = start(call, by=decided.by, file=decided.file)
    if understand_enabled():
        return replace(
            started_reply,
            level=3 if call.capability == "tag" and not call.input.get("no_llm", True) else 1,
            understand_by="rule" if decided.by == "keyword" else "model",
        )
    return started_reply


def _log_understand(text: str, decision: Decision) -> None:
    if decision.intent == "command":
        return
    try:
        s = decision.stage
        record = RunLogRecord(
            suite="engine",
            plan=["understand", decision.intent],
            question=text,
            efficiency=EfficiencyInfo(heuristic_intent=decision.by == "rule"),
            decision={
                "by": decision.by,
                "level": decision.level,
                "intent": decision.intent,
                "capability": decision.capability,
            },
            gen_ai=(
                GenAIUsage(provider_name=s.provider_name, request_model=s.request_model)
                if s
                else GenAIUsage()
            ),
        )
        if s is not None:
            record = with_extra_stages(record, [s])
        append_record(record)
    except Exception:  # noqa: BLE001 - never fail a turn over run-log I/O
        _log.warning("failed to write understand run-log record", exc_info=True)


def _log_route(text: str, routed: Routed | Clarify) -> None:
    try:
        s = routed.stage
        plan = ["route", routed.call.capability if isinstance(routed, Routed) else "clarify"]
        record = RunLogRecord(
            suite="engine",
            plan=plan,
            question=text,
            gen_ai=(
                GenAIUsage(provider_name=s.provider_name, request_model=s.request_model)
                if s
                else GenAIUsage()
            ),
        )
        if s is not None:
            record = with_extra_stages(record, [s])
        append_record(record)
    except Exception:  # noqa: BLE001 - never fail a turn over run-log I/O
        _log.warning("failed to write route run-log record", exc_info=True)


def _tag_confirm(call: Call, registry: SuiteRegistry) -> str:
    path = str(call.input["path"])
    _, files = discover_tag_files(Path(path))
    suites = call.input.get("suites") or default_tag_suites(registry.available)
    return TAG_CONFIRM.format(
        model=current_choice().label(),
        count=len(suites),
        suites=", ".join(suites),
        files=len(files),
        path=path,
    )


def _draft_from_decision(decision: Decision) -> PlanDraft | None:
    cap = decision.capability
    if cap not in ("locate", "connect", "compare", "pathfind"):
        return None
    target = "connect" if cap == "compare" else cap
    args = decision.args
    if cap in ("compare", "pathfind"):
        a = str(args.get("from") or "").strip()
        b = str(args.get("to") or "").strip()
        if not a or not b:
            return None
        return PlanDraft(
            target=target,  # type: ignore[arg-type]
            subject=a,
            secondary_subject=b,
            language=decision.language,
        )
    subj = str(args.get("subject") or "").strip()
    if not subj:
        return None
    rel_filter = args.get("relation_filter")
    return PlanDraft(
        target=target,  # type: ignore[arg-type]
        subject=subj,
        relation_filter=rel_filter if rel_filter in ("essential", "optional") else None,
        language=decision.language,
    )


def _decide_with_understand(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
    intent_llm_client: LLMClient | None,
    registry: SuiteRegistry | None,
    web: bool = False,
) -> Routed | ChatReply | None:
    available = (registry or default_suite_registry()).available
    decision = understand(
        text,
        None,
        state,
        intent_llm_client or llm_client,
        available,
    )
    _log_understand(text, decision)
    if decision.language:
        state.language = decision.language
        set_language(decision.language)

    if decision.intent == "command":
        return replace(
            _handle_command(state, text),
            level=0,
            understand_by=decision.by,
        )
    # The model's own wording for a greeting, an "about", a help or a refusal. The terminal keeps
    # its chat reply for smalltalk and help; the canned texts below answer only when the model
    # gave none (it failed, or its wording named an id).
    if decision.reply and (
        web or decision.intent in ("about_ta", "refuse") or not uses_chat_phrasing(llm_client)
    ):
        return replace(
            _finish(state, text, decision.reply),
            level=0,
            understand_by=decision.by,
        )
    if decision.intent == "help":
        if not web and uses_chat_phrasing(llm_client):
            reply = _handle_line(state, text, runner=runner, llm_client=llm_client)
            return replace(reply, level=0, understand_by=decision.by)
        return replace(
            _finish(state, text, what_can_do_text(web=web)),
            level=0,
            understand_by=decision.by,
        )
    if decision.intent == "about_ta":
        return replace(_finish(state, text, ABOUT_TA), level=0, understand_by=decision.by)
    if decision.intent == "smalltalk":
        if not web and uses_chat_phrasing(llm_client) and not decision.args.get("bye"):
            reply = _handle_line(state, text, runner=runner, llm_client=llm_client)
            return replace(reply, level=0, understand_by=decision.by)
        head = text.strip().casefold()
        thanked = bool(decision.args.get("thanks")) or head.startswith(("thank", "gracias", "tack"))
        spanish, swedish = (
            head.startswith(("hola", "gracias", "buen")),
            head.startswith(("hej", "tack")),
        )
        if decision.args.get("bye"):
            msg = BYE_REPLY
        elif spanish:
            msg = THANKS_REPLY_ES if thanked else GREETING_ES
        elif swedish:
            msg = THANKS_REPLY_SV if thanked else GREETING_SV
        else:
            msg = THANKS_REPLY if thanked else GREETING
        return replace(_finish(state, text, msg), level=0, understand_by=decision.by)
    if decision.intent == "refuse":
        reason = decision.args.get("reason")
        msg = (
            CATALOGUE_REFUSE
            if reason == "catalogue"
            else ADVICE_REFUSE
            if reason == "advice"
            else SCOPE_REFUSE
        )
        return replace(_finish(state, text, msg), level=0, understand_by=decision.by)
    if decision.intent == "clarify":
        return replace(
            _finish(state, text, decision.clarify or ROUTE_CLARIFY),
            level=0,
            understand_by=decision.by,
            clarify_options=tuple(decision.clarify_options),
        )
    if decision.intent in ("pick", "show_suite", "chat", "recall", "followup", "chat_route"):
        reply = _handle_line(state, text, runner=runner, llm_client=llm_client)
        return replace(reply, level=decision.level, understand_by=decision.by)
    if decision.intent == "confirm":
        return None

    if decision.intent == "have_want":
        have = str(decision.args.get("have") or "").strip()
        want = str(decision.args.get("want") or "").strip()
        if have and not turn_cancelled():
            write_skill(have)
        current, _ = profile_titles()
        if current and want:
            draft = PlanDraft(
                target="pathfind",
                subject=current,
                secondary_subject=want,
                profile_intent="goal",
                language=decision.language,
            )
            q = f"path from {current} to {want}"
        elif want:
            draft = PlanDraft(
                target="connect",
                subject=want,
                profile_intent="goal",
                language=decision.language,
            )
            q = want
        else:
            draft = None
            q = text
        preface = f"Noted that you already know **{have}**." if have else ""
        reply = _handle_map(
            state,
            text,
            runner=runner,
            llm_client=llm_client,
            question=q,
            preface=preface,
            preset_draft=draft,
            plan_effort="low",
        )
        return replace(reply, level=decision.level, understand_by=decision.by)

    cap = decision.capability
    if cap in ("map", "discover", "roadmap", "successors", "predecessors", "tag"):
        return Routed(
            call=Call(capability=cap, input=decision.args),
            by="keyword" if decision.by == "rule" else "model",
            file=decision.file,
            stage=decision.stage,
        )

    suite = decision.suites[0] if decision.suites and len(decision.suites) == 1 else None
    preface = SALARY_NOTE if (suite == "bls" and decision.args.get("suite") == "bls") else ""
    draft = _draft_from_decision(decision)
    question = (
        str(decision.args.get("subject") or "").strip()
        if cap in ("locate", "connect") and decision.args.get("subject")
        else text
    )
    reply = _handle_map(
        state,
        text,
        runner=runner,
        llm_client=llm_client,
        question=question,
        preface=preface,
        suite=suite,
        preset_draft=draft,
        plan_effort="low" if decision.level == 2 else "none",
    )
    return replace(reply, level=decision.level, understand_by=decision.by)


def _decide(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
    registry: SuiteRegistry | None,
    intent_llm_client: LLMClient | None = None,
    web: bool = False,
) -> Routed | ChatReply | None:
    if understand_enabled():
        return _decide_with_understand(
            state,
            text,
            runner=runner,
            llm_client=llm_client,
            intent_llm_client=intent_llm_client,
            registry=registry,
            web=web,
        )
    kind = route_line(text).kind
    if kind not in ("map", "advice"):
        return None
    refusal = out_of_scope(text)
    if refusal:
        return _finish(state, text, refusal)
    # The same default a run would use: no registry passed must not read as "nothing attached".
    available = (registry or default_suite_registry()).available
    intent_client = intent_llm_client or llm_client
    if kind == "advice":
        # "should I ..." / "what do I learn first" that names the jobs or the skill is a
        # graph question; without names it stays the personal-advice refusal.
        asked = route(text, llm_client=intent_client, available=available)
        if isinstance(asked, Routed) and asked.call.capability in (
            "roadmap",
            "successors",
            "predecessors",
        ):
            _log_route(text, asked)
            return asked
        return None
    if state.bindings and is_facts_followup(text, state.bindings) and not salary_subject(text):
        return None
    subject = salary_subject(text)
    if subject == "" or (subject and "bls" not in available):
        return _finish(state, text, SALARY_REFUSE)
    if subject:
        return _handle_map(
            state,
            text,
            runner=runner,
            llm_client=llm_client,
            question=subject,
            suite="bls",
            preface=SALARY_NOTE,
        )
    routed = route(text, llm_client=intent_client, available=available)
    if routed is None:
        return None
    _log_route(text, routed)
    return routed if isinstance(routed, Routed) else _finish(state, text, routed.text)


def _handle_line(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None = None,
) -> ChatReply:
    routed = route_line(text)
    if routed.kind == "command":
        return _handle_command(state, text)
    if routed.kind == "help_plain":
        intro = phrase_chat(
            llm_client,
            user_text=model_view(state, text),
            fallback=HELP_INTRO,
            hint=(
                "User asked what you can do. One short paragraph, then they will see commands."
                + _bound_title_hint(state)
            ),
        )
        body = f"{intro}\n\n{COMMANDS_BLOCK}" if uses_chat_phrasing(llm_client) else HELP_TEXT
        return _finish(state, text, body)
    if routed.kind == "greet":
        thanked = text.strip().casefold().startswith("thank")
        said = phrase_chat(
            llm_client,
            user_text=model_view(state, text),
            fallback="You're welcome. Name another job or skill whenever you like."
            if thanked
            else GREETING,
            hint=(
                "User thanked you. One short sentence; offer a next step. Do not welcome "
                "them again or introduce yourself."
                if thanked
                else "User greeted you. Invite them to name a job or skill. "
                "Do not look anything up."
            )
            + _bound_title_hint(state),
        )
        return _finish(state, text, said)
    if routed.kind == "advice":
        current, goal = profile_titles()
        compared = (state.recent[-2], state.recent[-1]) if _compared_last(state) else None
        grounded = advice_plan(text, current=current, goal=goal, compared=compared)
        if grounded is not None:
            return _handle_map(
                state,
                text,
                runner=runner,
                llm_client=llm_client,
                question=grounded.question,
                preface=grounded.preface,
            )
        said = phrase_chat(
            llm_client,
            user_text=text,
            fallback=ADVICE_REFUSE,
            hint="Refuse personal advice. Offer to locate a title or list skills of a bound job.",
        )
        return _finish(state, text, said)
    if routed.kind == "catalogue":
        said = phrase_chat(
            llm_client,
            user_text=text,
            fallback=CATALOGUE_REFUSE,
            hint=(
                "User asked to list every job or occupation. Refuse a full dump. "
                "Offer to pin one title. Do not invent a catalogue." + _bound_title_hint(state)
            ),
        )
        return _finish(state, text, said)
    if routed.kind == "pick":
        return _handle_pick(
            state,
            text,
            routed.pick or 0,
            runner=runner,
            llm_client=llm_client,
            numbers=routed.picks,
        )
    if is_expand_list(text) or (is_bare_yes(text) and can_expand_connect(state.last_result)):
        return _handle_expand(state, text, runner=runner)
    if routed.kind == "show_suite":
        return _handle_show(state, text, routed.show_token or "")
    if routed.kind == "chat":
        return _handle_chat(state, text, llm_client=llm_client)
    if routed.kind == "recall":
        return _finish(state, text, recall_reply(text, state.recent, recent_episodes(limit=30)))
    if (state.pending or state.areas) and _may_narrow(state, routed.text):
        narrowed = _handle_narrow(state, routed.text, runner=runner, llm_client=llm_client)
        if narrowed is not None:
            return narrowed
    mention = parse_skill_mention(text)
    stored = state.last_result
    if mention is None and stored is not None and can_expand_connect(stored):
        mention = skill_index_by_label(stored, text)
    if mention is not None and can_expand_connect(stored):
        return _focus_skill(state, mention, text, runner=runner, llm_client=llm_client)
    return _handle_map(state, routed.text, runner=runner, llm_client=llm_client)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _record(state: SessionState, role: Literal["user", "assistant", "system"], text: str) -> None:
    state.transcript.append(TranscriptLine(role=role, text=text, ts=_now()))


def _set_bind(state: SessionState, node: NodeRef) -> None:
    label = (node.pref_label or "").strip()
    if not label or label.casefold() == "none":
        return
    state.bindings[node.suite] = node
    state.binding = LastBinding(node=node)


def _apply_profile_intent(intent: str | None, node: NodeRef) -> None:
    """Write what the user said about themselves; a plain lookup writes nothing."""
    if turn_cancelled():
        return  # the user stopped waiting: an abandoned turn writes nothing
    if intent == "goal":
        write_goal(node)
    elif intent == "reject":
        write_rejected(node)
    elif intent == "standing":
        write_standing(node)


def _bound_status(state: SessionState) -> str | None:
    if len(state.bindings) > 1:
        return " · ".join(
            f"{suite_heading(suite)} {node.pref_label}" for suite, node in state.bindings.items()
        )
    if state.binding is not None:
        return state.binding.node.pref_label
    if state.bindings:
        return next(iter(state.bindings.values())).pref_label
    return None


def _reply(
    state: SessionState,
    text: str,
    *,
    quit: bool = False,
    source_note: str | None = None,
    new_llm_client: LLMClient | None = None,
    request_key: bool = False,
    request_model_pick: bool = False,
) -> ChatReply:
    return ChatReply(
        text=text,
        quit=quit,
        source_note=source_note,
        new_llm_client=new_llm_client,
        request_key=request_key,
        request_model_pick=request_model_pick,
        bound_label=_bound_status(state),
        pending_count=len(state.pending),
    )


def _finish(state: SessionState, user_text: str, assistant_text: str) -> ChatReply:
    _record(state, "user", user_text)
    _record(state, "assistant", assistant_text)
    return _reply(state, assistant_text)


def _copy_into(state: SessionState, loaded: SessionState) -> None:
    """Replace every field of ``state`` in place.

    Field-by-field copying missed ``bindings`` and ``last_results``: after
    ``/reset`` the old per-suite binding kept steering turns and was saved back
    to disk. Iterating the model's fields means a new field cannot be missed.
    """
    for field_name in SessionState.model_fields:
        setattr(state, field_name, copy.deepcopy(getattr(loaded, field_name)))


def _handle_command(state: SessionState, text: str) -> ChatReply:
    try:
        command = parse_command(text)
    except UnknownCommand as exc:
        return _finish(state, text, UNKNOWN_COMMAND.format(token=str(exc)))

    assert command is not None
    if command.name == "quit":
        return _reply(state, "", quit=True)
    if command.name == "help":
        return _finish(state, text, HELP_TEXT)
    if command.name == "save":
        _record(state, "user", text)
        previous_name = state.name
        try:
            path = save_session(state, name=command.argument)
        except ValueError:
            state.name = previous_name
            message = "Session names use letters, digits, - and _ only (up to 64)."
            _record(state, "assistant", message)
            return _reply(state, message)
        message = f"Saved session to {path}"
        _record(state, "assistant", message)
        return _reply(state, message)
    if command.name == "resume":
        try:
            loaded = (
                load_last()
                if command.argument in (None, "", "last")
                else load_session(command.argument)
            )
        except (OSError, ValueError, KeyError):
            return _finish(state, text, f"No saved session named {command.argument!r}.")
        _copy_into(state, loaded)
        message = f"Resumed session {state.name or state.session_id}."
        return _finish(state, text, message)
    if command.name == "reset":
        # Session scope: forget the conversation, keep who the user is. The
        # session's own files go too — the transcript is the largest store of
        # the user's own words and previously survived every reset, since
        # erase_person() only covered the profile and the episode table.
        # A session the user named with /save is something they asked to keep:
        # step away from it instead of erasing it.
        saved_name = state.name
        old_dir = _session_dir_for(state)
        fresh = new_session()
        _copy_into(state, clear_conversation(fresh))
        if saved_name:
            return _finish(
                state,
                text,
                f"Starting a fresh conversation. Saved session {saved_name!r} is kept; "
                f"/resume {saved_name} to go back.",
            )
        erased = erase_session(old_dir)
        return _finish(state, text, f"{erase_summary(erased)} Starting a fresh conversation.")
    if command.name == "reset-all":
        # Full scope: conversation, profile, episode history, any externally
        # configured run-log, and a VACUUM so the bytes leave the file. A mentee
        # who asks to be forgotten must actually be.
        old_dir = _session_dir_for(state)
        fresh = new_session()
        _copy_into(state, clear_conversation(fresh))
        erased = erase_all(session_dir=old_dir)
        return _finish(state, text, f"{erase_summary(erased)} Forgotten.")
    if command.name == "model":
        if command.argument is None:
            _record(state, "user", text)
            return _reply(state, "", request_model_pick=True)
        return _handle_model(state, text, command.argument)
    if command.name == "connect":
        used = text.split()[0]
        if command.argument is not None:
            return _finish(
                state,
                used,
                f"For security, do not paste a key after {used}. Run {used}, then paste it at the "
                "hidden prompt.",
            )
        _record(state, "user", used)
        return _reply(state, "", request_key=True)
    return _finish(state, text, UNKNOWN_COMMAND.format(token=text.split()[0]))


def _handle_model(state: SessionState, text: str, argument: str) -> ChatReply:
    """List free models, or switch to one. Never leaves the session clientless."""
    catalogue: list[FreeModel] = []
    if argument.isascii() and argument.isdigit():
        catalogue, note = load_catalogue()
        if note:
            return _finish(state, text, f"Did not switch: {note}")

    try:
        choice = resolve(argument, catalogue)
        client = apply(choice)
    except SwitchError as exc:
        return _finish(state, text, f"Did not switch: {exc}")

    _record(state, "user", text)
    message = f"Now using {choice.label()}."
    _record(state, "assistant", message)
    return _reply(state, message, new_llm_client=client)


def _last_map_query(state: SessionState) -> str:
    for line in reversed(state.transcript):
        if line.role == "user" and route_line(line.text).kind == "map":
            return line.text
    return ""


def _write_picker_event(
    state: SessionState, *, query: str, pending: list[PendingChoice], chosen_id: str
) -> None:
    key = state.name or state.session_id
    directory = sessions_dir() / key
    directory.mkdir(parents=True, exist_ok=True)
    event = {
        "query": query,
        "candidates": [choice.node.id for choice in pending],
        "chosen_id": chosen_id,
        "timestamp": _now(),
    }
    with (directory / _PICKER_EVENTS).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")


def _bound_title_hint(state: SessionState) -> str:
    if state.binding is None:
        return ""
    return f" Bound title this session: {state.binding.node.pref_label}. Do not pretend you forgot."


def _pick_example(pending: Sequence[PendingChoice]) -> str:
    """ "1 11": the first number of each suite's list."""
    firsts: dict[str, int] = {}
    for choice in pending:
        firsts.setdefault(choice.node.suite, choice.number)
    return " ".join(str(number) for number in firsts.values())


def _handle_pick(
    state: SessionState,
    text: str,
    number: int,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
    numbers: tuple[int, ...] = (),
) -> ChatReply:
    numbers = numbers or (number,)
    if not state.pending:
        if len(numbers) == 1 and can_expand_connect(state.last_result):
            return _focus_skill(state, number, text, runner=runner, llm_client=llm_client)
        _record(state, "user", text)
        _record(state, "assistant", _NO_PENDING)
        return _reply(state, _NO_PENDING)
    _record(state, "user", text)
    try:
        nodes = [bind_pick(state.pending, n) for n in numbers]
    except ValueError:
        if len(numbers) == 1 and can_expand_connect(state.last_result):
            return _focus_skill(
                state, number, text, runner=runner, llm_client=llm_client, record_user=False
            )
        _record(state, "assistant", _BAD_PICK)
        return _reply(state, _BAD_PICK)
    if len({node.suite for node in nodes}) != len(nodes):
        message = t("one_per_suite", example=_pick_example(state.pending))
        _record(state, "assistant", message)
        return _reply(state, message)

    picked_suites = {node.suite for node in nodes}
    lists_before = list(state.pending)
    for node in nodes:
        _set_bind(state, node)
        state.recent = remember(state.recent, node.pref_label)
        _apply_profile_intent(state.pending_profile_intent, node)
        _write_picker_event(
            state, query=_last_map_query(state), pending=lists_before, chosen_id=node.id
        )
    state.pending_profile_intent = None
    state.areas = []

    compares = [node for node in nodes if node.suite in state.pending_compare]
    pathfinds = [node for node in nodes if node.suite in state.pending_pathfind]
    if not compares and not pathfinds:
        titles = [node.pref_label for node in nodes]
        message = (
            t("bound", title=titles[0])
            if len(titles) == 1
            else t("bound_many", titles=" · ".join(titles))
        )
        _record(state, "assistant", message)
        return _reply(state, message)

    # The compares/pathfinds that waited on these picks: each runs in its own
    # suite only, with the chosen title. A suite not picked keeps its list.
    waiting = {
        suite: value for suite, value in state.pending_compare.items() if suite not in picked_suites
    }
    pathfind_waiting = {
        suite: value
        for suite, value in state.pending_pathfind.items()
        if suite not in picked_suites
    }
    other_lists = [c for c in lists_before if c.node.suite not in picked_suites]
    # A snapshot: each resumed compare/pathfind resets the session's own record.
    to_resume = dict(state.pending_compare)
    to_resume_pathfind = dict(state.pending_pathfind)
    parts: list[str] = []
    for node in compares:
        first, second, side = to_resume[node.suite]
        pair = (node.pref_label, second) if side == "1" else (first, node.pref_label)
        reply = _handle_map(
            state,
            f"compare {pair[0]} and {pair[1]}",
            runner=runner,
            llm_client=llm_client,
            suite=node.suite,
        )
        parts.append(reply.text)
    for node in pathfinds:
        start, target, side = to_resume_pathfind[node.suite]
        pair = (node.pref_label, target) if side == "start" else (start, node.pref_label)
        reply = _handle_map(
            state,
            f"path from {pair[0]} to {pair[1]}",
            runner=runner,
            llm_client=llm_client,
            suite=node.suite,
        )
        parts.append(reply.text)
    still_waiting = {**waiting, **pathfind_waiting}
    if still_waiting and other_lists:
        renumbered = _renumber_pending(other_lists, start=len(state.pending) + 1)
        state.pending = [*state.pending, *renumbered]
        state.pending_compare.update(waiting)
        state.pending_pathfind.update(pathfind_waiting)
        for suite in still_waiting:
            choices = [c for c in renumbered if c.node.suite == suite]
            if choices:
                picker = render_picker("", choices, omitted=0, intro=" ", include_source=False)
                block = f"{t('still_waiting', suite=suite_heading(suite))}\n\n{picker.strip()}"
                parts.append(block)
                _record(state, "assistant", block)
    return _reply(
        state, "\n\n---\n\n".join(parts), source_note=_source_note_for(tuple(state.last_results))
    )


def _focus_skill(
    state: SessionState,
    number: int,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
    record_user: bool = True,
) -> ChatReply:
    if record_user:
        _record(state, "user", text)
    stored = state.last_result
    miss = _BAD_SKILL.format(number=number)
    if stored is None:
        _record(state, "assistant", miss)
        return _reply(state, miss)
    try:
        skill = skill_from_connect(stored, number)
    except ValueError:
        _record(state, "assistant", miss)
        return _reply(state, miss)

    occupation = (
        state.binding.node.pref_label if state.binding is not None else stored.nodes[0].pref_label
    )
    neighbors: list[NodeRef] = []
    phrase_result = stored
    lowered = text.casefold()
    wants_neighbors = any(
        word in lowered for word in ("neighbor", "neighbour", "related", "who uses")
    )
    if wants_neighbors and followup_connect_request("neighbors of that", skill) is not None:
        outcome = runner(
            "neighbors of that",
            bound_node=skill,
            force_capability=CAPABILITY_CONNECT,
        )
        phrase_result = outcome.result
        neighbors = phrase_result.nodes[1:] if phrase_result.nodes else []
    else:
        phrase_result = AgentResult(
            capability="locate",
            suite=skill.suite,
            nodes=[skill],
            evidence=list(stored.evidence),
            confidence=stored.confidence,
        )

    fallback = f"Skill {number} on {occupation}: {skill.pref_label} (id {skill.id})"
    message = phrase_map(
        llm_client,
        question=text,
        result=phrase_result,
        fallback=fallback,
        card=skill_card(skill, number=number, occupation=occupation, neighbors=neighbors),
    )
    _record(state, "assistant", message)
    source = suite_heading(phrase_result.suite) if phrase_result.suite else None
    return _reply(state, message, source_note=source)


def _map_answer(text: str) -> str:
    """Kernel-only rewrite of CLI JSON prose for chat."""
    return text.replace(_PAYLOAD_CLAUSE, _DETAILS_CLAUSE)


def _turn_results(outcome: TurnOutcome) -> tuple[AgentResult, ...]:
    if outcome.results:
        return outcome.results
    return (outcome.result,)


def _source_note_for(results: tuple[AgentResult, ...]) -> str | None:
    names: list[str] = []
    for result in results:
        if not result.suite:
            continue
        label = suite_heading(result.suite)
        if label not in names:
            names.append(label)
    return " · ".join(names) if names else None


def _connect_bridge_intro(results: Sequence[AgentResult]) -> str:
    """GAP B: frame stacked per-suite connect blocks as one answer, not two.

    Skills never merge across suites here — ARCHITECTURE.md is explicit that
    node ids are suite-scoped and there is no cross-suite identity without an
    explicit crosswalk, so pretending ESCO's and O*NET's skill lists are "the
    same list" would be a real correctness bug, not a formatting nicety. This
    only adds one framing sentence above the full, still-separate per-suite
    cards that follow — no information is dropped or merged.

    Deterministic, no LLM call: the framing is fixed prose, and the team is
    already watching latency, so this does not add a network round trip to
    every multi-suite connect turn.
    """
    hits = [r for r in results if r.capability == "connect" and r.nodes]
    headings: list[str] = []
    for result in hits:
        heading = suite_heading(result.suite) if result.suite else "Map"
        if heading not in headings:
            headings.append(heading)
    if len(headings) < 2:
        return ""
    if len(headings) == 2:
        joined = f"{headings[0]} and {headings[1]}"
    else:
        joined = ", ".join(headings[:-1]) + f", and {headings[-1]}"
    return (
        f"{joined} both answer this — separate official records, not one shared id. "
        "Here is what each map's skills say:"
    )


def _connect_more_hint(result: AgentResult) -> str:
    """GAP F: name the words that actually widen a truncated skill list.

    ``connect_card``/``summarize_result`` already preview CONNECT_PREVIEW_CAP
    skills; beyond that, ``is_expand_list`` already understands "show more
    skills" (session.followup) — the gap was that nothing ever told the user
    those words work. Returns "" when there is nothing left to expand to.
    """
    if result.capability != "connect" or not result.nodes or "transitions" in result.warnings:
        return ""
    if len(result.nodes) - 1 <= CONNECT_PREVIEW_CAP:
        return ""
    return CONNECT_MORE_HINT


def _renumber_pending(choices: list[PendingChoice], *, start: int) -> list[PendingChoice]:
    return [
        PendingChoice(number=start + index, node=choice.node, group_label=choice.group_label)
        for index, choice in enumerate(choices)
    ]


def _prose_then_facts(phrased: str, fallback: str, facts: str) -> str:
    """Model prose may introduce the facts; it never replaces them.

    With a real model the phrased text used to *replace* the deterministic list,
    so a connect turn showed no skill names at all (the prompt forbids numbered
    lists) and a locate turn lost its id/confidence line although the prompt
    promised it is "printed under your text".
    """
    if phrased.strip() == fallback.strip():
        return fallback
    return f"{phrased}\n\n{facts}"


def _locate_fact_line(result: AgentResult) -> str:
    """The graph facts under a phrased locate answer — no raw ids in user text."""
    if not result.nodes:
        return ""
    top = result.nodes[0]
    confidence = (
        t("map_confidence", percent=f"{result.confidence:.0%}")
        if result.confidence is not None
        else ""
    )
    return t("map_record", title=top.pref_label, kind=top.kind, confidence=confidence)


def _render_unique_block(
    result: AgentResult,
    *,
    question: str,
    llm_client: LLMClient | None,
    heading: str | None,
) -> str:
    fallback = _map_answer(summarize_result(result))
    if result.capability == "connect" and result.nodes:
        phrased = phrase_map(
            llm_client,
            question=question,
            result=result,
            fallback=fallback,
            card=connect_card(result),
        )
        body = _prose_then_facts(
            phrased, fallback, render_connect_list(result, cap=CONNECT_PREVIEW_CAP)
        )
        hint = _connect_more_hint(result)
        if hint and hint not in body:
            body = f"{body}\n\n{hint}"
    else:
        # The CLI summary carries node ids; chat shows the record line instead.
        fallback = _locate_fact_line(result) or fallback
        phrased = phrase_map(
            llm_client,
            question=question,
            result=result,
            fallback=fallback,
            card=locate_card(result),
        )
        body = _prose_then_facts(phrased, fallback, _locate_fact_line(result))
    if heading:
        # Plain ATX heading — TUI treats **bold** lines as picker group names.
        return f"## {heading}\n\n{body}"
    return body


def _remember_topic(state: SessionState, draft: PlanDraft | None, node: NodeRef) -> None:
    """Add this turn's title to the working set, as the user searched it."""
    subject = draft.subject if draft is not None and draft.subject else node.pref_label
    state.recent = remember(state.recent, subject)


def _compared_last(state: SessionState) -> bool:
    return (
        not state.bindings
        and len(state.recent) >= 2
        and any(result.capability == CAPABILITY_COMPARE for result in state.last_results)
    )


def _remember_compared(state: SessionState, draft: PlanDraft | None, result: AgentResult) -> None:
    if draft is not None and draft.subject and draft.secondary_subject:
        titles = [draft.subject, draft.secondary_subject]
    else:
        titles = [node.pref_label for node in result.nodes[:2]]
    for title in titles:
        state.recent = remember(state.recent, title)
    # After a compare, "it" could be either title: nothing stays bound.
    state.binding = None
    state.bindings.clear()


def _searched_for(question: str, draft: PlanDraft | None) -> str:
    """The words the search used ("nurse"), not the whole question, for a picker."""
    subject = draft.subject if draft is not None else None
    return subject.strip() if subject and subject.strip() else question


def _pathfind_unknown_profile_message(warnings: Sequence[str]) -> str | None:
    """None, or the honest "I don't know that yet" for a "my job"/"my goal"
    pathfind reference with nothing saved — never Locate's generic miss
    text, which blames the search for not knowing the user's job (#94)."""
    kinds = {w.split(":", 1)[1] for w in warnings if w.startswith("pathfind_profile_unknown:")}
    if not kinds:
        return None
    if kinds == {"job"}:
        return t("pathfind_unknown_job")
    if kinds == {"goal"}:
        return t("pathfind_unknown_goal")
    return t("pathfind_unknown_both")


def _from_single_outcome(
    state: SessionState,
    result: AgentResult,
    outcome: TurnOutcome,
    *,
    question: str,
    llm_client: LLMClient | None,
) -> ChatReply:
    state.last_result = result
    text = outcome.answer
    draft = getattr(outcome, "plan_draft", None)
    state.pending_profile_intent = None
    state.areas = []
    if "ambiguous" not in result.warnings:
        # A turn without a new list closes the old one: a later hint must not
        # narrow a list from several turns back.
        state.pending = []
        state.list_topic = ""
        state.pending_compare = {}
        state.pending_pathfind = {}
    if "ambiguous" in result.warnings:
        pending = choices_from_result(result)
        omitted = max(0, len(result.nodes) - len(pending))
        state.pending = pending
        state.pending_profile_intent = pick_intent(draft)
        state.binding = None
        state.bindings.clear()
        searched = _searched_for(question, draft)
        state.list_topic = searched
        _remember_pending_compare(state, draft, (result,))
        _remember_pending_pathfind(state, draft, (result,))
        # What was understood and what happens next, written in code (lead.py).
        intro = lead(question, draft, [result])
        text = render_picker(searched, pending, omitted=omitted, intro=intro)
        text = _with_areas(state, text, outcome, searched=searched, draft=draft)
    elif "not_found" in result.warnings:
        text = phrase_chat(
            llm_client,
            user_text=question,
            fallback=t("miss"),
            hint=(
                "Search missed. One or two sentences. It is a miss, not a maybe. "
                "Do not name occupations or skills as facts. Do not list related jobs."
            ),
            mode="miss",
        )
    elif result.capability == "locate" and result.nodes:
        _set_bind(state, result.nodes[0])
        _remember_topic(state, draft, result.nodes[0])
        _draft = getattr(outcome, "plan_draft", None)
        _apply_profile_intent(_draft.profile_intent if _draft else None, result.nodes[0])
        state.pending = []
        record = f"{_map_answer(outcome.answer)}\n\n{t('map_next')}"
        phrased = phrase_map(
            llm_client,
            question=question,
            result=result,
            fallback=record,
            card=locate_card(result),
        )
        if uses_chat_phrasing(llm_client) and phrased.strip() != record.strip():
            text = f"{phrased}\n\n{_locate_fact_line(result)}\n\n{t('map_next')}"
        else:
            text = record
    elif result.capability == "connect" and result.nodes:
        _set_bind(state, result.nodes[0])
        _remember_topic(state, draft, result.nodes[0])
        fallback = _map_answer(outcome.answer)
        if not uses_chat_phrasing(llm_client):
            fallback = f"{fallback}\n\n{t('map_next')}"
        phrased = phrase_map(
            llm_client,
            question=question,
            result=result,
            fallback=fallback,
            card=connect_card(result),
        )
        text = _prose_then_facts(
            phrased, fallback, render_connect_list(result, cap=CONNECT_PREVIEW_CAP)
        )
        hint = _connect_more_hint(result)
        if hint and hint not in text:
            text = f"{text}\n\n{hint}"
    elif result.capability == CAPABILITY_COMPARE:
        state.pending = []
        _remember_compared(state, draft, result)
        text = render_compare(result)
    elif result.capability == CAPABILITY_PATHFIND and len(result.nodes) >= 2:
        state.pending = []
        text = render_pathfind(result)
    elif (unknown_profile := _pathfind_unknown_profile_message(result.warnings)) is not None:
        text = unknown_profile
    elif "no_subject" in result.warnings:
        text = t("no_subject")
    else:
        text = _map_answer(outcome.answer)
    source = suite_heading(result.suite) if result.suite else None
    return _reply(state, text, source_note=source)


def _remember_pending_compare(
    state: SessionState, draft: PlanDraft | None, results: Sequence[AgentResult]
) -> None:
    """Keep "compare X and Y" alive, per suite, while a side waits for a pick there."""
    state.pending_compare = {}
    if draft is None or not draft.subject or not draft.secondary_subject:
        return
    for result in results:
        side = next(
            (w.split(":", 1)[1] for w in result.warnings if w.startswith("compare_side:")), None
        )
        if side:
            state.pending_compare[result.suite] = [draft.subject, draft.secondary_subject, side]


def _remember_pending_pathfind(
    state: SessionState, draft: PlanDraft | None, results: Sequence[AgentResult]
) -> None:
    """Keep "path from X to Y" alive, per suite, while a side waits for a pick there."""
    state.pending_pathfind = {}
    if draft is None or not draft.subject or not draft.secondary_subject:
        return
    for result in results:
        side = next(
            (w.split(":", 1)[1] for w in result.warnings if w.startswith("pathfind_side:")), None
        )
        if side:
            state.pending_pathfind[result.suite] = [draft.subject, draft.secondary_subject, side]


def _with_areas(
    state: SessionState,
    text: str,
    outcome: TurnOutcome,
    *,
    searched: str,
    draft: PlanDraft | None,
) -> str:
    """Offer "which area?" under a pick list when the search was broad."""
    kind = draft.kind if draft is not None and draft.kind else "occupation"
    state.areas = area_choices(getattr(outcome, "areas", None) or {}, query=searched, kind=kind)
    if not state.areas:
        return text
    return f"{text}\n\n{render_areas(state.areas)}"


def _narrowed_reply(
    state: SessionState, text: str, choices: list[PendingChoice], intro: str
) -> ChatReply:
    numbered = _renumber_pending(choices[:PICKER_LIMIT], start=1)
    state.pending = numbered
    state.areas = []
    state.binding = None
    state.bindings.clear()
    message = render_picker(
        text,
        numbered,
        omitted=max(0, len(choices) - len(numbered)),
        intro=intro,
        include_source=False,
    )
    _record(state, "assistant", message)
    return _reply(state, message, source_note=_source_note_for(tuple(state.last_results)))


def _area_titles(state: SessionState, choice: AreaChoice, *, runner: TurnRunner) -> list[NodeRef]:
    """Every title of the search inside one area; the shown list when unsupported."""
    request = AreaRequest(
        suite=choice.suite, code=choice.code, query=choice.query, kind=choice.kind
    )
    outcome = runner(choice.query, area=request)
    result = outcome.result
    if result.nodes:
        state.last_result = result
        state.last_results = [result]
        return list(result.nodes)
    return [c.node for c in state.pending if c.group_label == choice.label]


def _may_narrow(state: SessionState, text: str) -> bool:
    """Only a list still waiting for a choice is narrowed, and never by a statement.

    After a pick the list stays for number corrections ("actually 3"), but a
    sentence then is a new request. "I am not a nurse" or "compare the two" is
    never a hint about the list.
    """
    if state.binding is not None and not state.areas:
        return False
    if named_suites(text, tuple(SUITE_ALIASES)):
        # "elektriker enligt arbetsförmedlingen" names a taxonomy: a new
        # question, never a hint about the open list.
        return False
    return not is_statement(text) and pair_followup(text, state.recent) is None


def _names_title(text: str, label: str) -> bool:
    """The user typed the title itself, singular or plural."""
    said = text.strip().rstrip(".!?").casefold()
    title = label.casefold()
    return said in (title, f"{title}s") or f"{said}s" == title


def _handle_narrow(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
) -> ChatReply | None:
    """Narrow the open pick list, or None when ``text`` is a new request."""
    letter = area_by_letter(text, state.areas)
    if letter is not None:
        chosen_areas = [letter]
        options: list[PendingChoice] = []
    else:
        decision = narrow_decision(llm_client, text, state.pending, state.areas)
        if decision.action == "new":
            return None
        if not (decision.options or decision.areas):
            # About the list, but nothing on it fits: search again, keeping
            # the topic the list was for ("something with children, in healthcare").
            topic = state.list_topic
            if not topic:
                return None
            intent = state.pending_profile_intent
            reply = _handle_map(
                state, text, runner=runner, llm_client=llm_client, question=f"{text}, in {topic}"
            )
            if state.pending and state.pending_profile_intent is None:
                # "I want to become an engineer" … "something outdoors": a pick
                # from the new list is still the goal.
                state.pending_profile_intent = intent
            return reply
        options = [c for c in state.pending if c.number in decision.options]
        chosen_areas = [a for a in state.areas if a.letter in decision.areas]
        named = [c for c in options if _names_title(text, c.node.pref_label)]
        if len(named) == 1:
            # The user typed a listed title itself: that is a pick, not a hint.
            return _handle_pick(state, text, named[0].number, runner=runner, llm_client=llm_client)
    _record(state, "user", text)
    nodes = [c.node for c in options]
    for area in chosen_areas:
        nodes.extend(_area_titles(state, area, runner=runner))
    unique: list[NodeRef] = []
    for node in nodes:
        if all(node.id != kept.id for kept in unique):
            unique.append(node)
    if not unique:
        message = t("narrow_none")
        _record(state, "assistant", message)
        return _reply(state, message)
    choices = [PendingChoice(number=i, node=n) for i, n in enumerate(unique, start=1)]
    if chosen_areas and not options:
        names = ", ".join(f"**{a.label}**" for a in chosen_areas)
        intro = t("narrow_area", names=names, query=chosen_areas[0].query)
    else:
        intro = t("narrow_fit", text=text.strip())
    return _narrowed_reply(state, text, choices, intro)


def _stacked_cards(
    results: tuple[AgentResult, ...],
    *,
    question: str,
    llm_client: LLMClient | None,
) -> str:
    blocks: list[str] = []
    for result in results:
        heading = suite_heading(result.suite) if result.suite else "Map"
        if result.nodes and "ambiguous" not in result.warnings:
            blocks.append(
                _render_unique_block(
                    result, question=question, llm_client=llm_client, heading=heading
                )
            )
        else:
            blocks.append(f"## {heading}\n\n{_map_answer(summarize_result(result))}")
    return "\n\n---\n\n".join(blocks)


def _handle_show(state: SessionState, text: str, token: str) -> ChatReply:
    _record(state, "user", text)
    known = tuple(dict.fromkeys([*[item.suite for item in state.last_results], *state.bindings]))
    if not known:
        message = "I don't have a map card stored yet. Name a job title first."
        _record(state, "assistant", message)
        return _reply(state, message)
    resolved = resolve_show_token(token, known)
    if resolved is None:
        attached = ", ".join(suite_heading(name) for name in known)
        message = f"I don't have a source called {token!r}. Attached: {attached}."
        _record(state, "assistant", message)
        return _reply(state, message)
    if resolved == "all":
        message = _stacked_cards(tuple(state.last_results), question=token, llm_client=None)
        _record(state, "assistant", message)
        return _reply(state, message, source_note=_source_note_for(tuple(state.last_results)))
    match = next((item for item in state.last_results if item.suite == resolved), None)
    if match is None:
        message = f"No stored card for {suite_heading(resolved)}."
        _record(state, "assistant", message)
        return _reply(state, message)
    heading = suite_heading(resolved)
    message = _render_unique_block(match, question=token, llm_client=None, heading=heading)
    _record(state, "assistant", message)
    return _reply(state, message, source_note=heading)


def _profile_reply() -> str:
    entries = profile_entries()
    if not entries:
        return t("profile_empty")
    keys = {"goal": "profile_goal", "current": "profile_current", "rejected": "profile_rejected"}
    lines = "\n".join(
        f"- {t(keys[kind], suite=suite, title=titles)}" for kind, suite, titles in entries
    )
    return f"{t('profile_head')}\n\n{lines}\n\n{t('profile_foot')}"


def _handle_chat(
    state: SessionState,
    text: str,
    *,
    llm_client: LLMClient | None,  # noqa: ARG001 — signature matches other handlers
) -> ChatReply:
    """Questions about the user answer from the profile, written in code.

    A model asked to summarise the profile mixed it with the conversation and
    invented roles the user never claimed; the profile is data, so it is shown.
    """
    return _finish(state, text, _profile_reply())


def _from_outcome(
    state: SessionState,
    outcome: TurnOutcome,
    *,
    question: str,
    llm_client: LLMClient | None,
) -> ChatReply:
    results = _turn_results(outcome)
    state.last_results = list(results)
    state.areas = []
    if len(results) <= 1:
        return _from_single_outcome(
            state,
            results[0] if results else outcome.result,
            outcome,
            question=question,
            llm_client=llm_client,
        )

    preferred = next(
        (item for item in results if item.nodes and "ambiguous" not in item.warnings),
        results[0],
    )
    state.last_result = preferred

    blocks: list[str] = []
    #: Per-suite "no match" / "not available" blocks. Kept separately so they
    #: are shown whatever the other suites returned — they used to be dropped
    #: whenever another suite hit, while the footer still named both suites.
    miss_blocks: list[str] = []
    unique_cards: list[str] = []
    #: The pick-list blocks themselves, kept by reference (never found by text,
    #: which would break in any other language).
    picker_blocks: list[str] = []
    pending_all: list[PendingChoice] = []
    unique_bind: NodeRef | None = None
    any_hit = False
    all_miss = True
    _draft = getattr(outcome, "plan_draft", None)
    searched = _searched_for(question, _draft)

    cards_shown = any(
        (r.capability in ("connect", CAPABILITY_COMPARE) and r.nodes)
        or ("ambiguous" in r.warnings and r.nodes)
        for r in results
    )
    pending_renders: list[tuple[int, AgentResult, str]] = []
    for result in results:
        heading = suite_heading(result.suite) if result.suite else "Map"
        if "ambiguous" in result.warnings and result.nodes:
            all_miss = False
            any_hit = True
            choices = _renumber_pending(choices_from_result(result), start=len(pending_all) + 1)
            omitted = max(0, len(result.nodes) - len(choices))
            # A compare or pathfind can be ambiguous on either side per suite
            # — never the loop's shared "searched" value, or one suite's list
            # can be headed with the other side's subject (#91).
            picker_searched = (
                compare_side_subject(result, _draft)
                or pathfind_side_subject(result, _draft)
                or searched
            )
            # Written in code: a model call per suite for one fixed sentence
            # cost 4-9 seconds each and said nothing the list does not.
            intro = (
                t("intro_guided", suite=heading)
                if "guided" in result.warnings
                else t("intro_several", suite=heading, searched=picker_searched)
            )
            picker = render_picker(
                picker_searched,
                choices,
                omitted=omitted,
                intro=intro,
                include_source=False,
            )
            blocks.append(f"## {heading}\n\n{picker}")
            picker_blocks.append(blocks[-1])
            pending_all.extend(choices)
            continue
        if not result.nodes or "not_found" in result.warnings:
            # A follow-up ("its skills") with nothing chosen in this suite is
            # not a search miss: the user still has to pick from its list.
            message = _pathfind_unknown_profile_message(result.warnings) or (
                f"No {heading} occupation is chosen yet. Pick one from its list or name one, "
                "then ask again."
                if {"bind_required", "no_subject"} & set(result.warnings)
                else t("miss")
            )
            blocks.append(f"## {heading}\n\n{message}")
            miss_blocks.append(f"## {heading}\n\n{message}")
            continue
        all_miss = False
        any_hit = True
        if result.capability == CAPABILITY_COMPARE:
            # Two titles, neither is "it": the compare binds nothing.
            unique_cards.append(f"## {heading}\n\n{render_compare(result)}")
            continue
        if result.capability == CAPABILITY_PATHFIND and len(result.nodes) >= 2:
            # Two titles, neither is "it": a pathfind binds nothing either.
            unique_cards.append(f"## {heading}\n\n{render_pathfind(result)}")
            continue
        _set_bind(state, result.nodes[0])
        if unique_bind is None:
            unique_bind = result.nodes[0]
        pending_renders.append((len(unique_cards), result, heading))
        unique_cards.append("")

    # Cards are only phrased beside a connect, compare or pick list; otherwise
    # synthesize() writes the answer and a phrased card would be wasted.
    card_client = llm_client if cards_shown else None
    if card_client is not None and uses_chat_phrasing(card_client) and len(pending_renders) >= 2:
        with ThreadPoolExecutor(max_workers=min(5, len(pending_renders))) as executor:
            futures = {
                idx: executor.submit(
                    contextvars.copy_context().run,
                    _render_unique_block,
                    res,
                    question=question,
                    llm_client=card_client,
                    heading=hdr,
                )
                for idx, res, hdr in pending_renders
            }
            for idx, fut in futures.items():
                unique_cards[idx] = fut.result()
    else:
        for idx, res, hdr in pending_renders:
            unique_cards[idx] = _render_unique_block(
                res,
                question=question,
                llm_client=card_client,
                heading=hdr,
            )

    # A title the user named and the map resolved carries what they said about
    # it; a pick from suggestions only carries what pick_intent allows.
    said = _draft.profile_intent if _draft is not None else None
    intent = pick_intent(_draft)
    if said == "standing":
        # One current occupation per suite: every suite that resolved records it.
        for item in results:
            if item.nodes and "ambiguous" not in item.warnings and "not_found" not in item.warnings:
                _apply_profile_intent(said, item.nodes[0])
    elif unique_bind is not None:
        _apply_profile_intent(said, unique_bind)
        intent = None  # goal/reject are written once, not again on a later pick
    state.pending_profile_intent = intent if pending_all else None
    if unique_bind is not None:
        _remember_topic(state, _draft, unique_bind)
    compared = next((r for r in results if r.capability == CAPABILITY_COMPARE), None)
    if compared is not None:
        _remember_compared(state, _draft, compared)

    _remember_pending_compare(state, _draft, results if pending_all else ())
    _remember_pending_pathfind(state, _draft, results if pending_all else ())
    if pending_all:
        state.pending = pending_all
        state.list_topic = searched
        if not state.bindings:
            state.binding = None
    else:
        # No new list this turn (a compare, a miss, a unique hit): close the old
        # one, so a later hint cannot narrow a list from several turns back.
        state.pending = []
        state.list_topic = ""

    unknown_profile = next(
        (m for r in results if (m := _pathfind_unknown_profile_message(r.warnings)) is not None),
        None,
    )
    if all_miss and not any_hit and unknown_profile is not None:
        # "my job"/"my goal" with nothing saved: say so, not "search missed" (#94).
        text = unknown_profile
    elif all_miss and not any_hit:
        text = phrase_chat(
            llm_client,
            user_text=question,
            fallback=t("miss"),
            hint=(
                "Search missed. One or two sentences. It is a miss, not a maybe. "
                "Do not name occupations or skills as facts. Do not list related jobs."
                + _bound_title_hint(state)
            ),
            mode="miss",
        )
    elif pending_all:
        # Deterministic, never the free-form synthesize() LLM narrative: an
        # ambiguous locate result's fact card has only candidate occupation
        # titles, no skill data (Connect never ran — there was no unique node
        # to hop from). Live testing against a real model found it invent a
        # specific skill list for one candidate it picked unprompted anyway,
        # in 1 of 5 identical runs, presented as graph fact, then still asked
        # the user to choose among all candidates in the very next paragraph.
        # synthesize_structured() produces the same safe framing
        # (`_hit_phrase` already says "<suite> has several matches" for an
        # ambiguous hit) with no model call, so there is nothing left to
        # hallucinate.
        # The short answer first: what was understood, what each map has, what
        # next. Code-written, like the rest of a pick list (lead.py).
        text = lead(question, _draft, results)
        extras = [*unique_cards]
        if len({choice.node.suite for choice in pending_all}) > 1:
            picker_blocks.append(t("pick_per_suite", example=_pick_example(pending_all)))
        extras.extend(picker_blocks)
        extras.extend(miss_blocks)
        if extras:
            text = text + "\n\n---\n\n" + "\n\n---\n\n".join(extras)
        text = _with_areas(state, text, outcome, searched=searched, draft=_draft)
    else:
        has_connect = any(
            r.capability in ("connect", CAPABILITY_COMPARE, CAPABILITY_PATHFIND) and r.nodes
            for r in results
        )
        if has_connect and unique_cards:
            text = "\n\n---\n\n".join(unique_cards)
            intro = _connect_bridge_intro(results)
            if intro:
                text = f"{intro}\n\n{text}"
        else:
            text = synthesize(results, question=question, llm_client=llm_client)
        if has_connect and unique_cards and miss_blocks:
            text = text + "\n\n---\n\n" + "\n\n---\n\n".join(miss_blocks)
        if unique_bind is not None and t("map_next") not in text:
            text = f"{text}\n\n{t('map_next')}"

    return _reply(state, text, source_note=_source_note_for(results))


def _handle_expand(state: SessionState, text: str, *, runner: TurnRunner) -> ChatReply:
    """Replay the last Connect list, or widen the last occupation picker."""
    _record(state, "user", text)
    result = state.last_result
    pickers = [r for r in state.last_results if can_expand_locate(r)]
    if not pickers and can_expand_locate(result):
        assert result is not None
        pickers = [result]
    if pickers:
        # Every suite's picker, numbered continuously: widening only one suite
        # (and renumbering it from 1) broke the other suite's numbers.
        query = _last_map_query(state) or text
        pending: list[PendingChoice] = []
        picker_blocks: list[str] = []
        for item in pickers:
            choices = _renumber_pending(
                choices_from_result(item, limit=len(item.nodes)), start=len(pending) + 1
            )
            pending.extend(choices)
            picker = render_picker(query, choices, omitted=0, include_source=False)
            heading = suite_heading(item.suite) if item.suite else "Map"
            picker_blocks.append(f"## {heading}\n\n{picker}" if len(pickers) > 1 else picker)
        state.pending = pending
        message = "\n\n---\n\n".join(picker_blocks)
        _record(state, "assistant", message)
        return _reply(state, message, source_note=_source_note_for(tuple(pickers)))
    if not can_expand_connect(result) and state.binding is not None:
        bn = dict(state.bindings) if len(state.bindings) > 1 else None
        outcome = runner(
            "list the skills",
            bound_nodes=bn,
            bound_node=state.binding.node if not bn else None,
            force_capability=CAPABILITY_CONNECT,
        )
        result = outcome.result
        state.last_result = result
        if outcome.results:
            state.last_results = list(outcome.results)
        if result.nodes and (result.nodes[0].pref_label or "").strip():
            state.binding = LastBinding(node=result.nodes[0])
    if not can_expand_connect(result):
        message = (
            "I don't have a skill list stored for this session yet. "
            "Name a job title, then ask for its skills."
        )
        _record(state, "assistant", message)
        return _reply(state, message)
    assert result is not None
    # The bound suite's list first ("skill N" follow-ups index into it), then
    # every other suite's list — "show more" used to list only one suite.
    lists = [
        result,
        *(r for r in state.last_results if r.suite != result.suite and can_expand_connect(r)),
    ]
    if len(lists) == 1:
        message = render_connect_list(result)
    else:
        message = "\n\n---\n\n".join(
            f"## {suite_heading(r.suite) if r.suite else 'Map'}\n\n{render_connect_list(r)}"
            for r in lists
        )
    _record(state, "assistant", message)
    return _reply(state, message, source_note=_source_note_for(tuple(lists)))


def _facts_bound(state: SessionState) -> ChatReply:
    """Pay, outlook and education of the bound occupations, from the graph only.

    Written in code, no model: these are figures, and a taxonomy that publishes
    none (ESCO, O*NET here) says so instead of guessing.
    """
    blocks: list[str] = []
    for suite, node in state.bindings.items():
        heading = suite_heading(suite)
        lines = published_facts(node)
        body = (
            "\n".join(f"- {line}" for line in lines)
            if lines
            else t("no_published_facts", suite=heading)
        )
        blocks.append(f"## {heading}\n\n**{node.pref_label}**\n\n{body}")
    message = "\n\n---\n\n".join(blocks)
    _record(state, "assistant", message)
    names = [suite_heading(s) for s in state.bindings]
    return _reply(state, message, source_note=" · ".join(names) if names else None)


_SWITCH_RE = re.compile(
    r"^\s*(?:and\s+|och\s+)?(?:(?:can\s+you\s+)?(?:show|see|give|find)(?:\s+me)?\s+)?"
    r"(?:that|this|it|the\s+same|same)?\s*(?:in|on|for|from|i|enligt)\s+(.+?)\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def _switch_suite(text: str) -> str | None:
    """The one suite a bare "show me that in <suite>" names, else None."""
    match = _SWITCH_RE.match(text)
    if match is None:
        return None
    named = named_suites(match.group(1), tuple(SUITE_ALIASES))
    if len(named) != 1 or len(match.group(1).split()) > 3:
        return None
    return named[0]


def _describe_bound(
    state: SessionState,
    text: str,
    *,
    llm_client: LLMClient | None,  # noqa: ARG001 — signature matches other handlers
) -> ChatReply:
    """Explain already-bound occupations. No new Locate."""
    blocks: list[str] = []
    for suite, node in state.bindings.items():
        heading = suite_heading(suite)
        desc = (node.description or "").strip()
        if desc:
            body = desc
        else:
            body = f"{node.pref_label} is on the {heading} map. I don't have a definition stored."
        blocks.append(f"## {heading}\n\n**{node.pref_label}**\n\n{body}")
    message = "\n\n---\n\n".join(blocks)
    _record(state, "assistant", message)
    names = [suite_heading(s) for s in state.bindings]
    source_note = " · ".join(names) if names else None
    return _reply(state, message, source_note=source_note)


def _runner_accepts(runner: TurnRunner, name: str) -> bool:
    try:
        params = inspect.signature(runner).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _handle_map(
    state: SessionState,
    text: str,
    *,
    runner: TurnRunner,
    llm_client: LLMClient | None,
    question: str | None = None,
    preface: str = "",
    suite: str | None = None,
    preset_draft: PlanDraft | None = None,
    plan_effort: str = "none",
) -> ChatReply:
    """``question`` replaces ``text`` for the search when code already rewrote it.

    ``suite`` limits the turn to one suite (a compare resumed after a pick there).
    """
    _record(state, "user", text)
    switch = _switch_suite(text)
    if switch is not None and state.recent and switch not in {r.suite for r in state.last_results}:
        # "show me that in jobtech" after a BLS answer: the last title, looked
        # up in that suite now (it was not searched there).
        topic = state.recent[-1]
        outcome = runner(topic, suite=switch)
        reply = _from_outcome(state, outcome, question=topic, llm_client=llm_client)
        _record(state, "assistant", reply.text)
        return reply
    if len(" ".join(text.split())) > MAX_QUESTION_CHARS and not preface:
        preface = t("long_input", limit=MAX_QUESTION_CHARS)
    bound = state.binding.node if state.binding is not None else None
    bound_nodes = dict(state.bindings) if state.bindings else None
    # "compare the two" names its titles in code, from the working set.
    denied = denied_subject(text)
    dropped = drop_standing_matching(denied) if denied else []
    if dropped:
        # The denial names a saved current job: correct the profile, no search.
        titles = ", ".join(f"**{title}**" for title in dropped)
        gone = {title.casefold() for title in dropped}
        for suite, node in list(state.bindings.items()):
            if node.pref_label.casefold() in gone:
                del state.bindings[suite]
        if state.binding is not None and state.binding.node.pref_label.casefold() in gone:
            state.binding = None
        message = t("noted_not_job", titles=titles)
        _record(state, "assistant", message)
        return _reply(state, message)
    pair = question or pair_followup(text, state.recent)
    if pair is None and _compared_last(state) and refers_to_one(text):
        first, second = state.recent[-2:]
        message = (
            f"Which one do you mean: **{first}** or **{second}**? Name it and I'll look it up."
        )
        _record(state, "assistant", message)
        return _reply(state, message)
    if pair is None and bound_nodes and is_facts_followup(text, bound_nodes):
        # Answered from the graph whatever it holds: a job with no BLS figures
        # (Legislators) or a taxonomy with none (JobTech) says so, rather than
        # falling to generic advice.
        return _facts_bound(state)
    if pair is None and bound_nodes and is_describe_followup(text, bound_nodes):
        return _describe_bound(state, text, llm_client=llm_client)
    question = pair or text
    extra_kw: dict[str, Any] = {}
    if suite:
        extra_kw["suite"] = suite
    if preset_draft is not None and _runner_accepts(runner, "preset_draft"):
        extra_kw["preset_draft"] = preset_draft
    if plan_effort != "none" and _runner_accepts(runner, "plan_effort"):
        extra_kw["plan_effort"] = plan_effort
    outcome = runner(question, bound_node=bound, bound_nodes=bound_nodes, **extra_kw)
    # The sentence around the titles decides; the planner can mistake a quoted
    # Swedish or Spanish title for the user's language.
    spoken = frame_language(text) or normalize_language(
        getattr(getattr(outcome, "plan_draft", None), "language", None)
    )
    if spoken:
        # The planner read this message's language: every code-written
        # sentence of this reply, and the next lines, follow it.
        state.language = spoken
        set_language(spoken)
    # Semantic suite switch: LLM detected user wants to see cached results on a specific suite.
    # Re-render from state.last_results (previous turn) without running a new query.
    _draft = getattr(outcome, "plan_draft", None)
    # Only a bare "show me that on ESCO" re-renders the last answer. A message
    # that names its own subject ("bagare i jobtech") was just searched: show
    # that, not the previous turn's result for the same suite.
    if _draft and _draft.suite_override and not _draft.subject and state.last_results:
        token = _draft.suite_override
        known = tuple(
            dict.fromkeys([item.suite for item in state.last_results] + list(state.bindings))
        )
        resolved = resolve_show_token(token, known)
        if resolved and resolved != "all":
            cached = next((r for r in state.last_results if r.suite == resolved), None)
            if cached is None and state.recent:
                # That suite was not searched for the last title: search it
                # there now ("what does a baker do in bls?" -> "show me that
                # in jobtech" looks "baker" up in JobTech).
                topic = state.recent[-1]
                rerun = runner(topic, suite=resolved)
                reply = _from_outcome(state, rerun, question=topic, llm_client=llm_client)
                _record(state, "assistant", reply.text)
                return reply
            if cached is not None:
                heading = suite_heading(resolved)
                # Use structured output (no LLM) to match _handle_show — avoids the
                # LLM reading the profile prefix instead of the skill card.
                message = _render_unique_block(
                    cached, question=text, llm_client=None, heading=heading
                )
                _record(state, "assistant", message)
                return _reply(state, message, source_note=heading)
    reply = _from_outcome(state, outcome, question=text, llm_client=llm_client)
    if preface:
        reply = replace(reply, text=f"{preface}\n\n{reply.text}")
    _record(state, "assistant", reply.text)
    return reply
