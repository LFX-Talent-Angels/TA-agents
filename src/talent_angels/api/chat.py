"""`POST /v1/chat`: the terminal chat (`ta-agent`) as an HTTP conversation.

The same `session.kernel.handle_line` the TUI calls, with the same wiring (a turn runner,
the live LLM client, the suite registry), so compare, successors,
predecessors, map, discover, roadmap, tag
routing, pending yes/no, numbered picks and the slash commands all behave as in the terminal.
Terminal-only replies get web equivalents: a key prompt or a model picker becomes ``request``.
Global changes (a model switch, `/connect`, `/reset-all`, reading a server file) need the
operator's opt-in and a loopback caller, see `admin_allowed`.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Path, Request
from pydantic import BaseModel, Field

from talent_angels.api import chat_log
from talent_angels.api.llm_state import llm_client
from talent_angels.api.schemas import MAX_QUESTION_CHARS, SESSION_ID_PATTERN, UsageInfo
from talent_angels.assistant import TurnOutcome, run_turn
from talent_angels.assistant.llm_call import PHRASING_STAGES, collect_stages
from talent_angels.assistant.turn import persist_turn_record, with_extra_stages
from talent_angels.contracts import AgentResult
from talent_angels.identity import auth_mode
from talent_angels.llm.protocol import TurnCancelled, bind_cancel
from talent_angels.memory.paths import current_user
from talent_angels.query_details import write_query_details
from talent_angels.session.commands import UnknownCommand, parse_command
from talent_angels.session.copy import COMMANDS_BLOCK, HELP_TEXT, STOPPED, WEB_HELP_TEXT
from talent_angels.session.i18n import _EN, _ES, _SV
from talent_angels.session.kernel import handle_line
from talent_angels.session.pathfind_view import pathfind_data
from talent_angels.session.route import Routed
from talent_angels.session.route import route as route_plain
from talent_angels.session.router import route_line
from talent_angels.session.slash import capture_outputs
from talent_angels.session.store import load_session, new_session, save_session, session_exists
from talent_angels.session.understand import understand_enabled

LOOPBACK = {"127.0.0.1", "::1"}

#: Slash commands whose effect is global to the server (the model, the key, every profile).
_ADMIN_COMMANDS = {"model", "connect", "reset-all"}
#: Commands that read a path on the server's disk.
_FILE_COMMANDS = {"discover", "tag"}


def admin_allowed(request: Request) -> bool:
    """Operator opt-in (`TA_SETTINGS_ENABLED=1`) and a direct loopback caller.

    A forwarded request (a proxy on this machine) is not loopback for this purpose.
    """
    if os.environ.get("TA_SETTINGS_ENABLED") != "1":
        return False
    if "x-forwarded-for" in request.headers or "forwarded" in request.headers:
        return False
    return request.client is not None and request.client.host in LOOPBACK


REFUSED_ADMIN = (
    "That changes this server's configuration, so it is off here. The operator can allow it "
    "with TA_SETTINGS_ENABLED=1, and only from the same machine."
)
REFUSED_FILES = (
    "Reading a file or folder on the server is off here. In the web app, attach the file with "
    "the paperclip in the composer, or paste the list into the chat (for example “connect "
    "these: A, B, C”). The operator can allow server paths with TA_SETTINGS_ENABLED=1 (same "
    "machine only)."
)


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    text: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class ChatResponse(BaseModel):
    session_id: str
    #: Markdown, as the terminal prints it.
    text: str
    kind: Literal["chat", "command", "capability"]
    capability: str | None = None
    #: The engine's own dict when a capability or slash command ran (map, discover, ...).
    output: dict[str, Any] | None = None
    results: list[AgentResult] = []
    pending_count: int = 0
    #: What this reply asks for: "choice" (a numbered list to pick from) or "confirm" (yes/no).
    pending: Literal["choice", "confirm"] | None = None
    bound_label: str | None = None
    source_note: str | None = None
    #: Names (not paths) of the files a capability wrote under the server's TA home.
    files: list[str] = []
    usage: UsageInfo | None = None
    #: "login": ask for the key in the settings dialog. "model_pick": open the model picker.
    request: Literal["login", "model_pick"] | None = None
    level: Literal[0, 1, 2, 3] | None = None
    understand_by: Literal["rule", "model"] | None = None
    clarify_options: list[str] = []
    #: True only when a model wrote this reply's wording: it ran, and its text was kept.
    model_written: bool = False


class CommandInfo(BaseModel):
    name: str
    args: str
    description: str


_COMMAND_LINE = re.compile(
    r"^- `/(?P<name>[\w-]+)(?: (?P<args>[^`]*))?`(?: or `/\w+`)? — (?P<desc>.*)$"
)


#: A line naming a file the server wrote (`json: /path`): the web gets names in `files` instead.
_SERVER_FILE_LINE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:json|html|xlsx|csv|md): /.*\.(?:json|html|xlsx|csv|md)\s*$\n?", re.M
)


def _hint_line(key: str) -> re.Pattern[str]:
    """A whole line made of one of the picker hints, in every language it is written in."""
    forms = "|".join(
        re.sub(r"\\\{\w+\\\}", ".+?", re.escape(d[key])) for d in (_EN, _ES, _SV) if key in d
    )
    return re.compile(rf"^\s*(?:{forms})\s*$\n?", re.M)


#: The app shows buttons for a picker, so "reply with 4-13" would only confuse.
_PICKER_HINTS = tuple(_hint_line(k) for k in ("picker_one", "picker_range", "pick_per_suite"))

_SUITE_NAMES = {"esco": "ESCO", "onet": "O*NET", "sfia": "SFIA", "bls": "BLS", "jobtech": "JobTech"}

#: Terminal wording that makes no sense in a browser, where the app draws a picker instead of
#: asking for an id, and files are attached rather than named by path.
_WEB_WORDING = (
    # A taxonomy named on its own ("esco ok", "- onet: several matches"), never an id or a URL.
    (
        re.compile(r"(?<![\w:/.-])(esco|onet|sfia|bls|jobtech)(?!\w|:\w|[/.-]\w)"),
        lambda m: _SUITE_NAMES[m[1]],
    ),
    (re.compile(r" = (?:esco|onet|sfia|bls|jobtech):[\w-]+:[^\s;,]*[\w-]"), ""),
    (re.compile(r"ambiguous, rerun with an id:"), "several matches:"),
    (re.compile(r", pick an id\b"), ""),
    (re.compile(r"“tag \./my-folder”"), "attach a file with the paperclip"),
    (re.compile(r"\bin 1 taxonomies\b"), "in 1 taxonomy"),
    # The order's two sources, in the app's words.
    (
        re.compile(r" \(learn-order-v1\):"),
        ", stated links plus the Talent Angels rule (learn-order-v1):",
    ),
)


def web_text(text: str) -> str:
    """The terminal reply as the browser should read it: no server paths, node ids or folders."""
    if text == HELP_TEXT:
        return WEB_HELP_TEXT
    text = _SERVER_FILE_LINE.sub("", text)
    for hint in _PICKER_HINTS:
        text = hint.sub("", text)
    for pattern, replacement in _WEB_WORDING:
        text = pattern.sub(replacement, text)
    return text.rstrip()


def path_output(results: list[AgentResult]) -> dict[str, Any] | None:
    """A plain path question answered by the assistant, in `POST /v1/capabilities/pathfind`'s
    shape, so the app can draw it like `/roadmap`. None when no pathfind ran."""
    cards = {r.suite: pathfind_data(r) for r in results if r.capability == "pathfind"}
    ok: Any = next((c for c in cards.values() if c["status"] == "ok"), None)
    if ok is None:
        return None
    return {
        "start": ok["start"]["label"],
        "target": ok["target"]["label"],
        "suites": cards,
        "meaning": "skill gap and routes from the taxonomy graph; not advice",
    }


def command_list() -> list[CommandInfo]:
    """The slash commands, read from the same text as `/help` so the two cannot drift."""
    out: list[CommandInfo] = []
    for line in COMMANDS_BLOCK.splitlines():
        m = _COMMAND_LINE.match(line)
        if m and m["name"] != "quit":
            out.append(CommandInfo(name=m["name"], args=m["args"] or "", description=m["desc"]))
    return out


def _make_runner(app: FastAPI, outcomes: list[tuple[TurnOutcome, str]], thread_id: str) -> Any:
    def runner(
        question: str,
        *,
        bound_node: Any = None,
        bound_nodes: Any = None,
        force_capability: Any = None,
        area: Any = None,
        suite: Any = None,
        preset_draft: Any = None,
        plan_effort: str = "none",
    ) -> TurnOutcome:
        outcome = run_turn(
            registry=app.state.registry,
            llm_client=llm_client(app),
            intent_llm_client=llm_client(app, role="intent"),
            answer_llm_client=llm_client(app, role="answer"),
            question=question,
            answer_mode="structured",  # the kernel phrases the facts, as in the terminal
            bound_node=bound_node,
            bound_nodes=bound_nodes,
            force_capability=force_capability,
            persist=False,
            area=area,
            suite_override=suite,
            thread_id=thread_id,
            preset_draft=preset_draft,
            plan_effort=plan_effort,
        )
        outcomes.append((outcome, question))
        return outcome

    return runner


def _command_name(text: str) -> str | None:
    try:
        parsed = parse_command(text)
    except UnknownCommand:
        return None
    return parsed.name if parsed else None


def _refusal(app: FastAPI, request: Request, text: str) -> str | None:
    """Why this line may not run here, or None."""
    try:
        parsed = parse_command(text)
    except UnknownCommand:
        parsed = None
    if parsed and parsed.name == "model" and parsed.argument and auth_mode() == "local":
        return (
            "Switching the model by number changes the whole server. "
            "Use Settings, Model: it is yours alone."
        )
    if admin_allowed(request):
        return None
    try:
        parsed = parse_command(text)
    except UnknownCommand:
        return None
    if parsed is not None:
        if parsed.name in _ADMIN_COMMANDS:
            return REFUSED_ADMIN
        if parsed.name in _FILE_COMMANDS:
            return REFUSED_FILES
        return None
    if route_line(text).kind == "map":
        peek = route_plain(text, available=app.state.registry.available)
        if isinstance(peek, Routed) and (peek.call.capability == "tag" or peek.file):
            return REFUSED_FILES
    return None


def add_chat_routes(app: FastAPI) -> None:
    # session id -> the Event that stops its running turn (HTTP's Esc)
    app.state.chat_cancels = {}

    @app.get("/v1/chat/commands", response_model=list[CommandInfo])
    def chat_commands() -> list[CommandInfo]:
        return command_list()

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        if payload.session_id:
            if not session_exists(payload.session_id):
                raise HTTPException(
                    status_code=404, detail=f"unknown session {payload.session_id!r}"
                )
            try:
                state = load_session(payload.session_id)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail="the session is unreadable") from exc
        else:
            state = new_session()

        def done(response: ChatResponse) -> ChatResponse:
            chat_log.append(response.session_id, payload.text, response.model_dump(mode="json"))
            return response

        refused = _refusal(app, request, payload.text)
        if refused is not None:
            return done(ChatResponse(session_id=state.session_id, text=refused, kind="command"))
        if _command_name(payload.text) == "help":
            return done(
                ChatResponse(
                    session_id=state.session_id,
                    text=WEB_HELP_TEXT,
                    kind="command",
                    source_note="From Talent Angels" if understand_enabled() else None,
                    level=0 if understand_enabled() else None,
                    understand_by="rule" if understand_enabled() else None,
                )
            )

        turn_state = state.model_copy(deep=True)
        outcomes: list[tuple[TurnOutcome, str]] = []
        cancel = threading.Event()
        cancels = app.state.chat_cancels
        cancels[(current_user(), turn_state.session_id)] = cancel
        try:
            with collect_stages() as stages, capture_outputs() as captured:
                bind_cancel(cancel)  # this request's thread has its own context copy
                reply = handle_line(
                    turn_state,
                    payload.text,
                    runner=_make_runner(app, outcomes, turn_state.session_id),
                    llm_client=llm_client(app),
                    intent_llm_client=llm_client(app, role="intent"),
                    answer_llm_client=llm_client(app, role="answer"),
                    registry=app.state.registry,
                    web=True,
                )
        except TurnCancelled:
            # Nothing is saved: the session stays as it was before this line.
            return done(ChatResponse(session_id=state.session_id, text=STOPPED, kind="command"))
        finally:
            cancels.pop((current_user(), turn_state.session_id), None)
        if cancel.is_set():
            # Stop arrived while the last call was already in flight: drop what it produced,
            # as the terminal does (the call may still count toward usage).
            return done(ChatResponse(session_id=state.session_id, text=STOPPED, kind="command"))
        save_session(turn_state, update_last=False)

        phrasing = [s for s in stages if s.stage in PHRASING_STAGES]
        for index, (outcome, question) in enumerate(outcomes):
            if index == len(outcomes) - 1:
                outcome.record = with_extra_stages(outcome.record, phrasing)
            persist_turn_record(outcome.record)
            write_query_details(outcome, question=question)

        if reply.new_llm_client is not None and current_user() is None:
            app.state.llm_client = reply.new_llm_client
            app.state.llm_error = None
        last = outcomes[-1][0] if outcomes else None
        shown = captured[-1] if captured else None
        results = [r for o, _ in outcomes for r in o.results]
        kind: Literal["chat", "command", "capability"] = (
            "capability"
            if shown
            else "command"
            if payload.text.lstrip().startswith("/")
            else "chat"
        )
        return done(
            ChatResponse(
                session_id=turn_state.session_id,
                text=web_text(reply.text),
                model_written=bool(phrasing) and not stages.phrasing_rejected,
                kind=kind,
                capability=shown.name if shown else (last.capability if last else None),
                output=shown.data if shown else path_output(results),
                results=results,
                pending_count=reply.pending_count,
                pending=reply.pending,
                bound_label=reply.bound_label,
                source_note=reply.source_note
                or ("From Talent Angels" if reply.level == 0 else None),
                files=[name for c in captured for name in c.files],
                usage=(
                    UsageInfo(
                        gen_ai=last.record.gen_ai,
                        cost_usd=last.record.cost_usd,
                        graph=last.record.graph,
                        tools=last.record.tools,
                    )
                    if last
                    else None
                ),
                request="login"
                if reply.request_key
                else "model_pick"
                if reply.request_model_pick
                else None,
                level=reply.level,
                understand_by=reply.understand_by,
                clarify_options=list(reply.clarify_options),
            )
        )

    @app.post("/v1/chat/{session_id}/cancel")
    def chat_cancel(session_id: str = Path(pattern=SESSION_ID_PATTERN)) -> dict[str, bool]:
        """Stop the turn running in this session; that turn replies with STOPPED."""
        event = app.state.chat_cancels.get((current_user(), session_id))
        if event is None:
            return {"cancelled": False}
        event.set()
        return {"cancelled": True}

    @app.get("/v1/chat/{session_id}/turns")
    def chat_turns(session_id: str = Path(pattern=SESSION_ID_PATTERN)) -> list[dict[str, Any]]:
        """Every turn of a conversation with its full reply, so a reload can draw it again."""
        if not session_exists(session_id):
            raise HTTPException(status_code=404, detail=f"unknown session {session_id!r}")
        return chat_log.read(session_id)
