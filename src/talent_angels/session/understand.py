"""Unified understanding front door with effort levels 0-3 (Task W2.1)."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from talent_angels.assistant.connect_request import (
    is_describe_followup,
    is_facts_followup,
)
from talent_angels.assistant.llm_call import measure_complete
from talent_angels.assistant.llm_plan import (
    denied_subject,
    is_statement,
    json_object,
    strip_suite_suffix,
)
from talent_angels.assistant.suite_select import named_suites, named_unattached
from talent_angels.engine.registry import Result, prepare
from talent_angels.llm import LLMClient, LLMError, Message
from talent_angels.llm.protocol import uses_chat_phrasing
from talent_angels.memory.plan_cache import get_plan, plan_key, set_plan
from talent_angels.memory.profile import profile_titles
from talent_angels.runlog import StageUsage
from talent_angels.session.advice import advice_plan
from talent_angels.session.commands import UnknownCommand, parse_command, sanitize_slash_commands
from talent_angels.session.copy import (
    ROUTE_CLARIFY,
    SALARY_REFUSE,
    UNATTACHED,
)
from talent_angels.session.followup import (
    can_expand_connect,
    is_bare_yes,
    is_expand_list,
    parse_skill_mention,
)
from talent_angels.session.models import SessionState
from talent_angels.session.route import (
    _ANY_CUE,
    _LIST_CUE,
    ROUTABLE,
    Clarify,
    Routed,
    _check_name,
    _clean,
    _keyword,
    _named,
    _norm_copy,
    _paths,
)
from talent_angels.session.router import route_line
from talent_angels.session.scope import out_of_scope, salary_subject
from talent_angels.session.working_set import pair_followup, refers_to_one

Level = Literal[0, 1, 2, 3]
UnderstandBy = Literal["rule", "model"]

_ENGINE_CAPS = frozenset(ROUTABLE)
_ASSISTANT_CAPS = frozenset({"locate", "connect", "compare", "pathfind"})
_ALL_CAPS = _ENGINE_CAPS | _ASSISTANT_CAPS
_NODE_ID_RE = re.compile(r"^(?:esco|onet|sfia|bls|jobtech):[a-z0-9_-]+:[^\s]+$", re.I)
_BARE_NO_RE = re.compile(r"^\s*(?:no|nope|cancel|stop)\s*[.!]?\s*$", re.I)
_BYE_RE = re.compile(r"^\s*(?:bye|goodbye|see\s+you(?:\s+(?:later|soon))?)\s*[!.?]?\s*$", re.I)
_ABOUT_TA_RE = re.compile(
    r"^\s*(?:"
    r"what(?:'s|\s+is)\s+(?:talent\s+angels|ta)|"
    r"(?:tell\s+me\s+)?about\s+(?:talent\s+angels|ta)|"
    r"who\s+(?:made|built|created|runs)\s+(?:talent\s+angels|ta)|"
    r"how\s+does\s+(?:talent\s+angels|ta)\s+work"
    r")\s*[?.!]*\s*$",
    re.I,
)
_VAGUE_RULES: tuple[tuple[re.Pattern[str], str, list[str]], ...] = (
    (
        re.compile(
            r"^\s*(?:tell\s+me\s+about\s+)?(?:skills?|jobs?|occupations?|careers?|roles?)\s*[?.!]*\s*$",
            re.I,
        ),
        "Which specific job title or skill would you like to look up?",
        [
            "software developer",
            "data analyst",
            "Python",
            "how can you help?",
        ],
    ),
    (
        re.compile(
            r"^\s*(?:i\s+want\s+to\s+learn\s+(?:something\s+new|more)(?:\s+(?:for|in|about)\s+\w+)?|"
            r"help\s+me(?:\s+with\s+(?:my\s+career|tech|jobs|skills))?)\s*[.!?]*\s*$",
            re.I,
        ),
        "Which role or skill are you aiming for, or what do you already know?",
        [
            "I know SQL and want to move into data science",
            "path from data analyst to data scientist",
            "what skills does a data analyst need?",
        ],
    ),
)
_CONNECT_TWO_RE = re.compile(
    r"^\s*(?:"
    r"what\s+(?:skills?\s+)?(?:connects?|links?|relates?)\s+(.+?)\s+(?:and|to|with)\s+(.+?)"
    r"|how\s+(?:do|does|are)\s+(.+?)\s+(?:and|to|with)\s+(.+?)\s+(?:connect|relate|link)(?:ed)?"
    r")\s*[?.!]*\s*$",
    re.I,
)
_CONNECT_MANY_RE = re.compile(
    r"^\s*(?:"
    r"what\s+(?:skills?\s+)?(?:connects?|links?|relates?)\s+(.+?)"
    r"|how\s+(?:do|does|are)\s+(.+?)\s+(?:connect|relate|link)(?:ed)?"
    r")\s*[?.!]*\s*$",
    re.I,
)
_HAVE_WANT_RE = re.compile(
    r"^\s*i\s+(?:already\s+)?(?:know|have)\s+(.+?)\s+and\s+"
    r"(?:i\s+)?(?:want|would\s+like|'d\s+like)(?:\s+to\s+"
    r"(?:move\s+into|transition\s+to|become|be|learn|get\s+into))?\s+"
    r"(.+?)\s*[.!?]*\s*$",
    re.I,
)
_PATH_SIMPLE_RE = re.compile(
    r"^\s*(?:"
    r"how\s+(?:do|can|would|should)\s+i\s+(?:get|move|go|transition)\s+from\s+"
    r"|(?:path|route|skill\s+gap)\s+(?:from|between)\s+"
    r")(.+?)\s+(?:to|and)\s+(.+?)\s*[?.!]*\s*$",
    re.I,
)
_SKILLS_NEED_RE = re.compile(
    r"^\s*what\s+(?:(essential|optional)\s+)?skills?\s+(?:does|do)\s+"
    r"(?:an?\s+|the\s+)?(.+?)\s+need\s*[?.!]*\s*$",
    re.I,
)
_WHAT_DOES_RE = re.compile(
    r"^\s*what\s+(?:does|do)\s+(?:an?\s+|the\s+)?(.+?)\s+do\s*[?.!]*\s*$",
    re.I,
)
_QUESTION_STARTERS = frozenset(
    {
        "who",
        "what",
        "where",
        "when",
        "why",
        "how",
        "which",
        "is",
        "are",
        "can",
        "could",
        "do",
        "does",
        "did",
        "should",
        "would",
        "will",
        "please",
        "tell",
        "show",
        "explain",
        "compare",
        "help",
        "i",
        "we",
        "my",
    }
)

LARGE_DISCOVER_ITEMS = 20

UNDERSTAND_SYSTEM = """You are the understanding step for Talent Angels, an engine over five job
and skill taxonomies (ESCO, O*NET, SFIA, BLS, JobTech).
Classify the user's message and reply with ONLY one strict JSON object:
{
  "level": 0 | 1 | 2 | 3,
  "intent": "<intent>",
  "capability": "<capability>" | null,
  "args": { ... },
  "clarify": "<one short question>" | null,
  "clarify_options": ["<up to 4 short follow-up replies>"],
  "language": "<two-letter code like en, es, sv>",
  "reply": "<the reply to show, only for smalltalk, about_ta, help and refuse; else null>"
}

Allowed intents & capabilities:
- Level 0 (instant, capability=null):
  - "smalltalk": greeting or thanks
  - "about_ta": questions about what Talent Angels is or how it works
  - "help": what Talent Angels can do
  - "refuse": out of scope (design a syllabus/course, invent skills, career advice, list all jobs)
  - "clarify": message is vague, missing a specific job/skill, or ambiguous; ask ONE specific
    question in "clarify" and up to 4 clickable "clarify_options". NEVER guess a job title for
    vague requests like "learn something new for tech" or "tell me about skills".
- Level 1 (single capability lookup):
  - capability="locate": args {"subject": "<title or id>"} (e.g. "chef", pay/outlook questions)
  - capability="connect": args {"subject": "<title>", "relation_filter": "essential"|"optional"}
  - capability="compare": args {"from": "<title 1>", "to": "<title 2>"}
  - capability="pathfind": args {"from": "<title 1>", "to": "<title 2>"}
  - capability="roadmap": args {"from": "<job 1>", "to": "<job 2>"}
  - capability="successors": args {"skill": "<skill>"}
  - capability="predecessors": args {"skill": "<skill>"}
  - capability="map": args {"start": "<name>"} or {"route_from": "<a>", "route_to": "<b>"}
  - capability="discover": args {"items": [{"item": "..."}, ...]}
- Level 2 (multi-step planning):
  - intent="connect_items", capability="discover": 2+ named items ("what connects SQL and Python?")
    -> args {"items": [{"item": "SQL"}, {"item": "Python"}]}
  - intent="have_want", capability="roadmap": "I know/have X and want Y" where X is a SKILL
    -> args {"have": "<X>", "want": "<Y>"}
  - A person who names the job they do now AND the job they want ("I am a nurse and want to
    become a midwife", "I work as X, I want to be Y", "from X to Y", "how do I become Y from X")
    is asking for a path. Answer it with the same level, capability and args as the plain
    "path from <current job> to <wanted job>" question, and no intent. It is not have_want.
    Only a skill they know is have_want.
  - non-English occupation/skill questions -> translate subject to English (unless JobTech is
    named) and set "language".
- Level 3 (big job requiring confirmation):
  - capability="tag": args {"path": "<path>"}

For smalltalk, about_ta, help and refuse you also write "reply": one to three short sentences in
the user's own language. Say only what the FACT SHEET below says about Talent Angels. Never state
a job, skill, wage or link (those come from the graph, not from you). Never name a command that is
not in the fact sheet. No emoji. smalltalk: answer warmly, then invite a job title or skill.
help: say what it can do in a sentence or two and name two or three of the commands.
refuse: say what it does not do and offer one thing it can do instead. If the question is about
anything the fact sheet does not cover (price, data storage or privacy, who built or runs it,
hosting, licences), say plainly that you do not have that information here; never guess and never
make any claim about privacy or data handling.

FACT SHEET
- Talent Angels is one engine over five job and skill taxonomies: ESCO, O*NET, SFIA (skills only),
  BLS and Sweden JobTech. Every occupation, skill, pay figure and route is cited from those graphs,
  never guessed.
- It can: look up a job or skill in every taxonomy; compare two jobs; list the skills of a job;
  show what comes before or after a skill; give the learning order and skill gap between two jobs;
  map what surrounds a skill; check a list of market needs and how they connect; tag a spreadsheet
  of learning outcomes against the taxonomies.
- It does not: write courses, syllabi or learning outcomes; give personal career advice; invent or
  guess skills; list every occupation; set the taxonomy data aside.
- Commands: /map, /roadmap, /successors, /predecessors, /discover, /tag, /help.

Rules:
1. Never invent slash commands (no /search, /skills).
2. Keep job/skill names grounded in the user's words (translate only from non-English).
3. If unsure or vague, return level 0, intent "clarify", capability null."""


class Decision(BaseModel):
    """Structured output of :func:`understand`."""

    level: Level
    intent: str
    capability: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    clarify: str | None = None
    clarify_options: list[str] = Field(default_factory=list)
    by: UnderstandBy = "rule"
    file: str | None = None
    suites: list[str] | None = None
    language: str | None = None
    #: The model's own wording for smalltalk, about_ta, help and refuse.
    reply: str | None = None
    stage: StageUsage | None = None


def understand_enabled() -> bool:
    """Return True when the unified ``understand()`` front door is enabled (default on)."""
    return os.environ.get("TA_UNDERSTAND", "1").strip().lower() not in {"0", "false", "no", "off"}


def _clean_items(raw_items: Any) -> list[dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    out: list[dict[str, str]] = []
    for entry in raw_items:
        if isinstance(entry, str) and entry.strip():
            out.append({"item": entry.strip()})
        elif (
            isinstance(entry, dict) and isinstance(entry.get("item"), str) and entry["item"].strip()
        ):
            out.append({"item": entry["item"].strip()})
    return out


_UNSAFE_REPLY = re.compile(r"\b(?:esco|onet|sfia|bls|jobtech):[\w-]")


def _safe_reply(text: str) -> str | None:
    """The model's wording, or None when it names a node id or a command that does not exist."""
    out = sanitize_slash_commands(text.strip())
    return None if not out or _UNSAFE_REPLY.search(out) else out


def _validate_model_decision(
    raw: dict[str, Any],
    *,
    text: str,
    available: Sequence[str],
    stage: StageUsage | None,
) -> Decision:
    intent = str(raw.get("intent") or "").strip()
    cap = raw.get("capability")
    cap_str = str(cap).strip() if isinstance(cap, str) and cap.strip() else None
    raw_args = raw.get("args") if isinstance(raw.get("args"), dict) else raw.get("input")
    args = dict(raw_args) if isinstance(raw_args, dict) else {}
    lang = raw.get("language")
    lang_str = str(lang).strip().lower() if isinstance(lang, str) and lang.strip() else None
    options = [
        str(o).strip()
        for o in (raw.get("clarify_options") or [])
        if isinstance(o, str) and o.strip()
    ][:4]

    if cap_str == "none" and not intent:
        return Decision(
            level=1, intent="chat_route", capability=None, args={}, by="model", stage=stage
        )
    if cap_str == "none":
        return Decision(
            level=1, intent="chat_route", capability=None, args={}, by="model", stage=stage
        )

    if intent in {"smalltalk", "about_ta", "help", "refuse"}:
        reply = raw.get("reply")
        return Decision(
            level=0,
            intent=intent,
            capability=None,
            args=args,
            by="model",
            language=lang_str,
            reply=_safe_reply(reply) if isinstance(reply, str) else None,
            stage=stage,
        )

    if intent == "clarify" or cap_str is None:
        clarify = raw.get("clarify")
        q = str(clarify).strip() if isinstance(clarify, str) and clarify.strip() else ROUTE_CLARIFY
        return Decision(
            level=0,
            intent="clarify",
            capability=None,
            args={},
            clarify=q,
            clarify_options=options,
            by="model",
            language=lang_str,
            stage=stage,
        )

    if cap_str not in _ALL_CAPS:
        return Decision(
            level=0,
            intent="clarify",
            capability=None,
            clarify=ROUTE_CLARIFY,
            clarify_options=options,
            by="model",
            language=lang_str,
            stage=stage,
        )

    suites = list(named_suites(text, available)) or None
    if cap_str in _ENGINE_CAPS:
        norm_text = _norm_copy(text)
        if lang_str in (None, "en"):
            for name_key in ("start", "route_from", "route_to", "from", "to", "skill"):
                if name_key in args and not _check_name(args[name_key], norm_text):
                    return Decision(
                        level=0,
                        intent="clarify",
                        clarify=ROUTE_CLARIFY,
                        by="model",
                        stage=stage,
                    )
        stated_nums = set(re.findall(r"-?\d+", text))
        for num_key in ("depth", "breadth"):
            if num_key in args:
                val = args[num_key]
                if not isinstance(val, int) or isinstance(val, bool) or str(val) not in stated_nums:
                    return Decision(
                        level=0,
                        intent="clarify",
                        clarify=ROUTE_CLARIFY,
                        by="model",
                        stage=stage,
                    )
        if cap_str == "discover":
            items = _clean_items(args.get("items"))
            if len(items) < 2:
                return Decision(
                    level=0,
                    intent="clarify",
                    clarify="Which 2 or more skills or roles would you like to connect?",
                    by="model",
                    stage=stage,
                )
            if len(items) == 2:
                # 2-item plain connect ("what connects SQL and Python?") keeps both items.
                clean_args: dict[str, Any] = {"items": items}
                if suites:
                    clean_args["suites"] = suites
                return Decision(
                    level=2,
                    intent=intent or "connect_items",
                    capability="discover",
                    args=clean_args,
                    suites=suites,
                    by="model",
                    language=lang_str,
                    stage=stage,
                )
            args = {"items": items, **({"suites": suites} if suites else {})}
        elif cap_str == "roadmap" and intent == "have_want":
            have = str(args.get("have") or "").strip()
            want = str(args.get("want") or "").strip()
            if not have or not want:
                return Decision(
                    level=0,
                    intent="clarify",
                    clarify="What skill or role do you already have, and what role do you want?",
                    by="model",
                    stage=stage,
                )
            return Decision(
                level=2,
                intent="have_want",
                capability="roadmap",
                args={"have": have, "want": want, **({"suites": suites} if suites else {})},
                suites=suites,
                by="model",
                language=lang_str,
                stage=stage,
            )
        if suites and "suites" not in args:
            args["suites"] = suites
        prepared = prepare(cap_str, args)
        if isinstance(prepared, Result):
            return Decision(
                level=0,
                intent="clarify",
                clarify=ROUTE_CLARIFY,
                clarify_options=options,
                by="model",
                language=lang_str,
                stage=stage,
            )
        spec, model = prepared
        clean = model.model_dump(mode="json", by_alias=True)
        level: Level = (
            3
            if (
                (spec.name == "tag" and not clean.get("no_llm", True))
                or (
                    spec.name == "discover" and len(clean.get("items") or []) > LARGE_DISCOVER_ITEMS
                )
            )
            else (2 if intent in {"connect_items", "have_want"} else 1)
        )
        return Decision(
            level=level,
            intent=intent or spec.name,
            capability=spec.name,
            args=clean,
            suites=suites,
            by="model",
            language=lang_str,
            stage=stage,
        )

    # Assistant capabilities: locate, connect, compare, pathfind
    if cap_str in {"compare", "pathfind"}:
        a = str(args.get("from") or args.get("subject") or "").strip()
        b = str(args.get("to") or args.get("secondary_subject") or "").strip()
        if not a or not b:
            return Decision(
                level=0,
                intent="clarify",
                clarify="Which two titles should I compare or find a path between?",
                by="model",
                stage=stage,
            )
        clean_a_args = {"from": a, "to": b}
        return Decision(
            level=2 if (lang_str and lang_str != "en") else 1,
            intent=intent or cap_str,
            capability=cap_str,
            args=clean_a_args,
            suites=suites,
            by="model",
            language=lang_str,
            stage=stage,
        )

    subj = str(args.get("subject") or "").strip()
    if not subj:
        return Decision(
            level=0,
            intent="clarify",
            clarify="Which job title or skill would you like me to look up?",
            clarify_options=options,
            by="model",
            stage=stage,
        )
    out_args: dict[str, Any] = {"subject": subj}
    if args.get("relation_filter") in {"essential", "optional"}:
        out_args["relation_filter"] = args["relation_filter"]
    lvl: Level = 2 if (lang_str and lang_str != "en") else 1
    return Decision(
        level=lvl,
        intent=intent or cap_str,
        capability=cap_str,
        args=out_args,
        suites=suites,
        by="model",
        language=lang_str,
        stage=stage,
    )


def _split_plain_items(body: str) -> list[str]:
    """Split a comma/and-separated list of 2+ named items from plain words."""
    raw_parts = re.split(r"[,;\n]+", body)
    parts: list[str] = []
    for chunk in raw_parts:
        sub = re.split(r"(?:^|\s+)and\s+", chunk.strip(), flags=re.I)
        parts.extend(sub)
    items: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = _clean(part)
        if not cleaned or len(cleaned) > 80 or len(cleaned.split()) > 6:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            items.append(cleaned)
    return items


def _rule_new_intents(text: str, available: Sequence[str]) -> Decision | None:
    """Rule-based match for ``connect_items`` and ``have_want`` before calling a model."""
    suites = list(named_suites(text, available)) or None
    if m := _HAVE_WANT_RE.match(text):
        have = re.sub(r"\s+skills?$", "", _clean(m.group(1)), flags=re.I).strip()
        want = _clean(m.group(2))
        if have and want:
            return Decision(
                level=2,
                intent="have_want",
                capability="roadmap",
                args={"have": have, "want": want, **({"suites": suites} if suites else {})},
                suites=suites,
                by="rule",
            )
    if m := _CONNECT_MANY_RE.match(text):
        raw_body = m.group(1) if m.group(1) is not None else m.group(2)
        body = strip_suite_suffix(raw_body)
        items = _split_plain_items(body)
        if len(items) >= 2:
            return Decision(
                level=2,
                intent="connect_items",
                capability="discover",
                args={
                    "items": [{"item": item} for item in items],
                    **({"suites": suites} if suites else {}),
                },
                suites=suites,
                by="rule",
            )
    if m := _CONNECT_TWO_RE.match(text):
        g1 = m.group(1) if m.group(1) is not None else m.group(3)
        g2 = m.group(2) if m.group(2) is not None else m.group(4)
        a = _clean(g1)
        b = _clean(g2)
        if a and b and a.casefold() != b.casefold():
            return Decision(
                level=2,
                intent="connect_items",
                capability="discover",
                args={
                    "items": [{"item": a}, {"item": b}],
                    **({"suites": suites} if suites else {}),
                },
                suites=suites,
                by="rule",
            )
    if m := _SKILLS_NEED_RE.match(text):
        rel_filter = m.group(1).lower() if m.group(1) else None
        subj = _clean(m.group(2))
        if subj:
            args: dict[str, Any] = {"subject": subj}
            if rel_filter:
                args["relation_filter"] = rel_filter
            return Decision(
                level=1,
                intent="connect",
                capability="connect",
                args=args,
                suites=suites,
                by="rule",
            )
    if m := _WHAT_DOES_RE.match(text):
        subj = _clean(m.group(1))
        if subj:
            return Decision(
                level=1,
                intent="locate",
                capability="locate",
                args={"subject": subj},
                suites=suites,
                by="rule",
            )
    return None


#: Requests that carry their own subject, so an open picker is not what they answer.
_SELF_CONTAINED = frozenset(
    {"successors", "predecessors", "roadmap", "map", "discover", "tag", "pathfind", "compare"}
)


def _explicit_request(text: str, available: Sequence[str]) -> bool:
    """True for "what comes after X", "map X", "path from A to B"...: not a reply to a picker."""
    kw = _keyword(text, available)
    return isinstance(kw, Routed) and kw.call.capability in _SELF_CONTAINED


def _bare_title_rule(text: str, available: Sequence[str]) -> Decision | None:
    """Short bare occupation/skill title (e.g. ``chef``, ``nurse``) -> rule locate."""
    if any(ch in text for ch in ("?", ",", ";", "/", "—", ":")):
        return None
    if _ANY_CUE.search(text) or _LIST_CUE.search(text):
        return None
    cleaned = strip_suite_suffix(text.strip()).strip("\"'!. ")
    words = cleaned.split()
    if not (1 <= len(words) <= 3):
        return None
    if words[0].casefold() in _QUESTION_STARTERS:
        return None
    suites = list(named_suites(text, available)) or None
    return Decision(
        level=1,
        intent="locate",
        capability="locate",
        args={"subject": cleaned},
        suites=suites,
        by="rule",
    )


def _stub_fallback(text: str, available: Sequence[str]) -> Decision:
    """Deterministic fallback when no real LLM client is configured."""
    suites = list(named_suites(text, available)) or None
    if new_intent := _rule_new_intents(text, available):
        return new_intent
    if m := _PATH_SIMPLE_RE.match(text):
        from_name = _named(m.group(1))
        to_name = _named(m.group(2))
        if from_name and to_name:
            return Decision(
                level=1,
                intent="pathfind",
                capability="pathfind",
                args={"from": from_name, "to": to_name},
                suites=suites,
                by="rule",
            )
    stripped_cmp = strip_suite_suffix(text.strip().rstrip("?.!"))
    if m := re.match(
        r"^(?:please\s+)?compare\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)$",
        stripped_cmp,
        re.I,
    ):
        left, right = _clean(m.group(1)), _clean(m.group(2))
        if left and right:
            return Decision(
                level=1,
                intent="compare",
                capability="compare",
                args={"from": left, "to": right},
                suites=suites,
                by="rule",
            )
    return Decision(
        level=1,
        intent="locate",
        capability="locate",
        args={"subject": strip_suite_suffix(text.strip())},
        suites=suites,
        by="rule",
    )


def _ask_model(
    text: str,
    available: Sequence[str],
    llm_client: LLMClient,
    *,
    fallback: Decision | None,
    kw: Routed | Clarify | None,
) -> Decision:
    """One model call decides the intent. When the call fails, ``fallback`` (the rules'
    answer) is used if there is one, so a greeting never turns into "I couldn't tell"."""
    key = plan_key(
        text,
        f"understand:{','.join(available)}",
        prompt=UNDERSTAND_SYSTEM,
        model=str(getattr(llm_client, "model", "")),
    )
    cached = get_plan(key)
    stage: StageUsage | None = None
    if cached is not None:
        try:
            raw = json.loads(cached)
            if isinstance(raw, dict):
                return _validate_model_decision(raw, text=text, available=available, stage=None)
        except ValueError:
            pass

    try:
        result, stage = measure_complete(
            llm_client,
            [
                Message(role="system", content=UNDERSTAND_SYSTEM),
                Message(
                    role="user",
                    content=f"Available taxonomies: {', '.join(available) or 'none'}\n"
                    f"Message: {json.dumps(text, ensure_ascii=False)}",
                ),
            ],
            stage="understand",
            effort="none",
        )
        raw = json_object(result.text)
    except (LLMError, ValueError):
        return fallback or Decision(
            level=0,
            intent="clarify",
            clarify=kw.text if isinstance(kw, Clarify) else ROUTE_CLARIFY,
            by="model",
            stage=stage,
        )

    if isinstance(raw, dict):
        set_plan(key, json.dumps(raw, sort_keys=True))
        dec = _validate_model_decision(raw, text=text, available=available, stage=stage)
        if dec.intent == "clarify" and isinstance(kw, Clarify) and dec.clarify == ROUTE_CLARIFY:
            return dec.model_copy(update={"clarify": kw.text})
        return dec

    return fallback or Decision(
        level=0,
        intent="clarify",
        clarify=kw.text if isinstance(kw, Clarify) else ROUTE_CLARIFY,
        by="model",
        stage=stage,
    )


def understand(
    text: str,
    attachments: Sequence[dict[str, Any]] | None,
    state: SessionState,
    llm_client: LLMClient | None,
    available: Sequence[str],
) -> Decision:
    """Classify one user turn into a validated ``Decision`` with level 0-3."""
    stripped = text.strip()
    if not stripped:
        return Decision(
            level=0,
            intent="clarify",
            clarify="Type a job title, a skill, or /help to see commands.",
            by="rule",
        )

    # 1. Slash command
    if stripped.startswith("/"):
        try:
            parsed = parse_command(stripped)
        except UnknownCommand:
            parsed = None
        if parsed is not None and parsed.name == "help":
            return Decision(level=0, intent="help", capability=None, args={}, by="rule")
        return Decision(
            level=0,
            intent="command",
            capability=None,
            args={"command": stripped},
            by="rule",
        )

    # Pending yes/no confirmation (Level 3 / tag confirm)
    if state.pending_call is not None and (is_bare_yes(stripped) or _BARE_NO_RE.match(stripped)):
        return Decision(
            level=0,
            intent="confirm",
            args={"yes": is_bare_yes(stripped)},
            by="rule",
        )

    # 2. Conversation (greetings, about, help, refusals). With a model configured, the model
    #    decides and words these; the patterns below are only its fallback when the call fails,
    #    and the whole answer when no model is set up.
    def _via(rule_decision: Decision) -> Decision:
        if llm_client is None or not uses_chat_phrasing(llm_client):
            return rule_decision
        return _ask_model(stripped, available, llm_client, fallback=rule_decision, kw=None)

    if out_of_scope(stripped):
        return _via(Decision(level=0, intent="refuse", args={"reason": "scope"}, by="rule"))

    if _ABOUT_TA_RE.match(stripped):
        return _via(Decision(level=0, intent="about_ta", by="rule"))

    if _BYE_RE.match(stripped):
        return _via(Decision(level=0, intent="smalltalk", args={"bye": True}, by="rule"))

    rl = route_line(stripped)
    if rl.kind == "greet":
        return _via(
            Decision(
                level=0,
                intent="smalltalk",
                args={"thanks": stripped.casefold().startswith(("thank", "gracias", "tack"))},
                by="rule",
            )
        )
    if rl.kind == "help_plain":
        return _via(Decision(level=0, intent="help", by="rule"))
    if rl.kind == "catalogue":
        return _via(Decision(level=0, intent="refuse", args={"reason": "catalogue"}, by="rule"))
    if rl.kind == "pick":
        return Decision(
            level=0,
            intent="pick",
            args={"pick": rl.pick, "picks": list(rl.picks)},
            by="rule",
        )
    if rl.kind == "show_suite":
        return Decision(
            level=0,
            intent="show_suite",
            args={"token": rl.show_token},
            by="rule",
        )
    if rl.kind == "chat":
        return Decision(level=0, intent="chat", by="rule")
    if rl.kind == "recall":
        return Decision(level=0, intent="recall", by="rule")

    unattached = named_unattached(stripped, available)
    if unattached:
        return Decision(
            level=0,
            intent="clarify",
            clarify=UNATTACHED.format(
                names=", ".join(unattached),
                available=", ".join(available) or "none",
            ),
            by="rule",
        )

    if rl.kind == "advice":
        kw_advice = _keyword(stripped, available)
        if isinstance(kw_advice, Routed) and kw_advice.call.capability in (
            "roadmap",
            "successors",
            "predecessors",
        ):
            return Decision(
                level=1,
                intent=kw_advice.call.capability,
                capability=kw_advice.call.capability,
                args=dict(kw_advice.call.input),
                suites=kw_advice.call.input.get("suites"),
                by="rule",
            )
        current, goal = profile_titles()
        compared = (
            (state.recent[-2], state.recent[-1])
            if len(state.recent) >= 2 and any(r.capability == "compare" for r in state.last_results)
            else None
        )
        if advice_plan(stripped, current=current, goal=goal, compared=compared) is not None:
            return Decision(
                level=1,
                intent="followup",
                args={"followup": True, "advice": True},
                by="rule",
            )
        return _via(Decision(level=0, intent="refuse", args={"reason": "advice"}, by="rule"))

    # Attachments waiting for an instruction
    if attachments:
        att = attachments[0]
        rows = int(att.get("rows") or 0)
        att_kind = str(att.get("kind") or "list")
        if re.search(r"\b(?:tag|classify|label)\b", stripped, re.I):
            return Decision(
                level=3,
                intent="tag",
                capability="tag",
                args={"attachment": att.get("name"), "rows": rows},
                by="rule",
            )
        if re.search(r"\b(?:map|connect|discover|assumptions?)\b", stripped, re.I):
            lvl: Level = 3 if (att_kind == "table" or rows > LARGE_DISCOVER_ITEMS) else 1
            return Decision(
                level=lvl,
                intent="discover",
                capability="discover",
                args={"attachment": att.get("name"), "rows": rows},
                by="rule",
            )

    # Salary / BLS pay rule
    if (
        state.bindings
        and is_facts_followup(stripped, state.bindings)
        and not salary_subject(stripped)
    ):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    subject = salary_subject(stripped)
    if subject == "" or (subject and "bls" not in available):
        return Decision(level=0, intent="clarify", clarify=SALARY_REFUSE, by="rule")
    if subject:
        return Decision(
            level=1,
            intent="locate",
            capability="locate",
            args={"subject": subject, "suite": "bls"},
            suites=["bls"],
            by="rule",
        )

    # Direct node ID lookup
    if _NODE_ID_RE.match(stripped):
        return Decision(
            level=1,
            intent="locate",
            capability="locate",
            args={"subject": stripped},
            by="rule",
        )

    # Active session followups (expand list, pick skill, narrow picker, denied standing, pair)
    if is_expand_list(stripped) or (
        is_bare_yes(stripped) and can_expand_connect(state.last_result)
    ):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if can_expand_connect(state.last_result) and parse_skill_mention(stripped) is not None:
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if (
        len(state.recent) >= 2
        and any(r.capability == "compare" for r in state.last_results)
        and refers_to_one(stripped)
    ):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if (
        (state.pending or state.areas)
        and not is_statement(stripped)
        and pair_followup(stripped, state.recent) is None
        and not _explicit_request(stripped, available)
    ):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if state.bindings and is_describe_followup(stripped, state.bindings):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if denied_subject(stripped):
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")
    if pair_followup(stripped, state.recent) is not None:
        return Decision(level=1, intent="followup", args={"followup": True}, by="rule")

    # Vague single-phrase clarify rules
    for rx, clarify_msg, options in _VAGUE_RULES:
        if rx.match(stripped):
            return _via(
                Decision(
                    level=0,
                    intent="clarify",
                    clarify=clarify_msg,
                    clarify_options=list(options),
                    by="rule",
                )
            )

    # 3. Existing keyword router (_keyword)
    kw = _keyword(stripped, available)
    if isinstance(kw, Routed):
        cap = kw.call.capability
        inp = dict(kw.call.input)
        kw_level: Level = (
            3
            if (cap == "tag" and inp.get("no_llm") is False)
            or (cap == "discover" and len(inp.get("items") or []) > LARGE_DISCOVER_ITEMS)
            else 1
        )
        return Decision(
            level=kw_level,
            intent=cap,
            capability=cap,
            args=inp,
            file=kw.file,
            suites=inp.get("suites"),
            by="rule",
        )
    if isinstance(kw, Clarify) and (
        kw.final or len(stripped.split()) <= 4 or not uses_chat_phrasing(llm_client)
    ):
        return Decision(level=0, intent="clarify", clarify=kw.text, by="rule")

    if new_intent := _rule_new_intents(stripped, available):
        return new_intent

    if bare := _bare_title_rule(stripped, available):
        return _via(bare)

    # Check if text has a path that doesn't exist without a keyword cue
    found_paths, missing_paths = _paths(stripped)
    if missing_paths and not found_paths and len(stripped.split()) <= 3:
        return Decision(
            level=0,
            intent="clarify",
            clarify=f"I can't find {Path(missing_paths[0])}. Check the path or attach a file.",
            by="rule",
        )

    # 4. Model call on intent model (strict JSON), or deterministic stub fallback
    if not uses_chat_phrasing(llm_client):
        return _stub_fallback(stripped, available)
    assert llm_client is not None
    return _ask_model(stripped, available, llm_client, fallback=None, kw=kw)
