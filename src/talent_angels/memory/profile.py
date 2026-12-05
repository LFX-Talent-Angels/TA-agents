"""Read and write structured user-profile facts to USER.md.

Only what the user says about themselves is written: a lookup or a pick is
not a statement about the user. Node IDs + labels only — no prose descriptions.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

from talent_angels.contracts.models import NodeRef
from talent_angels.memory.files import MEMORY_FILE_LOCK, atomic_write_text, read_text_or_empty
from talent_angels.memory.paths import user_md


def _node_id_str(node: NodeRef) -> str:
    """Return suite:id_or_slug for display in USER.md.

    Normalises three source_id shapes so the stored id never doubles the suite
    prefix (a graph id like ``onet:occupation:51-4121.00`` was historically
    written back as ``onet:onet:occupation:...``):
    1. ``http...``         → last URI path segment
    2. ``<suite>:<rest>``  → last ``:<code>`` segment (graph-id pipeline fallback)
    3. anything else       → as-is (native id, e.g. O*NET SOC code)
    """
    source_id = (node.source_id or "").strip()
    if source_id:
        if source_id.startswith("http"):
            slug = source_id.rstrip("/").rsplit("/", 1)[-1]
        elif source_id.startswith(f"{node.suite}:"):
            slug = source_id.rsplit(":", 1)[-1]
        else:
            slug = source_id
    else:
        slug = node.pref_label.lower().replace(" ", "-")
    return f"{node.suite}:{slug}"


def read_user_profile() -> str:
    """Returns raw USER.md content, empty string if not found."""
    return read_text_or_empty(user_md())


def _label_of(line: str) -> str:
    """``GOAL: data analyst  [esco:x]`` → ``data analyst``."""
    return line.split(":", 1)[1].split("  [", 1)[0].strip()


def profile_titles() -> tuple[str | None, str | None]:
    """(current job, goal) as stored, ESCO's standing first when there are several."""
    standing: dict[str, str] = {}
    goal: str | None = None
    for line in read_user_profile().splitlines():
        if line.startswith("GOAL:"):
            goal = _label_of(line) or None
        elif line.startswith("STANDING[") and "]:" in line:
            suite = line[len("STANDING[") : line.index("]")]
            standing[suite] = _label_of(line.replace("]:", ":", 1))
    current = standing.get("esco") or next(iter(standing.values()), None)
    return current or None, goal


def profile_line() -> str | None:
    """ "current job: X; goal: Y" for the planner, or None when nothing is saved."""
    current, goal = profile_titles()
    parts = [f"current job: {current}" if current else "", f"goal: {goal}" if goal else ""]
    line = "; ".join(part for part in parts if part)
    return line or None


# Hermes-style caps (docs: Persistent Memory). USER.md holds the user profile.
USER_MAX_CHARS = 1375


def _node_label(node: NodeRef) -> str:
    """Guard: refuse to persist blank labels — they clobber a good standing."""
    label = (node.pref_label or "").strip()
    if not label or label.casefold() == "none":
        return ""
    return label


def _prune_to_limit(content: str, limit: int | None = None) -> str:
    """Deterministic consolidation when USER.md would exceed USER_MAX_CHARS.

    Eviction order (least → most important): oldest STANDING line, then the
    oldest REJECTED entries, then GOAL is kept last. Mirrors Hermes' "make
    room before retrying" — here done in code because writes are code-driven.
    """
    if limit is None:
        limit = USER_MAX_CHARS
    if len(content) <= limit:
        return content
    lines = content.splitlines()
    # 1. Oldest STANDING line (first seen in file = earliest `since`).
    for i, line in enumerate(lines):
        if line.startswith("STANDING["):
            candidate = lines[:i] + lines[i + 1 :]
            if len("\n".join(candidate)) <= limit:
                return "\n".join(candidate)
    # 2. Oldest REJECTED entries (drop from the tail of the list, i.e. earlier).
    for i, line in enumerate(lines):
        if line.startswith("REJECTED:"):
            entries = [e.strip() for e in line[len("REJECTED:") :].split(",") if e.strip()]
            while entries and len("\n".join(lines)) > limit:
                entries.pop(0)  # drop oldest first
                lines[i] = "REJECTED: " + ", ".join(entries)
            break
    if len("\n".join(lines)) <= limit:
        return "\n".join(lines)
    # 3. Last resort: GOAL after everything else failed.
    kept = [line for line in lines if not line.startswith(("STANDING[", "REJECTED:"))]
    return "\n".join(kept) if len("\n".join(kept)) <= limit else kept[-1]


def _rewrite(update: Callable[[list[str]], list[str]]) -> None:
    """Read-modify-write USER.md under the memory-file lock, atomically."""
    with MEMORY_FILE_LOCK:
        lines = update(read_user_profile().splitlines())
        atomic_write_text(user_md(), _prune_to_limit("\n".join(lines)) + "\n")


def write_standing(node: NodeRef) -> None:
    """Called on explicit confirm. Updates STANDING line in USER.md.

    Format: STANDING: <pref_label>  [<suite>:<source_id or slug>]   since: <YYYY-MM-DD>
    If a STANDING line already exists, replace it. If not, insert at the top.
    Blank/no-op labels are refused so a bad node never clobbers a good line.
    """
    label = _node_label(node)
    if not label:
        return
    tag = _node_id_str(node)
    today = date.today().isoformat()
    new_line = f"STANDING[{node.suite}]: {label}  [{tag}]   since: {today}"

    def update(lines: list[str]) -> list[str]:
        for i, line in enumerate(lines):
            if line.startswith(f"STANDING[{node.suite}]:"):
                lines[i] = new_line
                return lines
        return [new_line, *lines]

    _rewrite(update)


def write_rejected(node: NodeRef) -> None:
    """Appends to REJECTED line in USER.md (comma-separated).

    Format: REJECTED: <label> [<suite>:<id_or_slug>], <label> [<suite>:<id_or_slug>]
    """
    label = _node_label(node)
    if not label:
        return
    entry = f"{label} [{_node_id_str(node)}]"

    def update(lines: list[str]) -> list[str]:
        for i, line in enumerate(lines):
            if line.startswith("REJECTED:"):
                existing = line[len("REJECTED:") :].strip()
                lines[i] = f"REJECTED: {existing}, {entry}" if existing else f"REJECTED: {entry}"
                return lines
        return [*lines, f"REJECTED: {entry}"]

    _rewrite(update)


def drop_standing_matching(subject: str) -> list[str]:
    """Remove current-job lines naming ``subject`` and record them as rejected.

    "I am not a teacher" after "dance teacher" was saved: the denial is about
    the saved title, so it is matched on whole words of that title, not searched.
    Returns the removed titles (one per suite line).
    """
    words = subject.casefold().split()
    removed: list[str] = []

    def names_subject(label: str) -> bool:
        tokens = label.casefold().replace("-", " ").split()
        return bool(words) and all(
            any(token == word or token == f"{word}s" for token in tokens) for word in words
        )

    def update(lines: list[str]) -> list[str]:
        kept: list[str] = []
        entries: list[str] = []
        for line in lines:
            if line.startswith("STANDING[") and "]:" in line:
                body = line.split("]:", 1)[1]
                label = body.split("  [", 1)[0].strip()
                if names_subject(label):
                    tag = body.split("  [", 1)[1].split("]", 1)[0] if "  [" in body else ""
                    removed.append(label)
                    entries.append(f"{label} [{tag}]" if tag else label)
                    continue
            kept.append(line)
        if not entries:
            return lines
        for i, line in enumerate(kept):
            if line.startswith("REJECTED:"):
                existing = line[len("REJECTED:") :].strip()
                joined = ", ".join(entries)
                kept[i] = f"REJECTED: {existing}, {joined}" if existing else f"REJECTED: {joined}"
                return kept
        return [*kept, "REJECTED: " + ", ".join(entries)]

    _rewrite(update)
    return removed


def write_goal(node: NodeRef) -> None:
    """Updates GOAL line in USER.md.

    Format: GOAL: <pref_label>  [<suite>:<source_id or slug>]
    """
    label = _node_label(node)
    if not label:
        return
    new_line = f"GOAL: {label}  [{_node_id_str(node)}]"

    def update(lines: list[str]) -> list[str]:
        for i, line in enumerate(lines):
            if line.startswith("GOAL:"):
                lines[i] = new_line
                return lines
        return [*lines, new_line]

    _rewrite(update)


def write_skill(skill: str) -> None:
    """Record a skill the user stated they know on the ``SKILLS:`` line in USER.md."""
    cleaned = " ".join(skill.split()).strip(" ,.;:!?\"'")
    if not cleaned or len(cleaned) > 80 or cleaned.casefold() == "none":
        return

    def update(lines: list[str]) -> list[str]:
        for i, line in enumerate(lines):
            if line.startswith("SKILLS:"):
                existing = [s.strip() for s in line[len("SKILLS:") :].split(",") if s.strip()]
                if any(s.casefold() == cleaned.casefold() for s in existing):
                    return lines
                existing.append(cleaned)
                lines[i] = "SKILLS: " + ", ".join(existing)
                return lines
        return [*lines, f"SKILLS: {cleaned}"]

    _rewrite(update)


def profile_skills() -> list[str]:
    """Return skills recorded on the ``SKILLS:`` line in USER.md."""
    for line in read_user_profile().splitlines():
        if line.startswith("SKILLS:"):
            return [s.strip() for s in line[len("SKILLS:") :].split(",") if s.strip()]
    return []


#: Most-important first: a card truncated by line count must never lose the
#: goal or the rejections to a pile of per-suite STANDING lines.
_CARD_ORDER = ("GOAL:", "REJECTED:", "STANDING[", "SKILLS:")
_CARD_MAX_LINES = 6


def profile_prefix() -> str:
    """Returns a USER.md profile card for LLM system prompts, or empty string."""
    content = read_user_profile().strip()
    if not content:
        return ""
    lines = [line for line in content.splitlines() if line.strip()]

    def rank(line: str) -> int:
        for i, prefix in enumerate(_CARD_ORDER):
            if line.startswith(prefix):
                return i
        return len(_CARD_ORDER)

    card = "\n".join(_card_line(line) for line in sorted(lines, key=rank)[:_CARD_MAX_LINES])
    return f"[User profile — confirmed by user, not from taxonomy]\n{card}\n\n"


def profile_entries() -> list[tuple[str, str, str]]:
    """What the user told us as (kind, suite, titles): goal, current, rejected."""
    entries: list[tuple[str, str, str]] = []
    order = {"goal": 0, "rejected": 1, "current": 2}
    for line in read_user_profile().splitlines():
        head, _, rest = line.partition(":")
        titles = re.sub(r"\s+since:.*$", "", re.sub(r"\s*\[[^\]]*\]", "", rest)).strip()
        if not titles:
            continue
        if head == "GOAL":
            entries.append(("goal", "", titles))
        elif head == "REJECTED":
            entries.append(("rejected", "", titles))
        elif head.startswith("STANDING[") and head.endswith("]"):
            entries.append(("current", head[len("STANDING[") : -1], titles))
    return sorted(entries, key=lambda entry: order[entry[0]])


#: "my job"/"my goal" as a reference ("path from my job to data analyst"),
#: not the GOAL_RE/STANDING_RE declaration forms ("my goal is X") those
#: regexes already own (llm_plan.py). Checked case-insensitively. Spanish and
#: Swedish equivalents included (#94) — i18n.py's own "you" strings aren't
#: reused here since these are fixed reference phrases, not template text.
#: Grouped by language (not just one flat set) so a caller that bypasses the
#: LLM for this phrase — and so never gets the LLM's own ``language`` read
#: of the message — can still tell ``set_language`` which language it was.
_PROFILE_REFERENCE_PHRASES: dict[str, dict[str, frozenset[str]]] = {
    "en": {
        "job": frozenset({"my job", "my current job", "my current role", "my current occupation"}),
        "goal": frozenset({"my goal", "my career goal"}),
    },
    "es": {
        "job": frozenset(
            {"mi trabajo", "mi trabajo actual", "mi puesto actual", "mi ocupación actual"}
        ),
        "goal": frozenset(
            {"mi meta", "mi objetivo", "mi meta profesional", "mi objetivo profesional"}
        ),
    },
    "sv": {
        "job": frozenset(
            {"mitt jobb", "mitt nuvarande jobb", "min nuvarande roll", "mitt nuvarande yrke"}
        ),
        "goal": frozenset({"mitt mål", "mitt karriärmål"}),
    },
}
_MY_JOB_PHRASES = frozenset().union(
    *(by_kind["job"] for by_kind in _PROFILE_REFERENCE_PHRASES.values())
)
_MY_GOAL_PHRASES = frozenset().union(
    *(by_kind["goal"] for by_kind in _PROFILE_REFERENCE_PHRASES.values())
)
_PHRASE_LANGUAGE: dict[str, str] = {
    phrase: lang
    for lang, by_kind in _PROFILE_REFERENCE_PHRASES.items()
    for phrases in by_kind.values()
    for phrase in phrases
}


def pathfind_reference_language(phrase: str) -> str | None:
    """The language code a "my job"/"my goal" reference phrase was matched
    in ("en", "es", "sv"), or None if ``phrase`` is not one of them."""
    return _PHRASE_LANGUAGE.get(phrase.strip().casefold())


def pathfind_reference_kind(text: str) -> str | None:
    """ "job" or "goal" when ``text`` is a "my job"/"my goal" reference, else None."""
    normalized = text.strip().casefold()
    if normalized in _MY_JOB_PHRASES:
        return "job"
    if normalized in _MY_GOAL_PHRASES:
        return "goal"
    return None


def find_pathfind_references(text: str) -> tuple[tuple[str, int] | None, tuple[str, int] | None]:
    """The earliest "my job" reference and the earliest "my goal" reference
    found anywhere in ``text`` (each as ``(phrase, character offset)``, or
    None if that kind is not named at all).

    For a pathfind phrased in a sentence shape no English regex owns (#94 —
    e.g. Spanish "¿cómo paso de mi trabajo a mi meta?"), the caller can
    still recognize a profile reference by scanning the raw text rather
    than requiring a fixed sentence pattern per language. The offsets let
    the caller order the two (job before goal, or the reverse) without
    knowing the sentence's grammar.
    """
    normalized = text.casefold()

    def earliest(phrases: frozenset[str]) -> tuple[str, int] | None:
        best: tuple[str, int] | None = None
        for phrase in phrases:
            index = normalized.find(phrase)
            if index != -1 and (best is None or index < best[1]):
                best = (phrase, index)
        return best

    return earliest(_MY_JOB_PHRASES), earliest(_MY_GOAL_PHRASES)


def resolve_pathfind_subject(text: str, *, suite_name: str) -> str | None:
    """ "my job" / "my goal" -> the saved profile title for this suite; unchanged otherwise.

    "my job" resolves against this suite's own ``STANDING[suite_name]``; "my
    goal" resolves against ``GOAL`` (suite-free text, reused for any suite).
    Returns None — never the literal phrase — when the reference has nothing
    saved yet (#94): running "my job" through Locate as if it were a title
    produced an honest-looking but misleading "no node for that phrase" miss,
    blaming the search for not knowing the user's job. The caller is
    expected to turn None into a reply that asks for "I am a ..." / "my goal
    is ..." instead (``pathfind_reference_kind`` says which one).
    """
    normalized = text.strip().casefold()
    if normalized in _MY_JOB_PHRASES:
        return next(
            (
                title
                for kind, suite, title in profile_entries()
                if kind == "current" and suite == suite_name
            ),
            None,
        )
    if normalized in _MY_GOAL_PHRASES:
        return next((title for kind, _, title in profile_entries() if kind == "goal"), None)
    return text


def profile_facts() -> list[str]:
    """What the user told us, one readable line each, for showing back to them."""
    lines = [line for line in read_user_profile().splitlines() if line.strip()]
    order = {prefix: i for i, prefix in enumerate(_CARD_ORDER)}

    def rank(line: str) -> int:
        return next((i for prefix, i in order.items() if line.startswith(prefix)), len(order))

    return [_card_line(line, you=True) for line in sorted(lines, key=rank)]


def _card_line(line: str, *, you: bool = False) -> str:
    """One USER.md line in words a model reads right, without ids.

    The raw "REJECTED: nurse assistant [esco:...]" was read as the user's job
    with a contradiction attached; "Not their job (they said so)" is not.
    """
    head, _, rest = line.partition(":")
    # Every "label [id]" entry keeps its label ("a [x], b [y]" -> "a, b").
    title = re.sub(r"\s*\[[^\]]*\]", "", rest)
    title = re.sub(r"\s+since:.*$", "", title).strip()
    if head == "GOAL":
        return f"Goal: {title}"
    if head == "REJECTED":
        return (
            f"Not your job (you said so): {title}"
            if you
            else (f"Not their job (they said so): {title}")
        )
    if head.startswith("STANDING[") and head.endswith("]"):
        return f"Current job ({head[len('STANDING[') : -1]}): {title}"
    if head == "SKILLS":
        return f"Skills you know: {title}" if you else f"Skills known: {title}"
    return line
