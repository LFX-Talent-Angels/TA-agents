"""Uploaded tagging projects: storage, owner, content checks, table rows, app decisions.

`<tag root>/<owner or "shared">/<project id>/` is an ordinary tag project (`inputs/input.<ext>`,
`out/`, `.ta-tag/`) plus `project.json`, so the runner and the CLI work on it unchanged and the
ledger stays the only record of tags and decisions. The user's filename is a display name only;
every path here is built from fixed names and a generated id, then checked against the root.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import secrets
import shutil
import string
import uuid
import zipfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field

from talent_angels.assistant.crosswalk import BRIDGED_SUITES, ESCO, with_esco_bridge
from talent_angels.engine.jobs import _inside_root, tag_root
from talent_angels.memory.paths import current_user
from talent_angels.suites import SuiteRegistry
from talent_angels.suites.measured import MeasuredSuite
from talent_angels.tagging.ledger import Ledger
from talent_angels.tagging.models import Document, TagRecord, TagUnit, Verdict
from talent_angels.tagging.profile import Profile, load_profile
from talent_angels.tagging.readers import read_document
from talent_angels.tagging.readers.base import ReaderError
from talent_angels.tagging.readers.table import _rows_for, csv_records, decode_csv
from talent_angels.tagging.review import (
    APP_SOURCE,
    ReviewAction,
    ReviewDecision,
    apply_decisions,
    pending_retries,
)
from talent_angels.tagging.runner import _lookup_by_suite, _search_by_suite
from talent_angels.tagging.select import select_units
from talent_angels.tagging.writers.tagged_original import TAGGED_SUFFIX, status_word

MAX_BYTES = 10 * 1024 * 1024
MAX_ZIP_ENTRIES = 2000
MAX_UNPACKED_BYTES = 100 * 1024 * 1024
MAX_CSV_ROWS = 50_000
PROJECT_ID = re.compile(r"^[a-z0-9]{12}$")
EXTENSIONS = (".xlsx", ".csv", ".json")
FILE_KINDS = ("original", "tagged", "review", "gaps")
MEDIA_TYPES = {
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv",
    ".json": "application/json",
}
#: `verdict=` filter values of the rows endpoint ("changed" is by decision, not verdict).
VERDICT_GROUPS: dict[str, tuple[Verdict, ...]] = {
    "accepted": (Verdict.ACCEPTED, Verdict.HUMAN_ACCEPTED),
    "review": (Verdict.REVIEW, Verdict.ERROR, Verdict.UNAVAILABLE),
    "partial": (Verdict.ADJACENT,),
    "gap": (Verdict.GAP, Verdict.HUMAN_GAP),
}


class UploadRejected(ValueError):
    """The file is not one we take; `status` is the HTTP code that says why."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


class ProjectNotFound(LookupError):
    """No such project for this caller (someone else's is not found, not forbidden)."""


class AppDecision(BaseModel):
    """One edit from the table: a `ReviewDecision` without what the server fills in."""

    model_config = ConfigDict(extra="forbid")

    unit_key: str = Field(min_length=1, max_length=64)
    suite: str = Field(min_length=1, max_length=32)
    action: ReviewAction
    alt_index: int | None = Field(default=None, ge=2, le=100)
    hint: str = Field(default="", max_length=1000)
    base_fp: str = Field(min_length=1, max_length=64)
    #: The alternative ids the table showed, so `alt_index` cannot land on another one.
    alt_ids: list[str] | None = Field(default=None, max_length=100)


@dataclass
class Project:
    id: str
    path: Path
    meta: dict[str, Any]

    @property
    def input(self) -> Path:
        return self.path / "inputs" / f"input{self.meta['ext']}"

    @property
    def job_path(self) -> str:
        """What `POST /v1/jobs` takes as `path`: relative to the tag root."""
        return self.path.relative_to(tag_root()).as_posix()

    @cached_property
    def doc_key(self) -> str:
        """Names the runner's output files: "input" for a table, the content's own for JSON."""
        return read_document(self.input).key

    def profile(self) -> Profile:
        return load_profile(self.path)

    def document(self) -> tuple[Document, list[TagUnit]]:
        doc = read_document(self.input)
        return doc, select_units(doc, self.profile())[0]

    def ledger(self) -> Ledger:
        return Ledger(self.path / ".ta-tag")


def _owner_folder(owner: str | None) -> str:
    return owner or "shared"


def display_filename(raw: str) -> str:
    """The user's filename, for showing and downloading only: no folders or control chars."""
    name = re.split(r"[/\\]", raw)[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip().lstrip(".")
    stem, dot, ext = name.rpartition(".")
    return f"{stem[:100]}{dot}{ext}" if dot else name[:100]


def _check_xlsx(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        raise UploadRejected("This is not an Excel (.xlsx) file.") from exc
    if len(entries) > MAX_ZIP_ENTRIES:
        raise UploadRejected("This workbook has too many parts.", 413)
    # `zipfile` never reads past an entry's declared size, so the declared total is a real cap.
    if sum(entry.file_size for entry in entries) > MAX_UNPACKED_BYTES:
        raise UploadRejected("This workbook is too large when unpacked.", 413)
    names = {entry.filename for entry in entries}
    if any(name.lower().endswith("vbaproject.bin") for name in names):
        raise UploadRejected("Workbooks with macros are not accepted; save it as .xlsx.")
    if not {"[Content_Types].xml", "xl/workbook.xml"} <= names:
        raise UploadRejected("This is not an Excel (.xlsx) file.")


def _check_content(ext: str, data: bytes) -> list[str]:
    """Raise unless the bytes are what the extension says; return warnings."""
    if ext == ".xlsx":
        _check_xlsx(data)
        return []
    try:
        if ext == ".json":
            json.loads(data.decode("utf-8-sig"))
            return []
        text, encoding = decode_csv(data)
        if "\x00" in text:
            raise UploadRejected("This is not a text CSV file.")
        records, _ = csv_records(text)
    except (UnicodeDecodeError, ValueError, RecursionError, csv.Error) as exc:
        what = "JSON" if ext == ".json" else "a UTF-8 CSV"
        raise UploadRejected(f"This file cannot be read as {what}.") from exc
    if len(records) > MAX_CSV_ROWS + 1:
        raise UploadRejected(f"A CSV may have at most {MAX_CSV_ROWS} rows.", 413)
    if encoding == "cp1252":
        return ["The file is not UTF-8; it was read as Windows-1252. Check accented letters."]
    return []


def losses(path: Path) -> tuple[list[str], list[str]]:
    """(what the copy with tag columns loses, other things to know about it)."""
    if path.suffix.lower() == ".csv":
        return [], ["Quoting may differ where the original quoted cells that did not need it."]
    if path.suffix.lower() != ".xlsx":
        return [], []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()

        def has(prefix: str) -> bool:
            return any(name.startswith(prefix) for name in names)

        def any_holds(prefix: str, *needles: bytes) -> bool:
            return any(
                any(needle in archive.read(name) for needle in needles)
                for name in names
                if name.startswith(prefix) and name.endswith(".xml")
            )

        # openpyxl re-draws charts from its own partial model and drops images without Pillow.
        found = [
            (has("xl/charts/"), "Charts are not copied exactly into the tagged file"),
            (has("xl/media/"), "Images are not copied into the tagged file"),
            (
                has("xl/ctrlProps/") or any_holds("xl/drawings/drawing", b":sp ", b":sp>"),
                "Shapes, text boxes and form controls are not copied into the tagged file",
            ),
            (has("xl/pivotTables/"), "Pivot tables may not survive in the tagged file"),
            (
                has("xl/threadedComments/"),
                "Threaded comments are not copied into the tagged file",
            ),
            (has("xl/slicers/"), "Slicers are not copied into the tagged file"),
            (
                any_holds("xl/worksheets/", b"sparklineGroup"),
                "Sparklines are not copied into the tagged file",
            ),
        ]
        notes = (
            [
                "Formulas are recalculated when the tagged file is opened; quick previews may "
                "show them blank."
            ]
            if any_holds("xl/worksheets/", b"<f>", b"<f ")
            else []
        )
    return [text for present, text in found if present], notes


def create(filename: str, data: bytes) -> dict[str, Any]:
    """Check and store an upload. Nothing stays on disk when it is refused."""
    name = display_filename(filename)
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise UploadRejected("Upload an .xlsx, .csv or .json file.", 415)
    if len(data) > MAX_BYTES:
        raise UploadRejected("The file is larger than 10 MB.", 413)
    warnings = _check_content(ext, data)

    owner = current_user()
    alphabet = string.ascii_lowercase + string.digits
    pid = "".join(secrets.choice(alphabet) for _ in range(12))
    folder = tag_root() / _owner_folder(owner) / pid
    (folder / "inputs").mkdir(parents=True)
    try:
        meta = {
            "id": pid,
            "owner": owner,
            "filename": name,
            "ext": ext,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        project = Project(id=pid, path=folder, meta=meta)
        project.input.write_bytes(data)
        if ext != ".json":  # a plain table has no kind headings: every row is an item
            (folder / "tag.yaml").write_text("base_profile: generic\n", encoding="utf-8")
        sheets: list[str] = []
        columns: list[str] = []
        try:
            if ext == ".xlsx":
                workbook = load_workbook(project.input, read_only=True)
                sheets = list(workbook.sheetnames)
                workbook.close()
            if ext != ".json":
                header = _rows_for(project.input, {})
                columns = header[0][1] if header else []
            _, units = project.document()
            lost, _ = losses(project.input)
        except ReaderError as exc:
            raise UploadRejected(str(exc).replace(str(project.input), name)) from exc
        except Exception as exc:  # noqa: BLE001 - a damaged file, whatever the parser raised
            raise UploadRejected("This file could not be read.") from exc
        if not units:
            raise UploadRejected(
                "No rows to tag: a table needs a header row with a Description or Text column."
            )
        (folder / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return {
        "id": pid,
        "filename": name,
        "kind": ext[1:],
        "sheets": sheets,
        "columns": columns,
        "rows": len(units),
        "losses": lost,
        "warnings": warnings,
        "path": project.job_path,
    }


def load(project_id: str) -> Project:
    """This caller's project, or `ProjectNotFound`. Refuses any link that leaves the root."""
    owner = current_user()
    if not PROJECT_ID.fullmatch(project_id):
        raise ProjectNotFound(project_id)
    try:
        folder = _inside_root(f"{_owner_folder(owner)}/{project_id}", "project")
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        if meta["owner"] != owner or meta["ext"] not in EXTENSIONS:
            raise ProjectNotFound(project_id)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ProjectNotFound(project_id) from exc
    return Project(id=project_id, path=folder, meta=meta)


def erase_owner(owner: str) -> None:
    """Delete a profile's uploads (a new profile may take the same id)."""
    for meta in (tag_root() / owner).glob("*/project.json"):
        try:
            if json.loads(meta.read_text(encoding="utf-8"))["owner"] == owner:
                shutil.rmtree(meta.parent, ignore_errors=True)
        except (OSError, ValueError, KeyError, TypeError):
            continue


# --- the table ---------------------------------------------------------------------------


def _suites_in(ledger: Ledger) -> list[str]:
    """Suites the ledger has answers for, in the order the run wrote them."""
    return list(dict.fromkeys(record.suite for record in ledger.records()))


def _cell(record: TagRecord, ledger: Ledger, retrying: set[tuple[str, str]]) -> dict[str, Any]:
    key = (record.unit_key, record.suite)
    return {
        "verdict": record.verdict.value,
        "status": status_word(record),
        "tags": [{"id": tag.id, "label": tag.label} for tag in record.tags],
        "alternatives": [
            {"index": index, "id": alt.id, "label": alt.label}
            for index, alt in enumerate(record.alternatives, start=2)
        ],
        "covers": record.covers,
        "missing_skill": record.missing_skill,
        "base_fp": record.fingerprint,
        "changed_by_you": ledger.latest_review_for(*key) is not None,
        "retry_pending": key in retrying,
    }


def _rows(
    doc: Document, units: list[TagUnit], ledger: Ledger, suites: Sequence[str]
) -> list[dict[str, Any]]:
    source = doc.by_id()
    retrying = set(pending_retries(ledger))
    return [
        {
            "row_id": unit.row_id,
            "unit_key": unit.unit_key,
            "source_row": source[unit.row_id].source_row,
            "text": unit.text,
            "context": unit.context_path,
            "taxonomies": {
                suite: _cell(record, ledger, retrying)
                for suite in suites
                if (record := ledger.latest_for(unit.unit_key, suite)) is not None
            },
        }
        for unit in units
    ]


def _matches(row: dict[str, Any], verdict: str | None, q: str) -> bool:
    cells = row["taxonomies"].values()
    if verdict == "changed" and not any(cell["changed_by_you"] for cell in cells):
        return False
    if verdict in VERDICT_GROUPS and not any(
        cell["verdict"] in VERDICT_GROUPS[verdict] for cell in cells
    ):
        return False
    if not q:
        return True
    haystack = [row["row_id"], row["text"], *row["context"]]
    haystack += [tag["label"] for cell in cells for tag in cell["tags"]]
    return any(q.casefold() in value.casefold() for value in haystack)


def table(
    project: Project,
    *,
    offset: int = 0,
    limit: int = 100,
    suite: str | None = None,
    verdict: str | None = None,
    q: str = "",
) -> dict[str, Any]:
    """The rows of the table; `suite` narrows both the columns and the verdict filter."""
    doc, units = project.document()
    ledger = project.ledger()
    suites = _suites_in(ledger)
    shown = [name for name in suites if suite is None or name == suite]
    rows = [row for row in _rows(doc, units, ledger, shown) if _matches(row, verdict, q)]
    return {
        "id": project.id,
        "filename": project.meta["filename"],
        "suites": suites,
        "total": len(rows),
        "offset": offset,
        "limit": limit,
        "rows": rows[offset : offset + limit],
    }


# --- decisions and the rebuild -------------------------------------------------------------


def job_input(project: Project, ledger: Ledger | None = None) -> dict[str, Any] | None:
    """The `tag` input that rebuilds this project as it was run; None before any answer.

    Same taxonomies and the same model-or-not as the answers in the ledger: anything else
    would make the runner redo rows the user already looked at.
    """
    ledger = ledger or project.ledger()
    suites = _suites_in(ledger)
    if not suites:
        return None
    used_model = any(record.versions.model != "none" for record in ledger.records())
    return {"path": project.job_path, "no_llm": not used_model, "suites": suites}


def decide(
    project: Project, decisions: Sequence[AppDecision], *, registry: SuiteRegistry
) -> dict[str, Any]:
    """Apply the table's edits through the review loop's own `apply_decisions`."""
    doc, units = project.document()
    by_key = {unit.unit_key: unit for unit in units}
    ledger = project.ledger()
    made: list[ReviewDecision] = []
    for item in decisions:
        latest = ledger.latest_for(item.unit_key, item.suite)
        shown = [alt.id for alt in latest.alternatives] if latest else []
        unit = by_key.get(item.unit_key)
        made.append(
            ReviewDecision(
                **item.model_dump(exclude={"alt_ids"}),
                alt_ids=shown if item.alt_ids is None else item.alt_ids,
                row_id=unit.row_id if unit else "",
                source_sha=APP_SOURCE,
            )
        )

    searched = {d.suite for d in made if d.action == ReviewAction.USE_MY_TAG}
    before = len(ledger.reviews())
    with ExitStack() as stack:
        suites: dict[str, MeasuredSuite | None] = {}
        for name in searched & set(registry.available):
            try:
                bridge = None
                if name in BRIDGED_SUITES and ESCO in registry.available:
                    bridge = stack.enter_context(registry.open(ESCO)).suite
                runtime = stack.enter_context(registry.open(name))
                suites[name] = MeasuredSuite(with_esco_bridge(name, runtime.suite, bridge))
            except Exception:  # noqa: BLE001 - reported per row as "unavailable"
                suites[name] = None
        outcome = apply_decisions(
            made,
            ledger,
            search_by_suite=_search_by_suite(suites),
            lookup_by_suite=_lookup_by_suite(suites),
            run_id=str(uuid.uuid4()),
            max_retries=project.profile().max_retries,
        )

    done = {(str(r["unit_key"]), str(r["suite"])) for r in ledger.reviews()[before:]}
    asked = list(dict.fromkeys((d.unit_key, d.suite) for d in made))
    touched = {unit_key for unit_key, _ in asked}
    return {
        "applied": outcome.applied,
        "warnings": outcome.warnings,
        "unapplied": [{"unit_key": k, "suite": s} for k, s in asked if (k, s) not in done],
        "rows": _rows(doc, [u for u in units if u.unit_key in touched], ledger, _suites_in(ledger)),
    }


# --- downloads ----------------------------------------------------------------------------


def _file_name(project: Project, kind: str) -> tuple[Path, str]:
    """(fixed path on disk, name offered to the user). The client never sends a path."""
    ext = project.meta["ext"]
    stem = Path(project.meta["filename"]).stem or "tagging"
    out = project.path / "out"
    return {
        "original": (project.input, str(project.meta["filename"])),
        "tagged": (out / f"{project.doc_key}{TAGGED_SUFFIX}{ext}", f"{stem}-tagged{ext}"),
        "review": (out / f"{project.doc_key}-tagged.xlsx", f"{stem}-review.xlsx"),
        "gaps": (out / f"{project.doc_key}-gaps.csv", f"{stem}-gaps.csv"),
    }[kind]


def file_for(project: Project, kind: str) -> tuple[Path, str]:
    if kind not in FILE_KINDS or (kind == "tagged" and project.meta["ext"] == ".json"):
        raise ProjectNotFound(kind)
    path, name = _file_name(project, kind)
    try:
        resolved = _inside_root(path.relative_to(tag_root()).as_posix(), kind)
    except ValueError as exc:
        raise ProjectNotFound(kind) from exc
    if not resolved.is_file():
        raise ProjectNotFound(kind)
    return resolved, name


def files(project: Project) -> list[dict[str, Any]]:
    ledger = project.ledger()
    newest = max(
        (datetime.fromisoformat(str(r["ts"])) for r in ledger.reviews() if r.get("ts")),
        default=None,
    )
    lost, notes = losses(project.input)
    found: list[dict[str, Any]] = []
    for kind in FILE_KINDS:
        try:
            path, name = file_for(project, kind)
        except ProjectNotFound:
            continue
        stat = path.stat()
        written = datetime.fromtimestamp(stat.st_mtime, UTC)
        found.append(
            {
                "kind": kind,
                "filename": name,
                "size": stat.st_size,
                "time": written.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "stale": kind != "original" and newest is not None and written < newest,
                "notes": lost + notes if kind == "tagged" else [],
            }
        )
    return found
