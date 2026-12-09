"""Discovery map input: a messy list of roles, tasks and skills read from .txt/.csv/.xlsx/.json.

Canonical on the way in: items are de-duplicated case-insensitively and sorted, so the
order of the rows in the file never reaches the output.
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ITEMS = 100
MAX_LIST_BYTES = 10 * 1024 * 1024
ITEM_KINDS = ("role", "occupation", "task", "skill")  # recorded, never used to filter
SUPPORTED_SUFFIXES = (".txt", ".csv", ".xlsx", ".xlsm", ".json")
# A one-column file often has a heading; it is not one of the items.
_ONE_COLUMN_HEADINGS = frozenset(
    {
        "description",
        "text",
        "items",
        "skill",
        "skills",
        "name",
        "names",
        "title",
        "titles",
        "learning outcome",
        "learning outcomes",
    }
)


@dataclass(frozen=True)
class Item:
    text: str
    kind: str | None = None  # the user's own label; suites name kinds differently
    related_to: tuple[str, ...] = ()  # the user's guesses: "this goes with those"

    @property
    def key(self) -> str:
        return self.text.casefold()


def _split(value: object) -> list[str]:
    parts = value if isinstance(value, list | tuple) else str(value or "").split(";")
    return [p for part in parts if (p := str(part).strip())]


def build_items(rows: Iterable[Mapping[str, Any]]) -> tuple[list[Item], list[str]]:
    """Rows of {item, kind?, related_to?} -> sorted unique items, and notes on drops."""
    notes: list[str] = []
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        text = str(row.get("item") or "").strip()
        if not text:
            notes.append("blank item skipped")
            continue
        groups.setdefault(text.casefold(), []).append({**row, "item": text})
    items: list[Item] = []
    for key, group in groups.items():
        group.sort(key=lambda r: r["item"])  # the spelling kept must not depend on row order
        if len(group) > 1:
            notes.append(f"duplicate dropped: {', '.join(r['item'] for r in group[1:])} = {key}")
        kinds = [k for r in group if (k := str(r.get("kind") or "").strip().casefold())]
        if kinds and kinds[0] not in ITEM_KINDS:
            notes.append(f"unknown kind {kinds[0]!r} for {group[0]['item']!r} ignored")
            kinds = []
        guesses = {
            g.casefold(): g
            for r in group
            for g in _split(r.get("related_to"))
            if g.casefold() != key
        }
        items.append(Item(group[0]["item"], kinds[0] if kinds else None, tuple(guesses.values())))
    if len(items) > MAX_ITEMS:
        raise ValueError(f"at most {MAX_ITEMS} items, got {len(items)}")
    items.sort(key=lambda i: i.key)
    return [
        Item(i.text, i.kind, tuple(sorted(i.related_to, key=lambda g: (g.casefold(), g))))
        for i in items
    ], sorted(notes)


def _table_rows(table: Sequence[Sequence[object]]) -> list[dict[str, Any]]:
    """`item` column by header, else the first column (and then every row is data)."""
    cells = [["" if c is None else str(c).strip() for c in row] for row in table]
    if not cells:
        return []
    head = [c.casefold() for c in cells[0]]
    if "item" not in head:
        if head and head[0] in _ONE_COLUMN_HEADINGS and not any(head[1:]):
            cells = cells[1:]
        return [{"item": row[0] if row else ""} for row in cells]
    col = {name: head.index(name) for name in ("item", "kind", "related_to") if name in head}
    return [{name: row[i] if i < len(row) else "" for name, i in col.items()} for row in cells[1:]]


def _decode_bytes(data: bytes, *, allow_cp1252: bool = False) -> str:
    if b"\x00" in data:
        raise ValueError("This file is not plain text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        if allow_cp1252:
            return data.decode("cp1252")
        raise ValueError("This file is not valid UTF-8.") from exc


def _csv_table(text: str) -> list[list[str]]:
    first = next((line for line in text.splitlines() if line.strip()), "")
    # Excel in semicolon locales writes `item;kind;related_to`, and some exports use tabs.
    delim = next((d for d in (";", "\t") if d in first and "," not in first), ",")
    return list(csv.reader(io.StringIO(text, newline=""), delimiter=delim))


def _xlsx_table(data: bytes) -> list[tuple[object, ...]]:
    from openpyxl import load_workbook

    try:
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except (zipfile.BadZipFile, OSError, ValueError, KeyError) as exc:
        raise ValueError("This Excel workbook could not be read.") from exc
    try:
        if not book.worksheets:
            return []
        return list(book.worksheets[0].iter_rows(values_only=True))
    finally:
        book.close()


def _json_value(data: bytes) -> Any:
    text = _decode_bytes(data)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"This JSON file could not be read: {exc.msg}.") from exc


def _rows_from_bytes(suffix: str, data: bytes) -> list[dict[str, Any]]:
    if suffix == ".txt":
        return [{"item": line} for line in _decode_bytes(data, allow_cp1252=True).splitlines()]
    if suffix == ".csv":
        return _table_rows(_csv_table(_decode_bytes(data, allow_cp1252=True)))
    if suffix in (".xlsx", ".xlsm"):
        return _table_rows(_xlsx_table(data))
    if suffix == ".json":
        parsed = _json_value(data)
        if not isinstance(parsed, list) or not all(isinstance(d, str | dict) for d in parsed):
            raise ValueError("a .json input must be a list of strings or of objects")
        return [
            {"item": d}
            if isinstance(d, str)
            else {str(k).strip().casefold(): v for k, v in d.items()}
            for d in parsed
        ]
    raise ValueError(f"unsupported input {suffix!r}; use .txt, .csv, .xlsx or .json")


def read_items_bytes(filename: str, data: bytes) -> tuple[list[Item], list[str]]:
    """Read discovery items directly from uploaded bytes using the shared list parser."""
    if len(data) > MAX_LIST_BYTES:
        raise ValueError("The file is larger than 10 MB.")
    suffix = Path(filename).suffix.casefold()
    return build_items(_rows_from_bytes(suffix, data))


def _taggable(suffix: str, data: bytes) -> bool:
    """Whether one of the tagging readers claims this file (they read paths, so write it out)."""
    from talent_angels.tagging.readers import READERS

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"input{suffix}"
        path.write_bytes(data)
        return any(reader.can_read(path) for reader in READERS)


def _table_attachment(name: str, rows: int) -> dict[str, Any]:
    return {
        "filename": name,
        "kind": "table",
        "rows": rows,
        "has_related_to": False,
        "items": [],
        "notes": [],
    }


def inspect_attachment(filename: str, data: bytes) -> dict[str, Any]:
    """What an attached file is: a `list` to map (with its items) or a `table` to tag.

    A file is a list when it has an `item` column, one column, or (JSON) is an array of
    strings or `{item, …}` objects. Anything else is a table only if a tagging reader
    claims it; otherwise it is refused with what to fix, never half-read as a list.
    """
    if len(data) > MAX_LIST_BYTES:
        raise ValueError("The file is larger than 10 MB.")
    name = Path(filename).name
    suffix = Path(name).suffix.casefold()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError("Upload a .txt, .csv, .xlsx or .json file.")

    if suffix in (".csv", ".xlsx", ".xlsm"):
        table = (
            _csv_table(_decode_bytes(data, allow_cp1252=True))
            if suffix == ".csv"
            else _xlsx_table(data)
        )
        rows = [["" if c is None else str(c).strip() for c in r] for r in table]
        rows = [r for r in rows if any(r)]
        if not rows:
            raise ValueError("There is nothing in this file.")
        columns = {i for r in rows for i, cell in enumerate(r) if cell}
        if "item" not in [c.casefold() for c in rows[0]] and len(columns) > 1:
            if len(rows) > 1 and _taggable(suffix, data):
                return _table_attachment(name, len(rows) - 1)
            raise ValueError(
                "This table has several columns. Name one 'item' to map it, "
                "or 'description' to tag it."
            )
    elif suffix == ".json":
        parsed = _json_value(data)
        if _taggable(suffix, data):
            return _table_attachment(name, len(parsed) if isinstance(parsed, list) else 1)
        if not isinstance(parsed, list) or not all(
            isinstance(d, str) or (isinstance(d, dict) and "item" in {str(k).casefold() for k in d})
            for d in parsed
        ):
            raise ValueError('A .json list must hold strings or objects with an "item" key.')

    items, notes = read_items_bytes(name, data)
    if not items:
        raise ValueError("There is nothing in this file.")
    return {
        "filename": name,
        "kind": "list",
        "rows": len(items),
        "has_related_to": any(i.related_to for i in items),
        "items": [
            {"item": i.text, "kind": i.kind, "related_to": list(i.related_to)} for i in items
        ],
        "notes": notes,
    }


def read_items(path: str | Path) -> tuple[list[Item], list[str]]:
    path = Path(path)
    return read_items_bytes(path.name, path.read_bytes())


__all__ = [
    "ITEM_KINDS",
    "MAX_ITEMS",
    "MAX_LIST_BYTES",
    "SUPPORTED_SUFFIXES",
    "Item",
    "build_items",
    "inspect_attachment",
    "read_items",
    "read_items_bytes",
]
