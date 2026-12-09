"""The client's own file with tag columns added to the right: `out/<doc>-with-tags.<ext>`.

Only `.xlsx` and `.csv` tables: a JSON export's structure is free-form. The user's own cells are
left as they are; ours go through the same formula safety as the review workbook.

openpyxl does not round-trip everything (`projects.losses` says what a given file would lose), so
the upload itself is always offered unchanged next to this copy.
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from talent_angels.tagging.models import Document, TagRecord, TagUnit, Verdict
from talent_angels.tagging.readers.table import (
    _rows_for,
    _table_overrides,
    csv_records,
    decode_csv,
    pick_sheet,
)
from talent_angels.tagging.writers.csv import csv_safe
from talent_angels.tagging.writers.xlsx import _write_cell, display_name

TAGGED_SUFFIX = "-with-tags"
_FILL = PatternFill("solid", fgColor="DDEBF7")
_STATUS = {
    Verdict.ACCEPTED: "Accepted",
    Verdict.REVIEW: "Needs review",
    Verdict.ADJACENT: "Partial",
    Verdict.GAP: "Gap",
    Verdict.HUMAN_GAP: "Gap (you)",
    Verdict.ERROR: "Needs review",
    Verdict.UNAVAILABLE: "Needs review",
}


def status_word(record: TagRecord) -> str:
    if record.verdict == Verdict.HUMAN_ACCEPTED:
        return "Accepted by you" if record.reason_code == "human_approved" else "Changed by you"
    return _STATUS.get(record.verdict, "")


def _columns(
    doc: Document,
    units: list[TagUnit],
    results: dict[tuple[str, str], TagRecord],
    suites: list[str],
) -> tuple[list[str], dict[int, list[str]]]:
    """(headers, {source row -> values}): Tag, Tag id and Status per taxonomy."""
    headers = [
        f"{display_name(suite)} {name}" for suite in suites for name in ("Tag", "Tag id", "Status")
    ]
    rows_by_id = doc.by_id()
    values: dict[int, list[str]] = {}
    for unit in units:
        source_row = rows_by_id[unit.row_id].source_row
        if source_row is None:
            continue
        out: list[str] = []
        for suite in suites:
            record = results.get((unit.unit_key, suite))
            if record is None:
                out += ["", "", ""]
                continue
            out += [
                "; ".join(tag.label for tag in record.tags),
                "; ".join(tag.id for tag in record.tags),
                status_word(record),
            ]
        values[source_row] = out
    return headers, values


def _write_xlsx(
    source: Path, target: Path, headers: list[str], values: dict[int, list[str]], header_row: int
) -> None:
    # Not read_only/data_only: formulas, styles, merges and validation must survive the save.
    workbook = load_workbook(source)
    sheet = pick_sheet(workbook, _table_overrides(source))
    first = sheet.max_column + 1
    note = f"Added by Talent Angels on {datetime.now(UTC):%Y-%m-%d}"
    for offset, header in enumerate(headers):
        cell = sheet.cell(row=header_row, column=first + offset)
        _write_cell(cell, header)
        cell.fill = _FILL
        cell.font = Font(bold=True)
        cell.comment = Comment(note, "Talent Angels")
        sheet.column_dimensions[get_column_letter(first + offset)].width = 24
    for row, row_values in values.items():
        for offset, value in enumerate(row_values):
            cell = sheet.cell(row=row, column=first + offset)
            _write_cell(cell, value)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    workbook.save(target)


def _write_csv(
    source: Path, target: Path, headers: list[str], values: dict[int, list[str]], header_row: int
) -> None:
    data = source.read_bytes()
    text, encoding = decode_csv(data)
    records, delimiter = csv_records(text)
    width = max(len(record) for record in records)
    out = io.StringIO(newline="")
    writer = csv.writer(
        out, delimiter=delimiter, lineterminator="\r\n" if b"\r\n" in data else "\n"
    )
    for number, record in enumerate(records, 1):
        if number == header_row:
            added = headers
        else:
            added = values.get(number, [])
        if added:
            record = record + [""] * (width - len(record)) + [csv_safe(v) for v in added]
        writer.writerow(record)
    # A tag label outside cp1252 becomes "?" rather than failing the whole copy.
    target.write_bytes(out.getvalue().encode(encoding, errors="replace"))


def write_tagged_original(
    source: Path,
    target: Path,
    doc: Document,
    units: list[TagUnit],
    results: dict[tuple[str, str], TagRecord],
    suites: list[str],
) -> None:
    """Write the copy atomically: a failure leaves no half file behind."""
    headers, values = _columns(doc, units, results, suites)
    overrides = _table_overrides(source)
    header_row = (_rows_for(source, overrides) or [(1, [])])[0][0]  # the first non-empty row
    write = _write_xlsx if source.suffix.lower() == ".xlsx" else _write_csv
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tagged-", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(source, tmp, headers, values, header_row)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
