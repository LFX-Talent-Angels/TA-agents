"""Discovery map input readers and the `ta-agent discover` command, offline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from talent_angels.cli import main
from talent_angels.skills.connect.discover_io import (
    inspect_attachment,
    read_items,
    read_items_bytes,
)
from tests.test_discover import _registry

ROWS = "item,kind,related_to\nPython,skill,machine learning; SQL\nweb developer,Role,Python\n"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_txt_is_one_item_per_line_blank_and_duplicates_dropped_with_notes(tmp_path: Path) -> None:
    items, notes = read_items(_write(tmp_path, "a.txt", "Python\n\nSQL\npython\n  \nsql\n"))
    assert [i.text for i in items] == ["Python", "SQL"]  # the kept spelling is the first sorted
    assert notes == [
        "blank item skipped",
        "blank item skipped",
        "duplicate dropped: python = python",
        "duplicate dropped: sql = sql",
    ]


def test_csv_reads_the_item_kind_and_related_to_columns(tmp_path: Path) -> None:
    items, notes = read_items(_write(tmp_path, "a.csv", ROWS))
    assert [(i.text, i.kind, i.related_to) for i in items] == [
        ("Python", "skill", ("machine learning", "SQL")),
        ("web developer", "role", ("Python",)),
    ]
    assert notes == []


def test_csv_without_an_item_column_uses_the_first_column_and_every_row(tmp_path: Path) -> None:
    items, _ = read_items(_write(tmp_path, "a.csv", "Skills,Notes\nPython,x\nSQL,y\n"))
    assert [i.text for i in items] == ["Python", "Skills", "SQL"]


def test_xlsx_json_and_unknown_kinds(tmp_path: Path) -> None:
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.append(["Notes", "ITEM", "Kind"])
    sheet.append(["n", "Python", "skill"])
    sheet.append(["n", "Linux", "gadget"])
    book.save(tmp_path / "a.xlsx")
    items, notes = read_items(tmp_path / "a.xlsx")
    assert [(i.text, i.kind) for i in items] == [("Linux", None), ("Python", "skill")]
    assert notes == ["unknown kind 'gadget' for 'Linux' ignored"]

    data = ["SQL", {"item": "Python", "kind": "skill", "related_to": ["SQL", "Linux"]}]
    items, _ = read_items(_write(tmp_path, "a.json", json.dumps(data)))
    assert [(i.text, i.related_to) for i in items] == [("Python", ("Linux", "SQL")), ("SQL", ())]


def test_bad_inputs_are_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported"):
        read_items(_write(tmp_path, "a.doc", "x"))
    with pytest.raises(ValueError, match="list"):
        read_items(_write(tmp_path, "a.json", '{"item": "x"}'))
    with pytest.raises(ValueError, match="at most 100"):
        read_items(_write(tmp_path, "big.txt", "\n".join(f"item {n}" for n in range(101))))


def _cli(tmp_path: Path, *extra: str) -> int:
    source = _write(
        tmp_path, "list.csv", "item,related_to\nweb developer,JavaScript\nJavaScript,\nteamwork,\n"
    )
    return main(["discover", str(source), "--depth", "1", *extra], registry=_registry())


def test_discover_writes_three_files_and_prints_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli(tmp_path, "--out", str(tmp_path / "out")) == 0
    out = capsys.readouterr().out
    assert "3 items: 3 found" in out and "1 confirmed" in out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "discovery.html", "discovery.json", "discovery.xlsx",
    ]  # fmt: skip
    data = json.loads((tmp_path / "out" / "discovery.json").read_text(encoding="utf-8"))
    assert data["policy"] == "discover-v1" and data["orphans"][0]["item"] == "teamwork"


def test_the_default_output_folder_is_next_to_the_input(tmp_path: Path) -> None:
    assert _cli(tmp_path) == 0
    assert (tmp_path / "discovery.json").exists()


def test_nodes_rerun_is_byte_identical_and_survives_a_hand_edit(tmp_path: Path) -> None:
    assert _cli(tmp_path, "--out", str(tmp_path / "one")) == 0
    first = (tmp_path / "one" / "discovery.json").read_bytes()
    nodes = tmp_path / "one" / "discovery.json"
    assert _cli(tmp_path, "--out", str(tmp_path / "two"), "--nodes", str(nodes)) == 0
    assert (tmp_path / "two" / "discovery.json").read_bytes() == first
    # A bare list of entries works too, and a non-list is refused.
    bare = _write(tmp_path, "bare.json", json.dumps(json.loads(first)["resolved"]))
    assert _cli(tmp_path, "--out", str(tmp_path / "three"), "--nodes", str(bare)) == 0
    assert (tmp_path / "three" / "discovery.json").read_bytes() == first
    assert _cli(tmp_path, "--nodes", str(_write(tmp_path, "bad.json", '{"x": 1}'))) == 2


def test_input_errors_exit_two_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["discover", str(tmp_path / "missing.csv")], registry=_registry())
    assert code == 2 and "discover:" in capsys.readouterr().err
    assert _cli(tmp_path, "--suites", "nope") == 2


def test_ta_agent_routes_discover_to_the_cli(tmp_path: Path) -> None:
    from talent_angels.tui.app import main as tui_main

    source = _write(tmp_path, "list.txt", "web developer\nJavaScript\n")
    assert tui_main(["discover", str(source), "--depth", "1"], registry=_registry()) == 0
    assert (tmp_path / "discovery.json").exists()


def test_bom_utf8_cp1252_and_blank_lines_via_bytes() -> None:
    txt_bom = "\ufeffPython\n\nSQL\n  \n".encode("utf-8")
    items, notes = read_items_bytes("skills.txt", txt_bom)
    assert [i.text for i in items] == ["Python", "SQL"]
    assert notes == ["blank item skipped", "blank item skipped"]

    csv_bom = "\ufeffITEM,Kind,Related_To\n\nAnálisis de datos,skill,Python; SQL\n".encode("utf-8")
    items, notes = read_items_bytes("skills.csv", csv_bom)
    assert [(i.text, i.kind, i.related_to) for i in items] == [
        ("Análisis de datos", "skill", ("Python", "SQL"))
    ]
    assert notes == ["blank item skipped"]

    csv_cp1252 = "Diseño UX\n\nPython\n".encode("cp1252")
    items, notes = read_items_bytes("single.csv", csv_cp1252)
    assert [i.text for i in items] == ["Diseño UX", "Python"]
    assert notes == ["blank item skipped"]

    with pytest.raises(ValueError, match="at most 100"):
        read_items_bytes("big.csv", ("\n".join(f"item {n}" for n in range(101))).encode("utf-8"))


def test_parse_endpoint_handles_two_col_csv_json_xlsx_and_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient
    from openpyxl import Workbook

    from talent_angels.api.app import create_app

    monkeypatch.setenv("LLM_PROVIDER", "stub")
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    app = create_app(registry=_registry())
    client = TestClient(app)

    headers = {"content-type": "application/octet-stream"}

    # 2-column CSV with related_to is classified as a list and never hits tagging readers.
    csv_res = client.post(
        "/v1/capabilities/discover/parse?filename=market.csv",
        headers=headers,
        content=b"item,related_to\nPython,SQL\nSQL,\n",
    )
    assert csv_res.status_code == 200
    assert csv_res.json()["kind"] == "list"
    assert csv_res.json()["rows"] == 2
    assert csv_res.json()["has_related_to"] is True

    # JSON string/object list also returns list without hitting tagging readers.
    json_res = client.post(
        "/v1/capabilities/discover/parse?filename=list.json",
        headers=headers,
        content=json.dumps(["SQL", {"Item": "Python", "Related_To": "SQL"}]).encode("utf-8"),
    )
    assert json_res.status_code == 200
    assert json_res.json()["kind"] == "list"
    assert json_res.json()["has_related_to"] is True

    # XLSX first sheet with header.
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["ITEM", "Kind"])
    sheet.append(["Python", "skill"])
    xlsx_path = tmp_path / "list.xlsx"
    book.save(xlsx_path)
    xlsx_res = client.post(
        "/v1/capabilities/discover/parse?filename=list.xlsx",
        headers=headers,
        content=xlsx_path.read_bytes(),
    )
    assert xlsx_res.status_code == 200
    assert xlsx_res.json()["kind"] == "list"
    assert xlsx_res.json()["rows"] == 1

    # Tagging table is recognized as table without parsing as a <=100 item list.
    table_res = client.post(
        "/v1/capabilities/discover/parse?filename=syllabus.csv",
        headers=headers,
        content=b"Description,Parent,Type\nWrite SQL queries,root,skill\n",
    )
    assert table_res.status_code == 200
    assert table_res.json()["kind"] == "table"
    assert table_res.json()["rows"] == 1

    # Limit message (> 100 items) is returned as 422.
    big = "\n".join(f"item {n}" for n in range(101)).encode("utf-8")
    big_res = client.post(
        "/v1/capabilities/discover/parse?filename=big.txt",
        headers=headers,
        content=big,
    )
    assert big_res.status_code == 422
    assert "at most 100" in big_res.json()["detail"]

    assert inspect_attachment("a.txt", b"Python\nSQL\n")["kind"] == "list"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("courses.csv", b"ID,Course,Competency\n1,Databases,Design schemas\n"),
        ("x.json", b'{"rows": 3}'),
        ("y.json", b'[{"description": "no item key"}]'),
    ],
)
def test_a_file_that_is_neither_list_nor_table_is_refused(name: str, data: bytes) -> None:
    with pytest.raises(ValueError, match="item"):
        inspect_attachment(name, data)


def test_semicolon_table_headings_and_graph_json() -> None:
    table = inspect_attachment("t.csv", "ID;Descripción\n1;Diseñar esquemas\n".encode())
    assert (table["kind"], table["rows"]) == ("table", 1)

    one = inspect_attachment("s.csv", b"Skills\nPython\nSQL\n")
    assert [i["item"] for i in one["items"]] == ["Python", "SQL"]

    edge = {
        "n": {"properties": {"name": "A"}},
        "r": {"type": "IS_PART_OF"},
        "m": {"properties": {"name": "B"}},
    }
    assert inspect_attachment("g.json", json.dumps([edge]).encode())["kind"] == "table"


def test_export_endpoint_gives_the_workbook_with_formulas_kept_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from io import BytesIO

    from fastapi.testclient import TestClient
    from openpyxl import load_workbook

    from talent_angels.api.app import create_app

    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    client = TestClient(create_app(registry=_registry()))
    res = client.post(
        "/v1/capabilities/discover/export",
        json={"items": [{"item": "=1+1", "related_to": ["Python"]}, {"item": "Python"}]},
    )
    assert res.status_code == 200
    book = load_workbook(BytesIO(res.content))
    assert {"Items", "Links", "Connectors", "Clusters", "Guesses", "Gaps"} <= set(book.sheetnames)
    cells = [c for row in book["Items"].iter_rows() for c in row if c.value == "=1+1"]
    assert cells and all(c.data_type == "s" for c in cells)
