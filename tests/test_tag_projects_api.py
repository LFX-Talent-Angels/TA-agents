"""The tag workbench API: upload → job → rows → decisions → files, and what it refuses.

Offline: a fake suite, `no_llm`, tmp `TA_AGENTS_HOME` / `TA_TAG_ROOT`. Job threads are joined.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from fastapi.testclient import TestClient
from openpyxl.chart import BarChart, Reference

from talent_angels.api.app import create_app
from talent_angels.engine import jobs
from talent_angels.tagging import projects
from tests.fakes.tagging_suite import FakeCandidate, FakeNode, FakeToolResult, table_registry

OCTET = {"content-type": "application/octet-stream"}
SAMPLE_ROWS = [
    ("1", "alpha formula row", 3),
    ("2", "beta row", 4),
    None,  # a blank sheet row: row ids and sheet rows drift apart from here
    ("3", "gamma row", 5),
    ("4", "nothing row", 6),
    ("5", "=HYPERLINK(1) own text", 7),
]


class Suite:
    """Two candidates per line; "nothing" lines find none."""

    name = "esco"

    @property
    def suite_schema(self) -> Any:
        from tests.test_tagging_run import _SCHEMA

        return _SCHEMA

    def search_nodes(self, text: str, kind: str | None = None) -> FakeToolResult:
        if "nothing" in text:
            return FakeToolResult(warnings=["not_found"])
        word = text.split()[0]
        return FakeToolResult(
            candidates=[
                FakeCandidate(
                    node=FakeNode(id=f"esco:skill:{word}-{n}", kind="Skill", label=label),
                    confidence=0.9,
                    method="hybrid_rrf",  # keeps this order
                )
                # A label a spreadsheet would run: it must stay text in our columns.
                for n, label in ((1, '=HYPERLINK("http://x","y")'), (2, f"{word} two"))
            ]
        )

    def get_neighbors(self, node_id: str, rel_types: list[str] | None = None) -> FakeToolResult:
        return FakeToolResult(warnings=["node_not_found"])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("TA_AGENTS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TA_TAG_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("TA_JOBS_ENABLED", "1")
    monkeypatch.setenv("TA_AUTH_MODE", "none")
    monkeypatch.delenv("TA_JOBS_ALLOW_MODEL", raising=False)
    yield tmp_path / "root"
    for job_id, event in list(jobs._events.items()):
        event.set()
        jobs._join(job_id)


@pytest.fixture
def client(root: Path) -> TestClient:
    app = create_app(registry=table_registry({"esco": Suite()}, default="esco"))  # type: ignore[dict-item]
    return TestClient(app, client=("127.0.0.1", 50000))


def _xlsx(chart: bool = True) -> bytes:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Outcomes"
    sheet.append(["ID", "Description", "Hours"])
    for row in SAMPLE_ROWS:
        sheet.append(list(row) if row else [])
    sheet["B7"].data_type = "s"  # the user's own "=..." text
    sheet["D2"] = "=C2*2"
    if chart:
        bars = BarChart()
        bars.add_data(Reference(sheet, min_col=3, min_row=1, max_row=7), titles_from_data=True)
        sheet.add_chart(bars, "H2")
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


def _upload(client: TestClient, data: bytes, name: str = "curriculum.xlsx", **headers: str) -> Any:
    return client.post(
        "/v1/tag/projects", params={"filename": name}, content=data, headers=OCTET | headers
    )


def _run(client: TestClient, path: str, headers: dict[str, str] | None = None) -> None:
    started = client.post(
        "/v1/jobs", json={"capability": "tag", "input": {"path": path}}, headers=headers or {}
    )
    assert started.status_code == 202, started.text
    jobs._join(started.json()["id"])


def _tagged(client: TestClient, data: bytes | None = None, name: str = "curriculum.xlsx") -> str:
    made = _upload(client, _xlsx() if data is None else data, name)
    assert made.status_code == 201, made.text
    _run(client, made.json()["path"])
    return str(made.json()["id"])


def _rows(client: TestClient, pid: str, **params: Any) -> dict[str, Any]:
    got = client.get(f"/v1/tag/projects/{pid}/rows", params=params)
    assert got.status_code == 200, got.text
    return dict(got.json())


def _cell(client: TestClient, pid: str, row_id: str) -> tuple[str, dict[str, Any]]:
    row = next(r for r in _rows(client, pid)["rows"] if r["row_id"] == row_id)
    return row["unit_key"], row["taxonomies"]["esco"]


def _decision(client: TestClient, pid: str, row_id: str, action: str, **extra: Any) -> dict:
    unit_key, cell = _cell(client, pid, row_id)
    base = {"unit_key": unit_key, "suite": "esco", "action": action, "base_fp": cell["base_fp"]}
    return base | extra


def _save(client: TestClient, pid: str, *decisions: dict) -> Any:
    got = client.post(f"/v1/tag/projects/{pid}/decisions", json={"decisions": list(decisions)})
    if got.status_code == 200 and got.json()["job"]:
        jobs._join(got.json()["job"]["id"])
    return got


def test_upload_rows_decisions_files(client: TestClient, root: Path) -> None:
    made = _upload(client, _xlsx()).json()
    assert made["kind"] == "xlsx" and made["rows"] == 5 and made["sheets"] == ["Outcomes"]
    assert made["columns"][:3] == ["ID", "Description", "Hours"]
    assert any("Charts are not copied" in loss for loss in made["losses"])
    assert made["path"] == f"shared/{made['id']}"
    pid = made["id"]

    empty = _rows(client, pid)  # before the job: the text is there, no tags yet
    assert empty["total"] == 5 and empty["rows"][0]["taxonomies"] == {}
    _run(client, made["path"])

    table = _rows(client, pid)
    assert table["suites"] == ["esco"]
    assert [r["source_row"] for r in table["rows"]] == [2, 3, 5, 6, 7]
    cell = table["rows"][0]["taxonomies"]["esco"]
    assert cell["verdict"] == "review" and cell["status"] == "Needs review"
    assert cell["alternatives"][0]["index"] == 2 and not cell["changed_by_you"]
    assert _rows(client, pid, verdict="gap")["total"] == 1
    assert _rows(client, pid, q="GAMMA")["total"] == 1
    assert _rows(client, pid, offset=4, limit=2)["rows"][0]["row_id"] == "5"
    assert _rows(client, pid, suite="onet")["rows"][0]["taxonomies"] == {}

    saved = _save(
        client,
        pid,
        _decision(client, pid, "1", "approve"),
        _decision(client, pid, "2", "use_alt", alt_index=2),
        _decision(client, pid, "3", "mark_gap"),
    )
    assert saved.status_code == 200, saved.text
    body = saved.json()
    assert body["applied"] == 3 and body["unapplied"] == [] and body["job"]["status"] == "running"
    assert [r["taxonomies"]["esco"]["status"] for r in body["rows"]] == [
        "Accepted by you",
        "Changed by you",
        "Gap (you)",
    ]
    done = jobs.job_status(body["job"]["id"])
    assert done.status == "done" and done.result and done.result.output
    assert done.result.output["warnings"] == []  # our own copy is not "a newer workbook"
    assert _rows(client, pid, verdict="changed")["total"] == 3

    listed = client.get(f"/v1/tag/projects/{pid}/files").json()
    assert [f["kind"] for f in listed["files"]] == ["original", "tagged", "review", "gaps"]
    assert not any(f["stale"] for f in listed["files"])
    assert any("Charts" in note for note in listed["files"][1]["notes"])
    assert listed["job_input"] == {"path": f"shared/{pid}", "no_llm": True, "suites": ["esco"]}

    for kind in ("original", "tagged", "review", "gaps"):
        got = client.get(f"/v1/tag/projects/{pid}/files/{kind}")
        assert got.status_code == 200
        assert got.headers["x-content-type-options"] == "nosniff"
        assert got.headers["content-disposition"].startswith("attachment")
    assert (
        client.get(f"/v1/tag/projects/{pid}/files/original").content
        == (root / "shared" / pid / "inputs" / "input.xlsx").read_bytes()
    )

    copy = client.get(f"/v1/tag/projects/{pid}/files/tagged").content
    sheet = openpyxl.load_workbook(io.BytesIO(copy))["Outcomes"]
    first = [c.value for c in sheet[1]].index("ESCO Tag") + 1
    assert sheet.cell(1, first).comment.text.startswith("Added by Talent Angels on ")
    status = {n: sheet.cell(n, first + 2).value for n in range(2, 8)}
    assert status == {
        2: "Accepted by you",
        3: "Changed by you",
        4: None,  # the blank row stays blank
        5: "Gap (you)",
        6: "Gap",
        7: "Needs review",
    }
    assert sheet["D2"].value == "=C2*2" and sheet["B7"].value == "=HYPERLINK(1) own text"
    hostile = sheet.cell(2, first)
    assert hostile.value.startswith("=HYPERLINK") and hostile.data_type == "s"

    # A later choice wins, and an earlier one can be made again.
    for action, status_after in (("mark_gap", "Gap (you)"), ("approve", "Gap (you)")):
        again = _save(client, pid, _decision(client, pid, "1", action))
        assert again.json()["applied"] == 1
        assert again.json()["rows"][0]["taxonomies"]["esco"]["status"] == status_after


def test_stale_base_fp_warns_and_applies_nothing(client: TestClient) -> None:
    pid = _tagged(client)
    stale = _decision(client, pid, "1", "approve") | {"base_fp": "f_000"}
    got = _save(client, pid, stale).json()
    assert got["applied"] == 0 and got["job"] is None
    assert "changed since" in got["warnings"][0]
    assert got["unapplied"] == [{"unit_key": stale["unit_key"], "suite": "esco"}]
    assert _cell(client, pid, "1")[1]["status"] == "Needs review"


def test_retry_needs_the_model_and_a_running_job_blocks_saves(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = _tagged(client)
    refused = _save(client, pid, _decision(client, pid, "1", "retry", hint="x"))
    assert refused.status_code == 422 and "TA_JOBS_ALLOW_MODEL" in refused.json()["detail"]
    monkeypatch.setattr("talent_angels.api.tag_projects.busy", lambda: True)
    held = _save(client, pid, _decision(client, pid, "1", "approve"))
    assert held.status_code == 409 and "Nothing was saved" in held.json()["detail"]
    assert not _cell(client, pid, "1")[1]["changed_by_you"]


def test_search_again_runs_in_the_rebuild(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = _tagged(client)
    monkeypatch.setenv("TA_JOBS_ALLOW_MODEL", "1")
    before = _cell(client, pid, "2")[1]["base_fp"]
    got = _save(client, pid, _decision(client, pid, "2", "retry", hint="delta"))
    assert got.json()["applied"] == 1
    assert got.json()["rows"][0]["taxonomies"]["esco"]["retry_pending"] is True
    after = _cell(client, pid, "2")[1]
    assert after["retry_pending"] is False and after["base_fp"] != before
    assert after["tags"][0]["id"].startswith("esco:skill:delta")


def test_a_model_run_is_never_rebuilt_without_the_model(client: TestClient, root: Path) -> None:
    pid = _tagged(client)
    ledger = root / "shared" / pid / ".ta-tag" / "ledger.jsonl"
    ledger.write_text(ledger.read_text().replace('"model":"none"', '"model":"some/model"'))
    got = _save(client, pid, _decision(client, pid, "1", "approve")).json()
    assert got["applied"] == 1 and got["job"] is None
    assert "not rebuilt" in got["warnings"][-1] and "TA_JOBS_ALLOW_MODEL" in got["warnings"][-1]
    listed = client.get(f"/v1/tag/projects/{pid}/files").json()
    assert listed["job_input"]["no_llm"] is False
    assert [f["stale"] for f in listed["files"]] == [False, True, True, True]


def test_gated_without_jobs_enabled(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    health = client.get("/v1/health").json()
    assert health["jobs_enabled"] is True and health["jobs_allow_model"] is False
    monkeypatch.delenv("TA_JOBS_ENABLED")
    assert client.get("/v1/health").json()["jobs_enabled"] is False
    assert _upload(client, _xlsx()).status_code == 403
    for url in ("rows", "files", "files/original"):
        assert client.get(f"/v1/tag/projects/abcdefabcdef/{url}").status_code == 403
    body = {"decisions": [{"unit_key": "k", "suite": "esco", "action": "approve", "base_fp": "f"}]}
    assert client.post("/v1/tag/projects/abcdefabcdef/decisions", json=body).status_code == 403


def test_traversal_and_kind_allowlist(client: TestClient, root: Path, tmp_path: Path) -> None:
    for name in ("../../evil.xlsx", "/etc/evil.xlsx", "..\\..\\evil.xlsx"):
        made = _upload(client, _xlsx(), name)
        assert made.status_code == 201 and made.json()["filename"] == "evil.xlsx"
        assert (root / "shared" / made.json()["id"] / "inputs" / "input.xlsx").is_file()
    assert not list(tmp_path.rglob("evil.xlsx"))

    pid = _tagged(client)
    for bad in ("..", "%2e%2e", "%2e%2e%2fshared", "%2Fetc%2Fpasswd", "ABCDEFABCDEF"):
        assert client.get(f"/v1/tag/projects/{bad}/files/original").status_code in (404, 422)
        assert client.get(f"/v1/tag/projects/{bad}/rows").status_code in (404, 422)
    for kind in ("project.json", "..", "%2e%2e%2fproject.json", "ledger"):
        assert client.get(f"/v1/tag/projects/{pid}/files/{kind}").status_code in (404, 422)

    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    gaps = root / "shared" / pid / "out" / "input-gaps.csv"
    gaps.unlink()
    gaps.symlink_to(secret)
    got = client.get(f"/v1/tag/projects/{pid}/files/gaps")
    assert got.status_code == 404 and b"secret" not in got.content

    outside = tmp_path / "outside"
    (outside / "inputs").mkdir(parents=True)
    (outside / "project.json").write_text(json.dumps({"owner": None, "ext": ".csv"}))
    (root / "shared" / "linkedoutxxx").symlink_to(outside)
    assert client.get("/v1/tag/projects/linkedoutxxx/files/original").status_code == 404


def _zip(entries: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return out.getvalue()


_OOXML = {"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<x/>"}


@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("big.csv", b"x" * (projects.MAX_BYTES + 1), 413),
        ("renamed.xlsx", _zip(_OOXML | {"xl/vbaProject.bin": b"macro"}), 422),
        ("macro.xlsm", _zip(_OOXML), 415),
        ("bomb.xlsx", _zip(_OOXML | {"xl/big.xml": b"0" * (101 * 1024 * 1024)}), 413),
        ("many.xlsx", _zip(_OOXML | {f"x/{n}": b"" for n in range(2001)}), 413),
        ("notzip.xlsx", b"hello", 422),
        ("hollow.xlsx", _zip(_OOXML), 422),
        ("binary.csv", b"Description\n\x81\x8d\x8f\n", 422),
        ("nul.csv", b"Description\n\x00\n", 422),
        ("broken.json", b"{", 422),
        ("other.json", b'{"a": 1}', 422),
        ("long.csv", b"Description\n" + b"a\n" * 50_001, 413),
        ("nocolumn.csv", b"Name,Hours\nx,1\n", 422),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_refused_uploads_leave_nothing(
    client: TestClient, root: Path, name: str, data: bytes, status: int
) -> None:
    got = _upload(client, data, name)
    assert got.status_code == status, got.text
    assert str(root) not in got.text
    assert not list(root.glob("*/*"))


def test_a_simple_content_type_is_refused(client: TestClient) -> None:
    got = client.post(
        "/v1/tag/projects?filename=a.csv",
        content=b"Description\nx\n",
        headers={"content-type": "text/plain"},
    )
    assert got.status_code == 415


def test_csv_copy_keeps_delimiter_encoding_and_guards_formulas(client: TestClient) -> None:
    data = "ID;Description\r\n1;alpha café row\r\n\r\n2;=nothing row\r\n".encode("cp1252")
    made = _upload(client, data, "plan été.csv")
    assert "Windows-1252" in made.json()["warnings"][0]
    pid = made.json()["id"]
    _run(client, made.json()["path"])
    got = client.get(f"/v1/tag/projects/{pid}/files/tagged")
    assert "filename*=utf-8''plan%20%C3%A9t%C3%A9-tagged.csv" in got.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(got.content.decode("cp1252"), newline=""), delimiter=";"))
    assert b"\r\n" in got.content
    assert rows[0] == ["ID", "Description", "ESCO Tag", "ESCO Tag id", "ESCO Status"]
    assert rows[1][1] == "alpha café row" and rows[1][2].startswith("'=HYPERLINK")
    assert rows[2] == [] and rows[3][1] == "=nothing row" and rows[3][4] == "Gap"
    gaps = client.get(f"/v1/tag/projects/{pid}/files/gaps").content.decode("utf-8-sig")
    assert "'=nothing row" in gaps  # our own CSVs never hand a spreadsheet a formula


def test_json_upload_has_no_tagged_copy(client: TestClient) -> None:
    from tests.test_tagging_run import FIXTURE

    made = _upload(client, FIXTURE.read_bytes(), "standard.json")
    assert made.status_code == 201, made.text
    pid = made.json()["id"]
    _run(client, made.json()["path"])
    kinds = [f["kind"] for f in client.get(f"/v1/tag/projects/{pid}/files").json()["files"]]
    assert kinds == ["original", "review", "gaps"]
    assert client.get(f"/v1/tag/projects/{pid}/files/tagged").status_code == 404


def test_another_profiles_project_is_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.setenv("TA_AUTH_MODE", "local")
    ann = {"X-TA-User": client.post("/v1/profiles", json={"display_name": "Ann"}).json()["id"]}
    bob = {"X-TA-User": client.post("/v1/profiles", json={"display_name": "Bob"}).json()["id"]}
    made = _upload(client, _xlsx(), **ann)
    pid, path = made.json()["id"], made.json()["path"]
    assert path == f"ann/{pid}"
    _run(client, path, ann)

    assert client.get(f"/v1/tag/projects/{pid}/rows", headers=ann).status_code == 200
    for url in ("rows", "files", "files/original"):
        assert client.get(f"/v1/tag/projects/{pid}/{url}", headers=bob).status_code == 404
    body = {"decisions": [{"unit_key": "k", "suite": "esco", "action": "approve", "base_fp": "f"}]}
    got = client.post(f"/v1/tag/projects/{pid}/decisions", json=body, headers=bob)
    assert got.status_code == 404
    theirs = client.post(
        "/v1/jobs", json={"capability": "tag", "input": {"path": path}}, headers=bob
    )
    assert theirs.status_code == 422

    # Erasing a profile erases its uploads: the id can be taken again.
    gone = client.request("DELETE", "/v1/profiles/ann", json={"confirm": "ann"}, headers=ann)
    assert gone.status_code == 200 and not (root / "ann" / pid).exists()


def test_the_sample_workbook_reads() -> None:
    from talent_angels.tagging.readers import read_document

    sample = Path(__file__).resolve().parents[2] / "docs/plans/samples/sample-curriculum.xlsx"
    if not sample.is_file():
        pytest.skip("the workspace sample is not checked out next to this repo")
    rows = read_document(sample).rows[1:]
    assert [r.row_id for r in rows] == [str(n) for n in range(1, 9)]
    assert [r.source_row for r in rows] == [2, 3, 4, 6, 7, 8, 9, 10]
