"""Offline CI tests for the chat golden set and eval runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from talent_angels.evals.chat import (
    DEFAULT_GOLDEN_PATH,
    format_report_table,
    load_golden_cases,
    run_chat_eval,
    write_report,
)


def test_golden_file_validates_against_pydantic_model() -> None:
    cases = load_golden_cases(DEFAULT_GOLDEN_PATH)
    assert len(cases) >= 35
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))
    assert all("/search" in c.must_not_contain and "/skills" in c.must_not_contain for c in cases)


def test_stub_eval_runner_on_five_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate from local .env so CI never tries to read developer settings.
    monkeypatch.setattr("talent_angels.env.local_dotenv_candidates", lambda: ())
    cases = load_golden_cases(DEFAULT_GOLDEN_PATH)
    wanted = {"smalltalk_hi", "help_slash", "refuse_syllabus", "locate_chef", "discover_three"}
    sample = [c for c in cases if c.id in wanted]
    assert len(sample) == 5

    report = run_chat_eval(sample, live=False)
    assert report.mode == "stub"
    assert report.total == 5
    assert report.total_model_calls == 0
    assert report.total_failed_calls == 0
    assert all(r.level in (0, 1, 2, 3) for r in report.results)

    out_file = write_report(report, tmp_path / "chat-test.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["total"] == 5
    assert "Chat Eval (stub)" in format_report_table(report)
