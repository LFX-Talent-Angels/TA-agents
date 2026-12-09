"""Run the chat golden evaluation suite against POST /v1/chat."""

from __future__ import annotations

import argparse
from pathlib import Path

from talent_angels.evals.chat import (
    DEFAULT_GOLDEN_PATH,
    format_report_table,
    load_golden_cases,
    run_chat_eval,
    write_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Talent Angels chat golden evals.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stub", action="store_true", help="Run offline with StubLLMClient (CI).")
    mode.add_argument("--live", action="store_true", help="Run against the configured .env LLM.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--out", type=Path, default=None, help="Explicit JSON output path.")
    args = parser.parse_args(argv)

    cases = load_golden_cases(args.golden)
    if args.limit is not None:
        cases = cases[: max(0, args.limit)]

    report = run_chat_eval(cases, live=bool(args.live))
    written = write_report(report, args.out)
    print(format_report_table(report))
    print(f"\nReport written to {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
