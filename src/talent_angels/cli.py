"""Headless CLI — same turn logic as the API, no server required.

python -m talent_angels.cli query "software developer"
python -m talent_angels.cli locate "software developer" --kind occupation
python -m talent_angels.cli map "Python" --suite esco --depth 2 --breadth 4 [--html map.html]
python -m talent_angels.cli discover items.csv --depth 2 --breadth 4
python -m talent_angels.cli roadmap "data analyst" "data scientist"
python -m talent_angels.cli successors "Python (computer programming)" --depth 2
python -m talent_angels.cli capabilities [--json]
python -m talent_angels.cli run roadmap '{"from": "data analyst", "to": "data scientist"}'
python -m talent_angels.cli bench
python -m talent_angels.cli report --last 20
python -m talent_angels.cli quality
python -m talent_angels.cli recall-rebuild
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from talent_angels.assistant import ResultCache, run_turn
from talent_angels.assistant.intent import CAPABILITY_CONNECT
from talent_angels.env import load_local_dotenv
from talent_angels.evals import LocateMetrics
from talent_angels.evals.quality import (
    ObservedTurn,
    filter_cases,
    load_quality_suite,
    quality_suite_path,
    score_case,
    summarize,
    write_quality_report,
)
from talent_angels.llm.factory import get_answer_mode, get_llm_client
from talent_angels.query_details import write_query_details
from talent_angels.report.pages import map_page, predecessors_page, roadmap_page, successors_page
from talent_angels.runlog.report import render_recent_report
from talent_angels.session.copy import (
    ADVICE_REFUSE,
    CATALOGUE_REFUSE,
    GREETING,
    HELP_TEXT,
)
from talent_angels.session.router import route_line
from talent_angels.skills.connect.discover import (
    DEFAULT_DISCOVER_MAX_NODES,
    MAX_DISCOVER_NODES,
    discover,
)
from talent_angels.skills.connect.discover_io import read_items
from talent_angels.skills.connect.discover_report import discover_summary, write_outputs
from talent_angels.skills.connect.federated import map_all, map_all_route
from talent_angels.skills.connect.neighbourhood import (
    DEFAULT_MAX_NODES,
    MAX_BREADTH,
    MAX_DEPTH,
    RouteMap,
    map_from_text,
    map_route,
)
from talent_angels.skills.pathfind.dispatch import pathfind_one
from talent_angels.skills.roadmap import DEFAULT_MAX_NODES as SUCCESSORS_MAX_NODES
from talent_angels.skills.roadmap import MAX_PER_STEP, predecessors, roadmap, successors
from talent_angels.suites import SuiteRegistry, UnknownSuiteError, default_suite_registry

GOLDEN_LOCATE_PATH = Path(__file__).resolve().parents[2] / "tests" / "evals" / "golden_locate.json"


def _cli_non_map_reply(kind: str) -> tuple[str, str] | None:
    """CLI has no picker/session: refuse the same non-map kinds as the TUI."""
    if kind == "advice":
        return "advice_refused", ADVICE_REFUSE
    if kind == "catalogue":
        return "catalogue_refused", CATALOGUE_REFUSE
    if kind == "greet":
        return "not_a_map_question", GREETING
    if kind == "help_plain":
        return "not_a_map_question", HELP_TEXT
    if kind == "pick":
        return (
            "not_a_map_question",
            "Pick a number in ta-agent after a list, or name a job title.",
        )
    if kind == "show_suite":
        return (
            "not_a_map_question",
            "show <suite> is a TUI follow-up; name a job or pass --suite.",
        )
    return None


def _max_nodes(value: str) -> int:
    number = int(value)
    if not 1 <= number <= DEFAULT_MAX_NODES:
        raise argparse.ArgumentTypeError(f"must be 1..{DEFAULT_MAX_NODES}, got {number}")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ta-agent")
    sub = parser.add_subparsers(dest="command", required=True)

    query_parser = sub.add_parser("query", help="Ask the assistant (heuristic intent routing).")
    query_parser.add_argument("question")
    query_parser.add_argument("--kind", default=None)
    suite_help = "Force one attached taxonomy (debug). Omit to search all attached taxonomies."
    query_parser.add_argument(
        "--suite",
        default=None,
        help=suite_help,
    )

    locate_parser = sub.add_parser("locate", help="Run Locate directly (bypasses intent routing).")
    locate_parser.add_argument("question")
    locate_parser.add_argument("--kind", default=None)
    locate_parser.add_argument("--suite", default=None, help=suite_help)

    connect_parser = sub.add_parser(
        "connect", help="Run Locate → Connect directly (bypasses intent routing)."
    )
    connect_parser.add_argument("question")
    connect_parser.add_argument("--kind", default=None)
    connect_parser.add_argument("--suite", default=None, help=suite_help)

    map_parser = sub.add_parser(
        "map", help="Graph-Mapper: the neighbourhood of a skill as JSON (no model call)."
    )
    map_parser.add_argument("start", nargs="?", help="Node ID or name")
    map_parser.add_argument(
        "--route",
        nargs=2,
        metavar=("FROM", "TO"),
        help="Map around the top-ranked Pathfind route between two names instead of one start.",
    )
    map_parser.add_argument(
        "--suite",
        default=None,
        help="Map in this one taxonomy only (single-suite output). Omit --suite to map every "
        "taxonomy and merge the results with official crosswalk links.",
    )
    map_parser.add_argument(
        "--suites", default=None, help="Comma-separated taxonomies to merge, e.g. esco,onet."
    )
    map_parser.add_argument(
        "--depth",
        type=int,
        choices=range(1, MAX_DEPTH + 1),
        default=1,
        help=f"Hops to follow outward from the start (1-{MAX_DEPTH}).",
    )
    map_parser.add_argument(
        "--breadth",
        type=int,
        choices=range(1, MAX_BREADTH + 1),
        default=None,
        help=f"Best-ranked new neighbours kept per node (1-{MAX_BREADTH}; "
        "default 4, or 3 with --route).",
    )
    map_parser.add_argument("--kinds", default=None, help="Comma-separated node kinds to keep")
    map_parser.add_argument(
        "--max-nodes",
        type=_max_nodes,
        default=DEFAULT_MAX_NODES,
        help=f"Hard cap on nodes in the whole map, 1..{DEFAULT_MAX_NODES} (split across "
        "taxonomies).",
    )

    map_parser.add_argument(
        "--html",
        default=None,
        metavar="PATH",
        help="Also write this result as a self-contained HTML page (the JSON still prints).",
    )

    discover_parser = sub.add_parser(
        "discover",
        help="Discovery map: how a list of roles, tasks and skills connects (no model call).",
    )
    discover_parser.add_argument("file", help="Items: .txt, .csv, .xlsx or .json (max 100)")
    discover_parser.add_argument(
        "--suites",
        default=None,
        help="Comma-separated taxonomies, e.g. esco,jobtech (default all).",
    )
    discover_parser.add_argument("--depth", type=int, choices=range(1, MAX_DEPTH + 1), default=2)
    discover_parser.add_argument(
        "--breadth", type=int, choices=range(1, MAX_BREADTH + 1), default=4
    )
    discover_parser.add_argument("--kinds", default=None, help="Comma-separated node kinds to keep")
    discover_parser.add_argument(
        "--max-nodes",
        type=int,
        choices=range(1, MAX_DISCOVER_NODES + 1),
        metavar=f"1..{MAX_DISCOVER_NODES}",
        default=DEFAULT_DISCOVER_MAX_NODES,
        help="Hard cap on nodes in the whole map, split across the resolved items.",
    )
    discover_parser.add_argument(
        "--nodes",
        default=None,
        help="Skip resolution: use the `resolved` block of a previous discovery.json (or one "
        "you edited). The same set gives byte-identical output.",
    )
    discover_parser.add_argument(
        "--pick",
        action="append",
        default=[],
        metavar="ITEM=ID",
        help="Choose the match for an unclear item (repeatable). IDs are listed in the report.",
    )
    discover_parser.add_argument("--out", default=None, help="Output folder (default: the input's)")

    roadmap_parser = sub.add_parser(
        "roadmap",
        help="Learning order from FROM to TO under learn-order-v1 (no model call).",
    )
    roadmap_parser.add_argument("source", metavar="FROM", help="Node ID or name")
    roadmap_parser.add_argument("target", metavar="TO", help="Node ID or name")
    roadmap_parser.add_argument(
        "--suites", default=None, help="Comma-separated taxonomies, e.g. esco,onet (default all)."
    )
    roadmap_parser.add_argument(
        "--per-step",
        type=int,
        choices=range(1, MAX_PER_STEP + 1),
        metavar=f"1..{MAX_PER_STEP}",
        default=10,
        help="Items shown per step and taxonomy; the rest is counted as `more`.",
    )

    roadmap_parser.add_argument(
        "--html",
        default=None,
        metavar="PATH",
        help="Also write this result as a self-contained HTML page (the JSON still prints).",
    )

    for command, when in (("successors", "after"), ("predecessors", "before")):
        walk_parser = sub.add_parser(
            command,
            help=f"What comes {when} a skill, as a tree under learn-order-v1 (no model call).",
        )
        walk_parser.add_argument("start", metavar="X", help="Node ID or name")
        walk_parser.add_argument(
            "--suites",
            default=None,
            help="Comma-separated taxonomies, e.g. esco,sfia (default all).",
        )
        walk_parser.add_argument("--depth", type=int, choices=range(1, MAX_DEPTH + 1), default=2)
        walk_parser.add_argument(
            "--breadth", type=int, choices=range(1, MAX_BREADTH + 1), default=4
        )
        walk_parser.add_argument(
            "--max-nodes",
            type=_max_nodes,
            default=SUCCESSORS_MAX_NODES,
            help=f"Hard cap on nodes per taxonomy, 1..{DEFAULT_MAX_NODES}.",
        )
        walk_parser.add_argument(
            "--html",
            default=None,
            metavar="PATH",
            help="Also write this result as a self-contained HTML page (the JSON still prints).",
        )

    capabilities_parser = sub.add_parser(
        "capabilities", help="List what the engine can do (the manifest)."
    )
    capabilities_parser.add_argument(
        "--json", action="store_true", help="The full manifest with the JSON Schemas."
    )

    run_parser = sub.add_parser(
        "run", help="Run one capability with a JSON input (see `capabilities`); no model call."
    )
    run_parser.add_argument("capability", help="A name from `capabilities`.")
    run_parser.add_argument(
        "input", nargs="?", default="{}", help="A JSON object, or @file.json (default {})."
    )

    bench_parser = sub.add_parser(
        "bench",
        help="Run the golden Locate set (baseline vs. result-cache); report cost/latency/accuracy.",
    )
    bench_parser.add_argument(
        "--suite", default=None, help="Taxonomy to measure with its own golden set (default esco)."
    )

    report_parser = sub.add_parser(
        "report",
        help="Summarize recent turns from runlog.jsonl (tokens, cost, search, warnings).",
    )
    report_parser.add_argument("--last", type=int, default=20)
    report_parser.add_argument("--path", default=None, help="Override RUNLOG_PATH")

    quality_parser = sub.add_parser(
        "quality",
        help="Score the fixed question card and write a full local report.",
    )
    quality_parser.add_argument("--suite", default=None, help="Path to quality_suite.json")
    quality_parser.add_argument("--tier", default=None)
    quality_parser.add_argument("--family", default=None)
    quality_parser.add_argument("--ids", default=None, help="Comma-separated case ids")
    quality_parser.add_argument("--limit", type=int, default=None)
    quality_parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print per-case progress (final JSON still goes to stdout).",
    )

    rebuild_parser = sub.add_parser(
        "recall-rebuild",
        help="Rebuild the recall indexes from the recorded episodes.",
    )
    rebuild_parser.add_argument(
        "--db",
        default=None,
        help="Path to the episode database. Defaults to the configured memory home.",
    )
    rebuild_parser.add_argument(
        "--vector",
        action="store_true",
        help=(
            "Also embed every episode into the vector index. This calls an embedding "
            "provider, costs a small amount, and fails on its own without failing the "
            "lexical rebuild."
        ),
    )
    rebuild_parser.add_argument(
        "--vacuum",
        action="store_true",
        help="Rewrite the database afterwards, so freed pages leave the file too.",
    )

    return parser


def main(argv: Sequence[str] | None = None, *, registry: SuiteRegistry | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args[:1] == ["tag"]:
        # Batch tagging has its own parser/options (ta-agent tag --no-llm ...)
        # and never goes through run_turn; keep the main parser untouched.
        from talent_angels.tagging.cli import main as tag_main

        return tag_main(raw_args[1:], registry=registry)

    load_local_dotenv()
    args = _build_parser().parse_args(argv)
    if args.command == "capabilities":  # no suite needed: it only reads the registry
        return _run_capabilities(args)
    if registry is not None:
        selected_registry = registry
    elif args.command in {"bench", "quality"}:
        # Both must bypass the persistent neighbor cache that the TUI/API/MCP
        # edges run with. `bench` exists to measure what caching saves, so a
        # warm SQLite cache underneath would flatter the baseline and make the
        # reported saving a fiction; `quality` scores live answers whose golden
        # values assume current graph data, and a stale row would silently
        # invalidate them.
        selected_registry = default_suite_registry(neighbor_cache=False)
    else:
        selected_registry = default_suite_registry()

    if args.command == "map":
        return _run_map(args, selected_registry)
    if args.command == "discover":
        return _run_discover(args, selected_registry)
    if args.command in {"roadmap", "successors", "predecessors"}:
        return _run_order(args, selected_registry)
    if args.command == "run":
        return _run_engine(args, selected_registry)
    if args.command == "bench":
        return _run_bench(selected_registry, suite=getattr(args, "suite", None))
    if args.command == "report":
        print(render_recent_report(path=Path(args.path) if args.path else None, last=args.last))
        return 0
    if args.command == "quality":
        return _run_quality(args, selected_registry)
    if args.command == "recall-rebuild":
        return _run_recall_rebuild(args)

    if args.command in {"query", "locate", "connect"}:
        routed = route_line(args.question)
        refused = _cli_non_map_reply(routed.kind)
        if refused is not None:
            warning, answer = refused
            print(
                json.dumps(
                    {
                        "answer": answer,
                        "capability": "locate",
                        "suites": [],
                        "warnings": [warning],
                        "node_count": 0,
                    },
                    indent=2,
                )
            )
            return 0

    llm_client = get_llm_client()
    try:
        outcome = run_turn(
            registry=selected_registry,
            suite_override=args.suite,
            llm_client=llm_client,
            question=args.question,
            kind=args.kind,
            answer_mode=get_answer_mode(),
            force_locate=(args.command == "locate"),
            force_capability=(CAPABILITY_CONNECT if args.command == "connect" else None),
        )
    except UnknownSuiteError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    record = outcome.record
    details_path = write_query_details(outcome, question=args.question)
    suites = [item.suite for item in outcome.results]
    print(
        json.dumps(
            {
                "answer": outcome.answer,
                "run_id": record.run_id,
                "capability": outcome.capability,
                "suite": outcome.result.suite,
                "suites": suites,
                "plan": record.plan,
                "confidence": outcome.result.confidence,
                "warnings": list(record.result.warnings),
                "node_count": sum(len(item.nodes) for item in outcome.results),
                "details": str(details_path),
                "tools": [tool.model_dump() for tool in record.tools],
                "tokens": {
                    "input": record.gen_ai.input_tokens,
                    "output": record.gen_ai.output_tokens,
                    "reasoning": record.gen_ai.reasoning_tokens,
                    "calls": record.gen_ai.calls,
                    "stages": [
                        {
                            "stage": stage.stage,
                            "input": stage.input_tokens,
                            "output": stage.output_tokens,
                            "reasoning": stage.reasoning_tokens,
                        }
                        for stage in record.gen_ai.stages
                    ],
                },
                "cost_usd": {
                    "known": record.cost_usd.known,
                    "total": record.cost_usd.total,
                    "rate_card": record.cost_usd.rate_card,
                },
            },
            indent=2,
        )
    )
    return 0


def _write_html(
    args: argparse.Namespace, render: Callable[[dict[str, Any]], str], data: Any
) -> None:
    """``--html PATH``: the same result as a page; the path goes to stderr, JSON stays clean."""
    if args.html:
        path = Path(args.html)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(dict(data)), encoding="utf-8")
        print(f"html: {path}", file=sys.stderr)


def _run_capabilities(args: argparse.Namespace) -> int:
    from talent_angels.engine import manifest

    full = manifest()
    if args.json:
        print(json.dumps(full, ensure_ascii=False, indent=2))
        return 0
    for cap in full["capabilities"]:
        where = ", ".join(f"{k}: {v}" for k, v in cap["aliases"].items())
        print(f"{cap['name']:<11} {cap['question']}  [{where}]")
    return 0


_EXIT = {"ok": 0, "error": 1, "cancelled": 1}  # every other status is 2 (like `_run_order`)


def _run_engine(args: argparse.Namespace, registry: SuiteRegistry) -> int:
    from talent_angels.engine import RunContext, run

    raw = args.input
    try:
        text = Path(raw[1:]).read_text(encoding="utf-8") if raw.startswith("@") else raw
        payload = json.loads(text)
    except (OSError, ValueError) as exc:  # the type only: a file name or a body may be private
        print(f"run: input is not readable JSON ({type(exc).__name__})", file=sys.stderr)
        return 2
    if not isinstance(payload, dict):
        print("run: input must be a JSON object", file=sys.stderr)
        return 2
    # A foreground process: `tag` may run here (no root restriction, like `ta-agent tag`).
    ctx = RunContext(progress=lambda line: print(line, file=sys.stderr))
    result = run(args.capability, payload, registry=registry, ctx=ctx, allow_long=True)
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return _EXIT.get(result.status, 2)


def _run_map(args: argparse.Namespace, registry: SuiteRegistry) -> int:
    if (args.start is None) == (args.route is None):
        print("map: give either START or --route FROM TO", file=sys.stderr)
        return 2
    kinds = args.kinds.split(",") if args.kinds else None
    breadth = args.breadth or (3 if args.route else 4)
    if args.suite and args.suites:
        print("map: use --suite or --suites, not both", file=sys.stderr)
        return 2
    if not args.suite:
        return _run_map_all(args, registry, kinds, breadth)
    try:
        name = registry.resolve(args.suite) if args.suite else registry.default
        with registry.open(name) as runtime:
            if args.route:
                return _run_map_route(args, runtime.suite, name, kinds, breadth)
            result = map_from_text(
                runtime.suite,  # type: ignore[arg-type]
                name,
                args.start,
                depth=args.depth,
                breadth=breadth,
                kinds=kinds,
                max_nodes=args.max_nodes,
            )
    except UnknownSuiteError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    _write_html(args, map_page, result.to_dict())
    return (
        2
        if any(w.startswith(("ambiguous_start", "start_not_found")) for w in result.warnings)
        else 0
    )


def _run_order(args: argparse.Namespace, registry: SuiteRegistry) -> int:
    suites = args.suites.split(",") if args.suites else None
    walks = {
        "successors": (successors, successors_page),
        "predecessors": (predecessors, predecessors_page),
    }
    try:
        if args.command == "roadmap":
            data = roadmap(
                registry, args.source, args.target, suites=suites, per_step=args.per_step
            )
            page = roadmap_page
        else:
            walk, page = walks[args.command]
            data = walk(
                registry,
                args.start,
                suites=suites,
                depth=args.depth,
                breadth=args.breadth,
                max_nodes=args.max_nodes,
            )
    except (ValueError, UnknownSuiteError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, ensure_ascii=False, indent=2))
    _write_html(args, page, data)
    for name, part in data["suites"].items():
        if part["status"] == "ambiguous":
            options = "; ".join(f"{c['label']} = {c['id']}" for c in part["candidates"])
            print(f"{name}: ambiguous; rerun with an id, e.g. {options}", file=sys.stderr)
    return 0 if any(p["status"] == "ok" for p in data["suites"].values()) else 2


def _run_map_all(
    args: argparse.Namespace, registry: SuiteRegistry, kinds: list[str] | None, breadth: int
) -> int:
    suites = args.suites.split(",") if args.suites else None
    walk = {"suites": suites, "depth": args.depth, "breadth": breadth, "kinds": kinds}
    try:
        result = (
            map_all_route(registry, *args.route, max_nodes=args.max_nodes, **walk)
            if args.route
            else map_all(registry, args.start, max_nodes=args.max_nodes, **walk)
        )
    except UnknownSuiteError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    _write_html(args, map_page, result.to_dict())
    for name, part in result.suites.items():
        if part.status != "ambiguous" or not part.candidates:
            continue
        options = "; ".join(f"{c['label']} = {c['id']}" for c in part.candidates[:3])
        if args.route:
            side = {"start": args.route[0], "target": args.route[1]}.get(part.side or "", "")
            what = f'"{side}"' if side else "one end of the route"
            print(f"{name}: {what} is ambiguous; be more specific, e.g. {options}", file=sys.stderr)
        else:
            print(
                f'{name}: "{result.query}" is ambiguous; rerun with one id and --suite {name}, '
                f"e.g. {options}",
                file=sys.stderr,
            )
    return 0 if result.mapped else 2


def _run_discover(args: argparse.Namespace, registry: SuiteRegistry) -> int:
    try:
        items, notes = read_items(args.file)
        recorded = None
        if args.nodes:
            loaded = json.loads(Path(args.nodes).read_text(encoding="utf-8"))
            recorded = loaded.get("resolved") if isinstance(loaded, dict) else loaded
            if not isinstance(recorded, list):
                raise ValueError("--nodes needs a discovery.json or a list of resolved entries")
        data = discover(
            registry,
            items,
            suites=args.suites.split(",") if args.suites else None,
            depth=args.depth,
            breadth=args.breadth,
            kinds=args.kinds.split(",") if args.kinds else None,
            max_nodes=args.max_nodes,
            recorded=recorded,
            picks=args.pick,
            notes=notes,
        )
    except (OSError, ValueError, UnknownSuiteError) as exc:  # bad input is a message, not a trace
        print(f"discover: {exc}", file=sys.stderr)
        return 2
    paths = write_outputs(data, args.out or Path(args.file).resolve().parent)
    print(discover_summary(data))
    if any(r.get("status") == "unclear" for r in data["resolved"]):
        print('some items are unclear: add --pick "item=ID" with an ID from the report')
    for name, state in data["suites"].items():
        if state["status"] != "ok":
            print(f"{name}: {state['status']}", file=sys.stderr)
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    return 0


def _run_map_route(
    args: argparse.Namespace, suite: Any, name: str, kinds: list[str] | None, breadth: int
) -> int:
    found, _calls = pathfind_one(suite, name, *args.route)
    if not found.routes:
        empty = RouteMap(name, [], args.depth, breadth, warnings=["no_route", *found.warnings])
        print(json.dumps(empty.to_dict(), ensure_ascii=False, indent=2))
        _write_html(args, map_page, empty.to_dict())
        return 2
    route = map_route(
        suite,
        name,
        found.routes[0].node_ids,
        depth=args.depth,
        breadth=breadth,
        kinds=kinds,
        max_nodes=args.max_nodes,
    )
    route.warnings += [w for w in found.warnings if w not in route.warnings]
    print(json.dumps(route.to_dict(), ensure_ascii=False, indent=2))
    _write_html(args, map_page, route.to_dict())
    return 0


def _golden_locate_path(suite: str | None) -> Path:
    """esco uses golden_locate.json; every other suite its golden_locate_<suite>.json."""
    if suite in (None, "esco"):
        return GOLDEN_LOCATE_PATH
    return GOLDEN_LOCATE_PATH.with_name(f"golden_locate_{suite}.json")


def _run_bench(registry: SuiteRegistry, suite: str | None = None) -> int:
    golden = _golden_locate_path(suite)
    if not golden.exists():
        print(f"no golden Locate set for suite {suite!r}: {golden.name}", file=sys.stderr)
        return 2
    cases = json.loads(golden.read_text(encoding="utf-8"))["cases"]

    with registry.open(suite) as runtime:
        llm_client = get_llm_client()

        baseline = _run_pass(runtime.suite, runtime.name, llm_client, cases, cache=None)

        result_cache = ResultCache()
        _run_pass(
            runtime.suite, runtime.name, llm_client, cases, cache=result_cache
        )  # warm the cache
        optimized = _run_pass(
            runtime.suite, runtime.name, llm_client, cases, cache=result_cache
        )  # all hits

    mean_cost_per_locate = baseline["total_cost_usd"] / len(cases)
    report = {
        "questions": len(cases),
        "baseline": baseline,
        "optimized_with_result_cache": optimized,
        "graph_latency_saved_ms": baseline["total_graph_ms"] - optimized["total_graph_ms"],
        "scale_up_usd": {
            "per_1k_locate": mean_cost_per_locate * 1_000,
            "per_10k_locate": mean_cost_per_locate * 10_000,
            "per_100k_locate": mean_cost_per_locate * 100_000,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def _run_pass(
    suite: Any,
    suite_name: str,
    llm_client: Any,
    cases: list[dict],
    *,
    cache: ResultCache | None,
) -> dict:
    metrics = LocateMetrics()
    total_cost = 0.0
    total_ms = 0.0
    for case in cases:
        outcome = run_turn(
            suite=suite,
            suite_name=suite_name,
            llm_client=llm_client,
            question=case["question"],
            kind=case["kind"],
            answer_mode="structured",
            force_locate=True,
            cache=cache,
        )
        total_cost += outcome.record.cost_usd.total
        total_ms += outcome.record.graph.total_ms
        metrics.observe(
            case.get("metric", "hit_at_1"),
            case["expected_top_id"],
            [node.id for node in outcome.result.nodes],
        )

    return {
        **metrics.as_dict(),
        "total_cost_usd": total_cost,
        "total_graph_ms": total_ms,
        "mean_cost_usd_per_locate": total_cost / len(cases),
    }


def _progress(message: str, *, quiet: bool) -> None:
    if not quiet:
        print(message, file=sys.stderr, flush=True)


def _run_quality(args: argparse.Namespace, registry: SuiteRegistry) -> int:
    suite_path = quality_suite_path(Path(args.suite) if args.suite else None)
    if not suite_path.is_file():
        print(
            f"quality suite not found: {suite_path}\nSet QUALITY_SUITE_PATH or pass --suite.",
            file=sys.stderr,
        )
        return 2
    card = load_quality_suite(suite_path)
    wanted_ids = [item.strip() for item in args.ids.split(",")] if args.ids else None
    cases = filter_cases(card.cases, tier=args.tier, family=args.family, case_ids=wanted_ids)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        print("no quality cases selected", file=sys.stderr)
        return 2

    quiet = bool(getattr(args, "quiet", False))
    total = len(cases)
    provider = ""
    model = ""
    _progress(f"quality: {total} case(s) from {suite_path}", quiet=quiet)
    verdicts = []
    with registry.open() as runtime:
        llm_client = get_llm_client()
        provider = str(getattr(llm_client, "provider", "") or "none")
        model = str(getattr(llm_client, "model", "") or "—")
        _progress(f"quality: provider={provider} model={model}", quiet=quiet)
        for index, case in enumerate(cases, start=1):
            preview = case.question if len(case.question) <= 72 else case.question[:71] + "…"
            _progress(f"[{index}/{total}] running {case.id} — {preview}", quiet=quiet)
            started = time.perf_counter()
            try:
                outcome = run_turn(
                    suite=runtime.suite,
                    suite_name=runtime.name,
                    llm_client=llm_client,
                    question=case.question,
                    answer_mode=get_answer_mode(),
                )
                write_query_details(outcome, question=case.question)
                observed = ObservedTurn.from_outcome(
                    outcome, elapsed_s=time.perf_counter() - started
                )
            except Exception as exc:  # noqa: BLE001 — live card must record the miss
                observed = ObservedTurn(
                    capability="",
                    warnings=(),
                    node_ids=(),
                    node_labels=(),
                    edge_count=0,
                    confidence=None,
                    tool_names=(),
                    tools=(),
                    search_texts=(),
                    answer="",
                    elapsed_s=time.perf_counter() - started,
                    error=f"{type(exc).__name__}: {exc}",
                )
            verdict = score_case(case, observed)
            verdicts.append(verdict)
            mark = "PASS" if verdict.passed else "FAIL"
            elapsed = verdict.elapsed_s if verdict.elapsed_s is not None else 0.0
            reason = f" — {verdict.reasons[0]}" if verdict.reasons else ""
            _progress(
                f"[{index}/{total}] {mark} {case.id}  "
                f"{elapsed:.1f}s  {verdict.llm_calls} call(s)  "
                f"{verdict.input_tokens}/{verdict.output_tokens} tok"
                f"{reason}",
                quiet=quiet,
            )

    summary = summarize(verdicts)
    markdown_path, json_path = write_quality_report(
        provider=provider,
        model=model,
        summary=summary,
        verdicts=verdicts,
    )
    _progress(
        f"quality: done {summary['passed']}/{summary['questions']}  "
        f"failed {summary['failed']}  "
        f"{summary['input_tokens']}/{summary['output_tokens']} tok  "
        f"report {markdown_path}",
        quiet=quiet,
    )
    print(
        json.dumps(
            {
                "score": f"{summary['passed']}/{summary['questions']}",
                "failed": summary["failed"],
                "tokens": {
                    "input": summary["input_tokens"],
                    "output": summary["output_tokens"],
                    "reasoning": summary["reasoning_tokens"],
                    "calls": summary["llm_calls"],
                },
                "cost_usd": summary["cost_usd"],
                "markdown": str(markdown_path),
                "json": str(json_path),
            },
            indent=2,
        )
    )
    return 0 if summary["failed"] == 0 else 1


def _run_recall_rebuild(args: argparse.Namespace) -> int:
    """``recall-rebuild`` — the reachable entry point to ``sync_fts``.

    Two jobs, and the second is why this is a subcommand rather than a note in a
    docstring. First, it is the documented remedy for the drift warning
    ``Fts5EpisodeRetriever`` now emits: a database written before the lexical
    index existed, whose first post-upgrade turn created an empty index and made
    every later query succeed while recalling nothing. Until there was a command
    for it, ``sync_fts`` had zero non-test callers and the warning told the
    reader to do something they had no way to do.

    Second, it is a **manual scrub**. It drops and recreates the index, so it
    removes the tokenised residue of a database written by a build whose erase
    path only unindexed the rows — which is what `--vacuum` then makes true of
    the file as well. Run it after upgrading from such a build if you care that
    an old question is not merely unfindable but actually absent.
    """
    from talent_angels.memory.episodes import episodes_db_path, sync_fts, vacuum_db

    db_path = Path(args.db) if args.db else episodes_db_path()
    if not db_path.exists():
        print(
            f"no episode database at {db_path}; nothing to rebuild",
            file=sys.stderr,
        )
        return 1
    indexed = sync_fts(db_path=db_path)
    vacuumed = vacuum_db(db_path=db_path) if args.vacuum else False
    report: dict[str, Any] = {
        "database": str(db_path),
        "indexed": indexed,
        "vacuumed": vacuumed,
    }

    if args.vector:
        report.update(_rebuild_vector_index(db_path))
        if args.vacuum:
            # The vector table is written after the vacuum above, so the
            # database has free pages again. Vacuuming once more is what makes
            # `--vacuum` mean "no freed pages left" rather than "no freed pages
            # left as of before the last write".
            report["vacuumed"] = vacuum_db(db_path=db_path) or report["vacuumed"]

    print(json.dumps(report, indent=2))
    return 0 if not report.get("vector_error") else 1


def _rebuild_vector_index(db_path: Path) -> dict[str, Any]:
    """Embed every recorded episode into the vector index.

    Separate from ``sync_fts`` because it is the only part of ``recall-rebuild``
    that costs money and the only part that can fail for reasons that have
    nothing to do with the database: no API key, a provider that is overloaded, a
    model that was retired. The lexical rebuild is a local file operation and
    always succeeds, and folding a network call into it would mean a user
    repairing a broken index gets a failure that looks like corruption.

    Reports rather than raises. A rebuild that cannot reach a provider has still
    repaired the lexical index, and the exit code is what tells a script the
    vector half did not happen.
    """
    from talent_angels.memory.episodes import recent_episodes
    from talent_angels.memory.vector_retriever import episode_text

    try:
        from talent_angels.memory.embeddings import default_embedder
        from talent_angels.memory.vector_index import SqliteVecIndex
    except ImportError as exc:  # pragma: no cover - import guard
        return {"vector_error": f"vector support is unavailable: {exc}"}

    episodes = recent_episodes(limit=1_000_000, db_path=db_path)
    if not episodes:
        return {"vector_indexed": 0, "vector_dimensions": None}

    embedder = default_embedder()
    try:
        vectors = embedder.embed([episode_text(e.question, e.node_labels) for e in episodes])
    except Exception as exc:
        return {"vector_error": f"{type(exc).__name__}: {exc}"}

    dimensions = embedder.dimensions
    index = SqliteVecIndex(dimensions=dimensions, db_path=db_path)
    index.clear()
    for episode, vector in zip(episodes, vectors, strict=True):
        index.add(episode.run_id, vector)
    return {
        "vector_indexed": index.count(),
        "vector_dimensions": dimensions,
        "vector_model": str(getattr(embedder, "_model", "unknown")),
    }


if __name__ == "__main__":
    sys.exit(main())
