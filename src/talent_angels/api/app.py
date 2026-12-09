"""FastAPI edge — thin: LLM client for the app's lifetime, then every
request calls `assistant.run_turn` with the suite registry. No reasoning
lives here (ARCHITECTURE.md).
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Any

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from talent_angels.api.chat import add_chat_routes
from talent_angels.api.llm_settings import add_settings_routes
from talent_angels.api.llm_state import answer_mode, llm_client
from talent_angels.api.profiles import add_profile_routes
from talent_angels.api.schemas import (
    SESSION_ID_PATTERN,
    DiscoverParseResponse,
    DiscoverRequest,
    HealthResponse,
    MapRequest,
    PathfindRequest,
    PredecessorsRequest,
    QueryRequest,
    QueryResponse,
    RoadmapRequest,
    RunRequest,
    SessionCreated,
    SessionErased,
    SessionHistory,
    SuccessorsRequest,
    SuiteHealth,
    UsageInfo,
)
from talent_angels.api.tag_projects import add_tag_project_routes
from talent_angels.assistant import run_turn
from talent_angels.assistant.checkpoint import forget_thread
from talent_angels.assistant.intent import CAPABILITY_CONNECT, Capability
from talent_angels.assistant.turn import TurnOutcome
from talent_angels.assistant.turn_graph import conversation_history
from talent_angels.contracts import NodeRef
from talent_angels.engine import Result, manifest, run
from talent_angels.engine.jobs import (
    JOB_ID,
    JobBusy,
    JobRejected,
    JobState,
    cancel_job,
    job_status,
    start_job,
)
from talent_angels.env import load_local_dotenv
from talent_angels.identity import IdentityMiddleware
from talent_angels.llm.factory import get_answer_mode, get_llm_client
from talent_angels.llm.stub_client import StubLLMClient
from talent_angels.memory.erase import erase_session
from talent_angels.session.models import LastBinding, SessionState
from talent_angels.session.store import (
    load_session,
    new_session,
    save_session,
    session_exists,
    sessions_dir,
)
from talent_angels.skills.connect.discover_io import MAX_LIST_BYTES, inspect_attachment
from talent_angels.skills.connect.discover_report import write_xlsx
from talent_angels.suites import SuiteRegistry, UnknownSuiteError, default_suite_registry

logger = logging.getLogger(__name__)


def _warmup_suites(registry: SuiteRegistry, stop_event: threading.Event) -> None:
    """Run one cheap query per reachable suite so the first user search is warm."""
    for name in registry.available:
        if stop_event.is_set():
            return
        try:
            with registry.open(name) as runtime:
                if runtime.is_reachable():
                    runtime.suite.search_nodes("software developer")
        except Exception:  # noqa: BLE001 — warm-up is best-effort only
            logger.debug("suite warmup failed for %s", name, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_local_dotenv()
    try:
        app.state.llm_client = get_llm_client()
        app.state.llm_error = None
    except ValueError as exc:
        # A bad LLM config must not keep the API from starting: serve the
        # deterministic path and say so on /v1/health.
        logger.warning("LLM misconfigured, serving deterministic answers: %s", exc)
        app.state.llm_client = StubLLMClient()
        app.state.llm_error = str(exc)
    app.state.answer_mode = get_answer_mode()
    app.state.role_llm = {}
    stop_warmup = threading.Event()
    warmup_thread = threading.Thread(
        target=_warmup_suites,
        args=(app.state.registry, stop_warmup),
        name="ta-suite-warmup",
        daemon=True,
    )
    warmup_thread.start()
    app.state.warmup_thread = warmup_thread
    try:
        yield
    finally:
        stop_warmup.set()


def _cors_origins() -> list[str]:
    raw = os.environ.get("TA_CORS_ORIGINS", "").strip()
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(*, registry: SuiteRegistry | None = None) -> FastAPI:
    app = FastAPI(title="LFX Talent Angels — TA-agents", version="0.1.0", lifespan=lifespan)
    app.state.registry = registry or default_suite_registry()
    # What the shell exported before any `.env` is read: it wins over the files (and says so).
    app.state.shell_env = set(os.environ)
    app.state.user_llm = {}  # (profile id, role) -> (llm.env mtime, client); see api/llm_state.py
    app.state.role_llm = {}
    app.add_middleware(IdentityMiddleware)
    origins = _cors_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["*"],
        )

    @app.get("/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        registry: SuiteRegistry = app.state.registry
        suites: list[SuiteHealth] = []
        for name in registry.available:
            try:
                with registry.open(name) as runtime:
                    reachable = runtime.is_reachable()
            except Exception:  # noqa: BLE001 — health must not raise
                reachable = False
            suites.append(SuiteHealth(name=name, reachable=reachable))
        client = llm_client(app) if hasattr(app.state, "llm_client") else None
        provider = str(getattr(client, "provider", "none"))
        return HealthResponse(
            status="ok" if suites and all(s.reachable for s in suites) else "degraded",
            neo4j_reachable=any(s.reachable for s in suites),
            suites=suites,
            llm_provider=provider,
            llm_model="" if provider == "none" else str(getattr(client, "model", "")),
            llm_error=getattr(app.state, "llm_error", None),
            jobs_enabled=os.environ.get("TA_JOBS_ENABLED") == "1",
            jobs_allow_model=os.environ.get("TA_JOBS_ALLOW_MODEL") == "1",
        )

    @app.post("/v1/query", response_model=QueryResponse)
    def query(payload: QueryRequest) -> QueryResponse:
        return _handle(app, payload)

    @app.post("/v1/capabilities/locate", response_model=QueryResponse)
    def locate_capability(payload: QueryRequest) -> QueryResponse:
        return _handle(app, payload, force_locate=True)

    @app.post("/v1/capabilities/connect", response_model=QueryResponse)
    def connect_capability(payload: QueryRequest) -> QueryResponse:
        return _handle(app, payload, force_capability=CAPABILITY_CONNECT)

    # Deterministic capabilities: one-line calls into the engine, same JSON as the CLI. No model
    # call. `tag` is not here: it is a minutes-long batch over files, so it runs as a job.
    @app.post("/v1/capabilities/pathfind")
    def pathfind_capability(p: PathfindRequest) -> dict[str, Any]:
        return _via_engine(app, "pathfind", p)

    @app.post("/v1/capabilities/map")
    def map_capability(p: MapRequest) -> dict[str, Any]:
        return _via_engine(app, "map", p)

    @app.post("/v1/capabilities/discover")
    def discover_capability(p: DiscoverRequest) -> dict[str, Any]:
        return _via_engine(app, "discover", p)

    @app.post("/v1/capabilities/discover/export")
    def discover_export(p: DiscoverRequest) -> Response:
        """The same run as `discover`, as the workbook the CLI writes."""
        book = BytesIO()
        write_xlsx(_via_engine(app, "discover", p), book)
        return Response(
            book.getvalue(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="market-list.xlsx"'},
        )

    @app.post("/v1/capabilities/discover/parse", response_model=DiscoverParseResponse)
    async def discover_parse(
        request: Request, filename: str = Query(min_length=1, max_length=255)
    ) -> JSONResponse:
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/octet-stream":
            raise HTTPException(status_code=415, detail="send the file as application/octet-stream")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_LIST_BYTES:
                raise HTTPException(status_code=413, detail="The file is larger than 10 MB.")
        try:
            parsed = await run_in_threadpool(inspect_attachment, filename, bytes(data))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return JSONResponse(parsed, headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/v1/capabilities/roadmap")
    def roadmap_capability(p: RoadmapRequest) -> dict[str, Any]:
        return _via_engine(app, "roadmap", p)

    @app.post("/v1/capabilities/successors")
    def successors_capability(p: SuccessorsRequest) -> dict[str, Any]:
        return _via_engine(app, "successors", p)

    @app.post("/v1/capabilities/predecessors")
    def predecessors_capability(p: PredecessorsRequest) -> dict[str, Any]:
        return _via_engine(app, "predecessors", p)

    # The engine front door: the manifest, one task entry point, and jobs.
    @app.get("/v1/capabilities")
    def capabilities_manifest() -> dict[str, Any]:
        return manifest()

    @app.post("/v1/run", response_model=Result)
    def run_capability(body: RunRequest) -> JSONResponse:
        result = run(body.capability, body.input, registry=app.state.registry)
        code = _HTTP.get(result.status, 200)
        return JSONResponse(result.model_dump(mode="json"), status_code=code)

    @app.post("/v1/jobs", response_model=JobState, status_code=202)
    def start_job_endpoint(body: RunRequest) -> JSONResponse:
        if os.environ.get("TA_JOBS_ENABLED") != "1":  # no auth here: an operator opts in
            raise HTTPException(
                status_code=403,
                detail="starting jobs over HTTP is disabled; the operator must set "
                "TA_JOBS_ENABLED=1 on the server (status and cancel stay open)",
            )
        try:
            state = start_job(body.capability, body.input, registry=app.state.registry)
        except JobRejected as exc:
            return JSONResponse(
                exc.result.model_dump(mode="json"), status_code=_HTTP[exc.result.status]
            )
        except JobBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(state.model_dump(mode="json"), status_code=202)

    @app.get("/v1/jobs/{job_id}", response_model=JobState)
    def job_status_endpoint(job_id: str = Path(pattern=JOB_ID.pattern)) -> JobState:
        return _found(job_status(job_id))

    @app.post("/v1/jobs/{job_id}/cancel", response_model=JobState)
    def cancel_job_endpoint(job_id: str = Path(pattern=JOB_ID.pattern)) -> JobState:
        return _found(cancel_job(job_id))

    @app.post("/v1/sessions", response_model=SessionCreated, status_code=201)
    def create_session() -> SessionCreated:
        state = new_session()
        save_session(state, update_last=False)
        return SessionCreated(session_id=state.session_id)

    @app.get("/v1/sessions/{session_id}/history", response_model=SessionHistory)
    def session_history(
        session_id: str = Path(pattern=SESSION_ID_PATTERN),
    ) -> SessionHistory:
        _require_session(session_id)
        return SessionHistory(session_id=session_id, turns=conversation_history(session_id))

    @app.delete("/v1/sessions/{session_id}", response_model=SessionErased)
    def erase_session_endpoint(
        session_id: str = Path(pattern=SESSION_ID_PATTERN),
    ) -> SessionErased:
        """Forget one conversation: its files and its checkpointed history."""
        _require_session(session_id)
        erased = erase_session(sessions_dir() / session_id)
        return SessionErased(
            session_id=session_id,
            session_files_deleted=erased.session_files_deleted,
            history_deleted=forget_thread(session_id),
        )

    add_chat_routes(app)
    add_profile_routes(app)
    add_settings_routes(app)
    add_tag_project_routes(app)
    return app


_HTTP = {
    "invalid_input": 422,
    "unknown_suite": 404,
    "unknown_capability": 404,
    "use_job": 409,
    "error": 500,
}


def _via_engine(app: FastAPI, name: str, payload: BaseModel) -> dict[str, Any]:
    """The per-capability routes: the skill's own dict (same bytes), same 404/422 as before."""
    result = run(name, payload, registry=app.state.registry)
    if result.status in _HTTP:
        raise HTTPException(status_code=_HTTP[result.status], detail=result.error)
    return result.output or {}


def _found(state: JobState) -> JobState:
    if state.status == "not_found":
        raise HTTPException(status_code=404, detail="unknown job")
    return state


def _require_session(session_id: str) -> None:
    if not session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"unknown session {session_id!r}")


def _apply_outcome_bindings(state: SessionState, outcome: TurnOutcome) -> None:
    """Update per-suite bindings from the turn, mirroring kernel._set_bind.

    A unique hit binds that suite. A fresh Locate that did not land on one
    node (ambiguous or not found) clears that suite's binding: the user moved
    on, and a stale binding would silently steer the next follow-up.
    """
    for result in outcome.results:
        suite = result.suite
        if result.nodes and "ambiguous" not in result.warnings and len(result.nodes) == 1:
            node: NodeRef = result.nodes[0]
            label = (node.pref_label or "").strip()
            if not label or label.casefold() == "none":
                continue
            state.bindings[suite] = node
            state.binding = LastBinding(node=node)
        elif result.capability == "locate" and (
            "ambiguous" in result.warnings or "not_found" in result.warnings
        ):
            state.bindings.pop(suite, None)
            if state.binding is not None and state.binding.node.suite == suite:
                state.binding = None


def _handle(
    app: FastAPI,
    payload: QueryRequest,
    *,
    force_locate: bool = False,
    force_capability: Capability | None = None,
) -> QueryResponse:
    # Load or create session — gives the API the same bound-node continuity as the TUI.
    if payload.session_id:
        _require_session(payload.session_id)
        try:
            state = load_session(payload.session_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(
                status_code=409, detail=f"session {payload.session_id!r} is unreadable"
            ) from exc
    else:
        state = new_session()

    bound_node = state.binding.node if state.binding is not None else None
    bound_nodes = dict(state.bindings) if state.bindings else None

    try:
        outcome = run_turn(
            registry=app.state.registry,
            suite_override=payload.suite,
            llm_client=llm_client(app),
            question=payload.question,
            kind=payload.kind,
            answer_mode=answer_mode(app),
            force_locate=force_locate,
            force_capability=force_capability,
            bound_node=bound_node,
            bound_nodes=bound_nodes,
            thread_id=state.session_id,
        )
    except UnknownSuiteError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    _apply_outcome_bindings(state, outcome)
    save_session(state, update_last=False)

    record = outcome.record
    return QueryResponse(
        run_id=record.run_id,
        session_id=state.session_id,
        capability=outcome.capability,
        plan=list(outcome.plan.capabilities),
        suite=outcome.result.suite,
        suites=[item.suite for item in outcome.results],
        result=outcome.result,
        results=list(outcome.results),
        answer=outcome.answer,
        usage=UsageInfo(
            gen_ai=record.gen_ai,
            cost_usd=record.cost_usd,
            graph=record.graph,
            tools=record.tools,
        ),
    )


app = create_app()
