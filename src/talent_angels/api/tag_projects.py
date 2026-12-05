"""The tag workbench over HTTP: upload, table rows, decisions, downloads.

Thin edge over `tagging/projects.py`. Every route needs `TA_JOBS_ENABLED=1`, like `POST /v1/jobs`.
The first run is started by the client with `POST /v1/jobs`; a save starts the rebuild itself.
"""

from __future__ import annotations

import os
import threading
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from talent_angels.engine.jobs import JobBusy, JobRejected, busy, start_job
from talent_angels.suites import SuiteRegistry
from talent_angels.tagging import projects
from talent_angels.tagging.review import ReviewAction

MAX_DECISIONS = 500
_HEADERS = {"X-Content-Type-Options": "nosniff"}
#: One save at a time: two would append to the same ledger from stale reads.
_saving = threading.Lock()


class Decisions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[projects.AppDecision] = Field(min_length=1, max_length=MAX_DECISIONS)


def _enabled() -> None:
    if os.environ.get("TA_JOBS_ENABLED") != "1":
        raise HTTPException(
            status_code=403,
            detail="tagging over HTTP is disabled; the operator must set TA_JOBS_ENABLED=1",
        )


def _project(project_id: str = Path(pattern=projects.PROJECT_ID.pattern)) -> projects.Project:
    try:
        return projects.load(project_id)
    except projects.ProjectNotFound as exc:
        raise HTTPException(status_code=404, detail="unknown project") from exc


#: The caller's own project, else 404.
Owned = Annotated[projects.Project, Depends(_project)]


def add_tag_project_routes(app: FastAPI) -> None:
    gated = [Depends(_enabled)]

    @app.post("/v1/tag/projects", status_code=201, dependencies=gated)
    async def create_project(
        request: Request, filename: str = Query(min_length=1, max_length=255)
    ) -> JSONResponse:
        # Not a "simple" content type, so another web page cannot post here without CORS.
        content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type != "application/octet-stream":
            raise HTTPException(status_code=415, detail="send the file as application/octet-stream")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > projects.MAX_BYTES:  # stop reading, do not buffer the rest
                raise HTTPException(status_code=413, detail="The file is larger than 10 MB.")
        try:
            created = await run_in_threadpool(projects.create, filename, bytes(data))
        except projects.UploadRejected as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        return JSONResponse(created, status_code=201, headers=_HEADERS)

    @app.get("/v1/tag/projects/{project_id}/rows", dependencies=gated)
    def project_rows(
        project: Owned,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        suite: str | None = Query(default=None, max_length=32),
        verdict: Literal["accepted", "review", "partial", "gap", "changed"] | None = None,
        q: str = Query(default="", max_length=200),
    ) -> dict[str, Any]:
        return projects.table(
            project, offset=offset, limit=limit, suite=suite, verdict=verdict, q=q
        )

    @app.post("/v1/tag/projects/{project_id}/decisions", dependencies=gated)
    def project_decisions(body: Decisions, project: Owned) -> dict[str, Any]:
        retries = {ReviewAction.RETRY, ReviewAction.REJECT}
        if os.environ.get("TA_JOBS_ALLOW_MODEL") != "1" and any(
            d.action in retries for d in body.decisions
        ):
            raise HTTPException(
                status_code=422,
                detail="Search again needs the model, which this server does not allow "
                "(TA_JOBS_ALLOW_MODEL=1). Nothing was saved.",
            )
        registry: SuiteRegistry = app.state.registry
        with _saving:
            if busy():
                raise HTTPException(
                    status_code=409,
                    detail="A tagging job is running. Nothing was saved; save again when it ends.",
                )
            result = projects.decide(project, body.decisions, registry=registry)
            result["job"] = None
            if result["applied"]:
                try:
                    payload = projects.job_input(project)
                    assert payload is not None  # a decision applies only to an existing answer
                    result["job"] = start_job("tag", payload, registry=registry).model_dump(
                        mode="json"
                    )
                except (JobBusy, JobRejected) as exc:
                    why = exc.result.error if isinstance(exc, JobRejected) else str(exc)
                    result["warnings"].append(
                        f"Saved, but the download files were not rebuilt: {why}"
                    )
        return result

    @app.get("/v1/tag/projects/{project_id}/files", dependencies=gated)
    def project_files(project: Owned) -> dict[str, Any]:
        return {"files": projects.files(project), "job_input": projects.job_input(project)}

    @app.get("/v1/tag/projects/{project_id}/files/{kind}", dependencies=gated)
    def project_file(
        kind: Literal["original", "tagged", "review", "gaps"],
        project: Owned,
    ) -> FileResponse:
        try:
            path, name = projects.file_for(project, kind)
        except projects.ProjectNotFound as exc:
            raise HTTPException(status_code=404, detail="no such file yet") from exc
        return FileResponse(
            path, filename=name, media_type=projects.MEDIA_TYPES[path.suffix], headers=_HEADERS
        )
