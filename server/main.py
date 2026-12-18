"""FastAPI application.

Run (from the project root):
    .venv\\Scripts\\python -m uvicorn server.main:app --app-dir app/backend --port 8000

Model work is asynchronous: endpoints that need a model return 202 and the client polls
GET /api/sessions/{id} until `awaiting` changes.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .cv_parser import CVParseError
from .db import Store
from .engine import EngineError, InterviewEngine
from .models import JobWorker, ModelHub
from .settings import SETTINGS, AppSettings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ais.api")


class AnswerIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


def _clean_list(v: list[str] | None, limit: int, item_len: int = 80) -> list[str] | None:
    if v is None:
        return None
    out = []
    for x in v:
        x = (x or "").strip()
        if not x:
            continue
        if len(x) > item_len:
            raise ValueError(f"items must be at most {item_len} characters")
        if x.lower() not in (o.lower() for o in out):
            out.append(x)
    if len(out) > limit:
        raise ValueError(f"at most {limit} items")
    return out


class ProfileUpdate(BaseModel):
    candidate_name: str | None = Field(default=None, max_length=120)
    job_role: str | None = Field(default=None, min_length=2, max_length=120)
    job_description: str | None = Field(default=None, max_length=5000)
    skills: list[str] | None = None
    projects: list[str] | None = None
    topics: list[str] | None = None
    difficulty: str | None = None

    @field_validator("skills")
    @classmethod
    def _skills(cls, v):
        return _clean_list(v, 30)

    @field_validator("projects")
    @classmethod
    def _projects(cls, v):
        return _clean_list(v, 10, 120)

    @field_validator("topics")
    @classmethod
    def _topics(cls, v):
        return _clean_list(v, 6)


def create_app(settings: AppSettings = SETTINGS) -> FastAPI:
    store = Store(settings.db_path)
    hub = ModelHub(settings)
    worker = JobWorker(store, hub)
    engine = InterviewEngine(store, hub, worker, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.load_models_on_startup:
            hub.start_loading()
        worker.start()
        yield
        worker.stop()

    app = FastAPI(title="Adaptive Interview System", version="0.3.0", lifespan=lifespan)
    app.state.engine, app.state.hub, app.state.store = engine, hub, store
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(EngineError)
    async def _engine_error(_: Request, e: EngineError):
        return JSONResponse(status_code=e.status, content={"detail": str(e)})

    @app.exception_handler(CVParseError)
    async def _cv_error(_: Request, e: CVParseError):
        return JSONResponse(status_code=422, content={"detail": str(e)})

    # ------------------------------------------------------------------ system
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cur = worker.current
        return {"status": "ok", "models": hub.health(), "evaluation_timing": settings.evaluation_timing,
                "worker": {"busy": cur is not None, "current_kind": cur["kind"] if cur else None}}

    @app.post("/api/models/load", status_code=202)
    def load_models() -> dict[str, Any]:
        hub.start_loading()
        return hub.health()

    # ------------------------------------------------------------------ sessions
    @app.post("/api/sessions", status_code=201)
    async def create_session(cv: UploadFile = File(...), job_role: str = Form(..., min_length=2, max_length=120),
                             job_description: str = Form("", max_length=5000),
                             candidate_name: str | None = Form(None, max_length=120),
                             difficulty: str | None = Form(None), num_topics: int | None = Form(None)):
        limit = int(settings.max_upload_mb * 1024 * 1024)
        data = await cv.read(limit + 1)  # never read more than the limit + 1 byte
        sid = engine.create_session(filename=cv.filename or "", data=data, job_role=job_role.strip(),
                                    job_description=job_description.strip(),
                                    candidate_name=(candidate_name or "").strip() or None,
                                    difficulty=difficulty or None, num_topics=num_topics)
        return engine.session_view(sid)

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return store.list_sessions()

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str) -> dict[str, Any]:
        return engine.session_view(sid)

    @app.put("/api/sessions/{sid}/profile")
    def update_profile(sid: str, body: ProfileUpdate) -> dict[str, Any]:
        engine.update_profile(sid, body.model_dump(exclude_unset=True))
        return engine.session_view(sid)

    @app.post("/api/sessions/{sid}/start", status_code=202)
    def start(sid: str) -> dict[str, Any]:
        engine.start(sid)
        return engine.session_view(sid)

    @app.post("/api/sessions/{sid}/answers", status_code=202)
    def answer(sid: str, body: AnswerIn) -> dict[str, Any]:
        engine.submit_answer(sid, body.text)
        return engine.session_view(sid)

    @app.post("/api/sessions/{sid}/end", status_code=202)
    def end(sid: str) -> dict[str, Any]:
        engine.end_early(sid)
        return engine.session_view(sid)

    @app.post("/api/sessions/{sid}/retry", status_code=202)
    def retry(sid: str) -> dict[str, Any]:
        engine.retry(sid)
        return engine.session_view(sid)

    @app.get("/api/sessions/{sid}/report")
    def report(sid: str) -> dict[str, Any]:
        return engine.report(sid)

    @app.delete("/api/sessions/{sid}", status_code=204)
    def delete(sid: str) -> None:
        engine._session(sid)  # 404 if missing
        if any(j["status"] == "running" for j in store.jobs(sid)):
            raise HTTPException(409, "A model job for this session is running; try again shortly.")
        store.delete_session(sid)

    return app


app = create_app()
