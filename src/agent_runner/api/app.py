"""HTTP API: create runs, inspect them, stream their progress, cancel, approve and reject."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

import redis.asyncio as aioredis
from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from agent_runner import services
from agent_runner.config import Settings, get_settings
from agent_runner.db import get_session_factory
from agent_runner.events import EventPublisher, RedisEventPublisher, channel
from agent_runner.models import TERMINAL_STATUSES, RunStatus
from agent_runner.schemas import Decision, RunCreate, RunView, ToolView
from agent_runner.tools.registry import TOOLS

log = logging.getLogger(__name__)

KEEPALIVE_SECONDS = 15.0


def get_sessions() -> sessionmaker[Session]:
    return get_session_factory()


def get_publisher() -> EventPublisher:
    from agent_runner.runtime import get_redis

    return RedisEventPublisher(get_redis())


def get_enqueue() -> Callable[[uuid.UUID], None]:
    from agent_runner.tasks import enqueue_run

    return enqueue_run


SessionsDep = Annotated[sessionmaker[Session], Depends(get_sessions)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
PublisherDep = Annotated[EventPublisher, Depends(get_publisher)]
EnqueueDep = Annotated[Callable[[uuid.UUID], None], Depends(get_enqueue)]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.model_backend == "fake":
        log.warning("MODEL_BACKEND=fake: new runs use the scripted fake model, not Claude")
    app.state.redis = aioredis.Redis.from_url(settings.redis_url)
    try:
        yield
    finally:
        await app.state.redis.aclose()


app = FastAPI(
    title="agent-runner",
    version="0.1.0",
    summary="Durable Claude tool-use runs on Celery.",
    lifespan=lifespan,
)


def _not_found(run_id: uuid.UUID) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"run {run_id} not found")


@app.get("/healthz")
async def healthz(request: Request, sessions: SessionsDep) -> dict[str, str]:
    def check_db() -> None:
        with sessions() as session:
            session.execute(text("SELECT 1"))

    await run_in_threadpool(check_db)
    await request.app.state.redis.ping()
    return {"status": "ok"}


@app.get("/tools")
def list_tools() -> list[ToolView]:
    return [
        ToolView(
            name=spec.name,
            description=spec.description,
            requires_approval=spec.requires_approval,
            input_schema=spec.definition()["input_schema"],
        )
        for spec in TOOLS.values()
    ]


@app.post("/runs", status_code=status.HTTP_201_CREATED)
def create_run(
    payload: RunCreate, sessions: SessionsDep, settings: SettingsDep, enqueue: EnqueueDep
) -> RunView:
    try:
        return services.create_run(sessions, settings, payload, enqueue)
    except services.InvalidRequestError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@app.get("/runs")
def list_runs(
    sessions: SessionsDep,
    run_status: Annotated[RunStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[RunView]:
    return services.list_runs(sessions, status=run_status, limit=limit)


@app.get("/runs/{run_id}")
def get_run(run_id: uuid.UUID, sessions: SessionsDep) -> RunView:
    try:
        return services.get_run(sessions, run_id)
    except services.RunNotFoundError as exc:
        raise _not_found(run_id) from exc


@app.post("/runs/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
def cancel_run(run_id: uuid.UUID, sessions: SessionsDep, events: PublisherDep) -> RunView:
    try:
        return services.cancel_run(sessions, events, run_id)
    except services.RunNotFoundError as exc:
        raise _not_found(run_id) from exc
    except services.ConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


def _decide(
    run_id: uuid.UUID,
    decision: Decision | None,
    *,
    approve: bool,
    sessions: sessionmaker[Session],
    events: EventPublisher,
    enqueue: Callable[[uuid.UUID], None],
) -> RunView:
    try:
        return services.decide(
            sessions,
            events,
            run_id,
            approve=approve,
            reason=decision.reason if decision else None,
            enqueue=enqueue,
        )
    except services.RunNotFoundError as exc:
        raise _not_found(run_id) from exc
    except services.ConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


@app.post("/runs/{run_id}/approve", status_code=status.HTTP_202_ACCEPTED)
def approve_run(
    run_id: uuid.UUID,
    sessions: SessionsDep,
    events: PublisherDep,
    enqueue: EnqueueDep,
    decision: Annotated[Decision | None, Body()] = None,
) -> RunView:
    return _decide(
        run_id, decision, approve=True, sessions=sessions, events=events, enqueue=enqueue
    )


@app.post("/runs/{run_id}/reject", status_code=status.HTTP_202_ACCEPTED)
def reject_run(
    run_id: uuid.UUID,
    sessions: SessionsDep,
    events: PublisherDep,
    enqueue: EnqueueDep,
    decision: Annotated[Decision | None, Body()] = None,
) -> RunView:
    return _decide(
        run_id, decision, approve=False, sessions=sessions, events=events, enqueue=enqueue
    )


def _sse(event: str, data: Any) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/runs/{run_id}/events")
async def run_events(
    run_id: uuid.UUID, request: Request, sessions: SessionsDep
) -> StreamingResponse:
    """Server-sent events: a ``snapshot`` of the run, then live ``run.status``, ``step.created``
    and ``step.updated`` events until the run reaches a terminal status."""
    pubsub = request.app.state.redis.pubsub()
    # Subscribe before reading the snapshot so no event falls between the two.
    await pubsub.subscribe(channel(run_id))
    try:
        snapshot = await run_in_threadpool(services.get_run, sessions, run_id)
    except services.RunNotFoundError as exc:
        await pubsub.aclose()
        raise _not_found(run_id) from exc

    async def stream() -> AsyncIterator[str]:
        try:
            yield _sse("snapshot", snapshot.model_dump(mode="json"))
            if snapshot.status in TERMINAL_STATUSES:
                yield _sse("end", {"status": snapshot.status})
                return
            while not await request.is_disconnected():
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True, timeout=KEEPALIVE_SECONDS
                )
                if message is None:
                    yield ": keepalive\n\n"
                    continue
                raw = message["data"]
                data = raw.decode() if isinstance(raw, bytes) else str(raw)
                event = json.loads(data)
                yield _sse(str(event.get("type", "message")), data)
                if event.get("type") == "run.status":
                    run_status = event.get("run", {}).get("status")
                    if run_status in TERMINAL_STATUSES:
                        yield _sse("end", {"status": run_status})
                        return
        finally:
            await pubsub.unsubscribe()
            await pubsub.aclose()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
