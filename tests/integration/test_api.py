"""HTTP API against real PostgreSQL and Redis. Runs are driven in-process; enqueueing is
recorded instead of sent to Celery (``test_worker.py`` covers the real worker)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import redis
from fastapi.testclient import TestClient

from agent_runner.agent.executor import RunExecutor
from agent_runner.api.app import app, get_enqueue, get_publisher
from agent_runner.config import get_settings
from agent_runner.db import get_readonly_engine, get_session_factory
from agent_runner.events import RedisEventPublisher, channel
from agent_runner.llm.fake import InMemoryScriptStore, ScriptedModelClient
from tests.helpers import RecordingEnqueue, unique_goal, wait_for

pytestmark = pytest.mark.usefixtures("database")


@pytest.fixture
def redis_client() -> Iterator[redis.Redis]:
    client = redis.Redis.from_url(get_settings().redis_url)
    yield client
    client.close()


@pytest.fixture
def enqueue() -> RecordingEnqueue:
    return RecordingEnqueue()


@pytest.fixture
def client(enqueue: RecordingEnqueue, redis_client: redis.Redis) -> Iterator[TestClient]:
    app.dependency_overrides[get_enqueue] = lambda: enqueue
    app.dependency_overrides[get_publisher] = lambda: RedisEventPublisher(redis_client)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def store() -> InMemoryScriptStore:
    return InMemoryScriptStore()


@pytest.fixture
def executor(store: InMemoryScriptStore, redis_client: redis.Redis) -> RunExecutor:
    return RunExecutor(
        settings=get_settings(),
        session_factory=get_session_factory(),
        model_client=ScriptedModelClient(store),
        events=RedisEventPublisher(redis_client),
        readonly_engine=get_readonly_engine(),
    )


def create(client: TestClient, **body: Any) -> dict[str, Any]:
    response = client.post("/runs", json=body)
    assert response.status_code == 201, response.text
    data: dict[str, Any] = response.json()
    return data


def parse_sse(raw: str) -> list[tuple[str, Any]]:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


def test_health_and_tools(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    tools = {tool["name"]: tool for tool in client.get("/tools").json()}
    assert set(tools) == {"describe_schema", "sql_query", "http_get", "create_ticket"}
    assert tools["create_ticket"]["requires_approval"] is True
    assert tools["sql_query"]["requires_approval"] is False
    assert tools["sql_query"]["input_schema"]["required"] == ["sql"]


def test_create_and_read_a_run(client: TestClient, enqueue: RecordingEnqueue) -> None:
    run = create(client, goal="How many customers?", tools=["sql_query"], max_steps=5)
    assert run["status"] == "queued"
    assert run["model_backend"] == "fake"
    assert run["max_steps"] == 5
    assert run["timeout_seconds"] == get_settings().default_run_timeout_seconds
    assert run["steps"] == []
    assert enqueue.calls == [uuid.UUID(run["id"])]

    fetched = client.get(f"/runs/{run['id']}").json()
    assert fetched["id"] == run["id"]
    assert fetched["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    listed = client.get("/runs", params={"status": "queued"}).json()
    assert run["id"] in [item["id"] for item in listed]
    assert all(item["steps"] is None for item in listed)


@pytest.mark.parametrize(
    "body",
    [
        {"goal": "x", "tools": ["rm_rf"]},
        {"goal": "x", "tools": []},
        {"goal": "", "tools": ["sql_query"]},
        {"goal": "x", "tools": ["sql_query"], "max_steps": 10_000},
        {"goal": "x", "tools": ["sql_query"], "max_steps": 0},
        {"goal": "x", "tools": ["sql_query"], "timeout_seconds": 10**9},
        {"goal": "x", "tools": ["sql_query"], "model": "something-else"},
    ],
)
def test_invalid_runs_are_rejected(
    client: TestClient, enqueue: RecordingEnqueue, body: dict[str, Any]
) -> None:
    assert client.post("/runs", json=body).status_code == 422
    assert enqueue.calls == []


def test_unknown_runs(client: TestClient) -> None:
    missing = uuid.uuid4()
    assert client.get(f"/runs/{missing}").status_code == 404
    assert client.post(f"/runs/{missing}/cancel").status_code == 404
    assert client.post(f"/runs/{missing}/approve").status_code == 404
    assert client.get(f"/runs/{missing}/events").status_code == 404
    assert client.get("/runs/not-a-uuid").status_code == 422


def test_cancel(client: TestClient) -> None:
    run = create(client, goal=unique_goal("cancel"), tools=["sql_query"])
    response = client.post(f"/runs/{run['id']}/cancel")
    assert response.status_code == 202
    assert response.json()["status"] == "cancelled"
    assert client.post(f"/runs/{run['id']}/cancel").status_code == 409


def test_approve_and_reject_over_http(
    client: TestClient,
    executor: RunExecutor,
    store: InMemoryScriptStore,
    enqueue: RecordingEnqueue,
) -> None:
    ticket = {"type": "tool_use", "name": "create_ticket", "input": {"title": "t", "body": "b"}}
    goal = unique_goal("approve over http")
    store.register(goal, [{"content": [ticket]}, {"content": [ticket]}, {"content": []}])
    run = create(client, goal=goal, tools=["create_ticket"])
    run_id = uuid.UUID(run["id"])
    assert client.post(f"/runs/{run_id}/approve").status_code == 409  # not paused yet

    executor.execute(run_id, "test-worker")
    paused = client.get(f"/runs/{run_id}").json()
    assert paused["status"] == "awaiting_approval"
    assert paused["pending_approval"]["tool_name"] == "create_ticket"
    assert paused["pending_approval"]["input"] == {"title": "t", "body": "b"}

    approved = client.post(f"/runs/{run_id}/approve", json={"reason": "looks fine"})
    assert approved.status_code == 202
    assert approved.json()["status"] == "queued"
    assert enqueue.calls.count(run_id) == 2

    executor.execute(run_id, "test-worker")  # runs the ticket, pauses on the second call
    rejected = client.post(f"/runs/{run_id}/reject")  # the body is optional
    assert rejected.status_code == 202

    executor.execute(run_id, "test-worker")
    final = client.get(f"/runs/{run_id}").json()
    assert final["status"] == "succeeded"
    calls = [step for step in final["steps"] if step["kind"] == "tool_call"]
    assert [call["approval"] for call in calls] == ["approved", "rejected"]
    assert [call["is_error"] for call in calls] == [False, True]
    assert "no reason given" in calls[1]["result"]


def test_sse_for_a_finished_run_sends_a_snapshot_and_ends(client: TestClient) -> None:
    run = create(client, goal=unique_goal("done"), tools=["sql_query"])
    client.post(f"/runs/{run['id']}/cancel")
    with client.stream("GET", f"/runs/{run['id']}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.read().decode())
    assert [name for name, _ in events] == ["snapshot", "end"]
    assert events[0][1]["status"] == "cancelled"


def test_sse_streams_live_progress_until_the_run_ends(
    client: TestClient, executor: RunExecutor, redis_client: redis.Redis
) -> None:
    run = create(client, goal=unique_goal("Top products"), tools=["describe_schema", "sql_query"])
    run_id = uuid.UUID(run["id"])
    received: dict[str, str] = {}

    def listen() -> None:
        with client.stream("GET", f"/runs/{run_id}/events") as response:
            received["body"] = response.read().decode()

    listener = threading.Thread(target=listen)
    listener.start()

    def subscribed() -> bool:
        counts = dict(redis_client.pubsub_numsub(channel(run_id)))
        return int(counts.get(channel(run_id).encode(), 0)) > 0

    wait_for(subscribed, timeout=10)
    started = time.monotonic()
    executor.execute(run_id, "test-worker")
    listener.join(timeout=20)
    assert not listener.is_alive()
    assert time.monotonic() - started < 20

    events = parse_sse(received["body"])
    names = [name for name, _ in events]
    assert names[0] == "snapshot"
    assert names[-1] == "end"
    assert events[-1][1] == {"status": "succeeded"}
    assert names.count("step.created") == 5
    assert "step.updated" in names
    statuses = [data["run"]["status"] for name, data in events if name == "run.status"]
    assert statuses[0] == "running"
    assert statuses[-1] == "succeeded"
    tool_names = [
        data["step"]["tool_name"]
        for name, data in events
        if name == "step.created" and data["step"]["kind"] == "tool_call"
    ]
    assert tool_names == ["describe_schema", "sql_query"]
