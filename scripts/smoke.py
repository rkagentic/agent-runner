"""Smoke test for a running stack started with APP_ENV=dev and MODEL_BACKEND=fake.

Creates a run (the scripted fake model answers; no Claude call), follows its SSE stream until
the run ends, then checks the final state over the REST API. Standard library only:

    python3 scripts/smoke.py [http://localhost:8100]
"""

from __future__ import annotations

import json
import sys
import urllib.request
from typing import Any

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8100"


def call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(  # noqa: S310 - fixed local URL
        BASE + path, data=data, method=method, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
        return json.load(response)


def follow(run_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Read the run's SSE stream until the ``end`` event."""
    events: list[tuple[str, dict[str, Any]]] = []
    name = "message"
    url = f"{BASE}/runs/{run_id}/events"
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
        for raw in response:
            line = raw.decode().rstrip("\r\n")
            if line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                events.append((name, data))
                detail = data.get("run", data.get("step", data))
                summary = {k: detail.get(k) for k in ("status", "kind", "tool_name") if k in detail}
                print(f"  sse {name:<13} {json.dumps(summary)}")
                if name == "end":
                    break
    return events


def main() -> int:
    print("healthz:", call("GET", "/healthz"))
    run = call(
        "POST",
        "/runs",
        {
            "goal": "Which three products earned the most revenue?",
            "tools": ["describe_schema", "sql_query"],
            "max_steps": 5,
        },
    )
    print(f"created run {run['id']} ({run['status']}, model_backend={run['model_backend']})")
    if run["model_backend"] != "fake":
        print("refusing to continue: this smoke test is meant for MODEL_BACKEND=fake")
        return 1

    events = follow(run["id"])
    names = [name for name, _ in events]
    assert names[0] == "snapshot", names
    assert names[-1] == "end", names
    assert events[-1][1]["status"] == "succeeded", events[-1]
    assert "step.created" in names, "no live events arrived over pub/sub"

    final = call("GET", f"/runs/{run['id']}")
    calls = [step for step in final["steps"] if step["kind"] == "tool_call"]
    assert final["status"] == "succeeded", final.get("error")
    assert [c["tool_name"] for c in calls] == ["describe_schema", "sql_query"], calls
    assert all(c["status"] == "completed" and not c["is_error"] for c in calls), calls
    rows = json.loads(calls[1]["result"])["rows"]
    print(f"final: {final['status']}, steps_used={final['steps_used']}, usage={final['usage']}")
    print(f"top products (fictional data): {rows}")
    print(f"answer: {final['final_output']}")
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
