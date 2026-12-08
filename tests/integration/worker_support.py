"""Start and stop real Celery workers (subprocesses) for the worker tests."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import redis

from agent_runner.config import get_settings
from agent_runner.llm.fake import RedisScriptStore
from tests.helpers import load_run, wait_for

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class WorkerProcess:
    process: subprocess.Popen[bytes]
    log_path: Path

    @property
    def pid(self) -> int:
        return self.process.pid

    def log(self) -> str:
        return self.log_path.read_text(errors="replace")

    def log_tail(self, lines: int = 80) -> str:
        return "\n".join(self.log().splitlines()[-lines:])


def start_worker(directory: Path, *, beat: bool) -> WorkerProcess:
    """A prefork worker with one pool process, in its own process group."""
    name = f"test-{uuid.uuid4().hex[:6]}"
    log_path = directory / f"{name}.log"
    command = [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "agent_runner.celery_app:celery_app",
        "worker",
        "--pool=prefork",
        "--concurrency=1",
        "--loglevel=INFO",
        "-Q",
        get_settings().celery_queue,
        "-n",
        f"{name}@%h",
        "--without-gossip",
        "--without-mingle",
    ]
    if beat:
        command += ["--beat", f"--schedule={directory / f'{name}-beat-schedule'}"]
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group, so it can be killed as a whole
        )
    worker = WorkerProcess(process, log_path)
    try:
        wait_for(lambda: " ready." in worker.log() or process.poll() is not None, timeout=60)
    except AssertionError:
        stop_worker(worker)
        raise
    if process.poll() is not None:
        raise RuntimeError(f"worker exited during startup:\n{worker.log_tail()}")
    return worker


def stop_worker(worker: WorkerProcess) -> None:
    if worker.process.poll() is not None:
        return
    os.killpg(worker.pid, signal.SIGTERM)
    try:
        worker.process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid, signal.SIGKILL)
        worker.process.wait(timeout=10)


def kill_worker_group(worker: WorkerProcess) -> None:
    """SIGKILL the main process, the pool process and embedded beat at once."""
    os.killpg(worker.pid, signal.SIGKILL)
    worker.process.wait(timeout=10)


def executing_pid(run_id: uuid.UUID, worker: WorkerProcess) -> int:
    """The pool process currently holding the run's lease (owner is ``host:pid:task:nonce``)."""
    run, _ = load_run(run_id)
    assert run.lease_owner, "run has no lease holder"
    pid = int(run.lease_owner.split(":")[1])
    # Never signal anything outside the test worker's own process group.
    assert pid != os.getpid()
    assert os.getpgid(pid) == worker.pid, f"pid {pid} is not part of the test worker"
    return pid


def redis_client() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url)


def script_store() -> RedisScriptStore:
    return RedisScriptStore(redis_client())


def model_attempts(run_id: uuid.UUID, turn: int) -> int:
    raw: Any = redis_client().get(f"{RedisScriptStore.PREFIX}:attempts:{run_id}:{turn}")
    return int(raw or 0)
