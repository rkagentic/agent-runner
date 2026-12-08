"""Run leases: one worker at a time drives a run, and a heartbeat proves it is still alive."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import timedelta

from sqlalchemy import func, update
from sqlalchemy.orm import Session, sessionmaker

from agent_runner.db import session_scope
from agent_runner.models import Run

log = logging.getLogger(__name__)


class LeaseLostError(Exception):
    """Another worker took over the run (our lease expired and was reclaimed)."""


class LeaseKeeper:
    """Background thread that extends the lease and watches for cancellation.

    If the process dies, the heartbeats stop, the lease expires and the reaper (or a redelivered
    task) picks the run up again. If the lease is found to belong to someone else, ``lost`` is
    set and the loop stops at its next check without writing anything.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        run_id: uuid.UUID,
        owner: str,
        *,
        lease_seconds: float,
        interval_seconds: float,
        deadline_epoch: float,
    ) -> None:
        self._session_factory = session_factory
        self._run_id = run_id
        self._owner = owner
        self._lease = timedelta(seconds=lease_seconds)
        self._interval = interval_seconds
        self._deadline_epoch = deadline_epoch
        self._stop = threading.Event()
        self.lost = threading.Event()
        self.cancel_requested = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"lease-{run_id}", daemon=True)

    def __enter__(self) -> LeaseKeeper:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=self._interval + 5)

    def should_abort(self) -> bool:
        return (
            self.lost.is_set()
            or self.cancel_requested.is_set()
            or time.time() >= self._deadline_epoch
        )

    def check(self) -> None:
        if self.lost.is_set():
            raise LeaseLostError(f"lease on run {self._run_id} was lost")

    def beat(self) -> None:
        with session_scope(self._session_factory) as session:
            row = session.execute(
                update(Run)
                .where(Run.id == self._run_id, Run.lease_owner == self._owner)
                .values(lease_expires_at=func.now() + self._lease, heartbeat_at=func.now())
                .returning(Run.cancel_requested)
            ).first()
        if row is None:
            self.lost.set()
        elif row[0]:
            self.cancel_requested.set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.beat()
            except Exception:  # keep beating through transient database errors
                log.warning("heartbeat for run %s failed", self._run_id, exc_info=True)
            if self.lost.is_set():
                log.warning("lease on run %s lost", self._run_id)
                return
