"""Persistent run lease, cursor and fencing records."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


class StaleRunError(RuntimeError):
    """Raised when an old process tries to write after lease replacement."""


class RunLedger:
    schema = "rtlstrategist.run_ledger.v1"

    def __init__(self, path: str | Path, *, run_id: str | None = None, version: str = "") -> None:
        self.path = Path(path)
        self.run_id = run_id or uuid.uuid4().hex
        self.instance_id = uuid.uuid4().hex
        self.version = version
        self.fencing_token = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._seq = 0
        self._state: dict[str, Any] = {}

    def _flock_ctx(self):
        class _Guard:
            def __init__(self, path: Path) -> None:
                self.lock_path = path.with_suffix(path.suffix + ".lock")
                self.fh = None

            def __enter__(self):
                if fcntl is None:
                    return self
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                self.fh = self.lock_path.open("a+", encoding="utf-8")
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
                return self

            def __exit__(self, *_exc):
                if self.fh is not None:
                    try:
                        fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        self.fh.close()
                        self.fh = None

        return _Guard(self.path)

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return {}
        if not raw.strip():
            return {}
        try:
            value = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise StaleRunError(f"corrupt run ledger {self.path}: {exc}") from exc
        if not isinstance(value, dict):
            raise StaleRunError(f"corrupt run ledger {self.path}: expected JSON object")
        return value

    def _write(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False, indent=2, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(name, self.path)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass

    def acquire(self, *, entry: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock, self._flock_ctx():
            state = self._read()
            self._seq = int(state.get("seq", 0) or 0) + 1
            state = {
                "schema": self.schema,
                "run_id": self.run_id,
                "instance_id": self.instance_id,
                "version": self.version,
                "fencing_token": self.fencing_token,
                "seq": self._seq,
                "status": "running",
                "entry": entry,
                "cursor": 0,
                "started_at": time.time(),
                "metadata": metadata or {},
            }
            self._state = state
            self._write(state)
            return dict(state)

    def append(self, event: str, *, cursor: int | None = None, **payload: Any) -> dict[str, Any]:
        with self._lock, self._flock_ctx():
            current = self._read()
            if current.get("fencing_token") not in {None, self.fencing_token}:
                raise StaleRunError("run lease was replaced by a newer instance")
            self._seq = max(self._seq, int(current.get("seq", 0) or 0)) + 1
            state = dict(current or self._state)
            state.update({"seq": self._seq, "last_event": event, "last_event_at": time.time()})
            if event in {"succeeded", "failed", "unknown", "cancelled"}:
                state["status"] = event
            elif isinstance(payload.get("status"), str) and payload["status"] in {"succeeded", "failed", "unknown", "cancelled"}:
                state["status"] = payload["status"]
            if cursor is not None:
                state["cursor"] = int(cursor)
            state.setdefault("events", [])
            events = list(state["events"])
            events.append({"seq": self._seq, "event": event, "cursor": state.get("cursor"), **payload})
            state["events"] = events[-1000:]
            self._state = state
            self._write(state)
            return dict(state)

    def checkpoint(self, cursor: int, **payload: Any) -> dict[str, Any]:
        return self.append("checkpoint", cursor=cursor, **payload)

    def close(self, status: str, **payload: Any) -> dict[str, Any]:
        if status not in {"succeeded", "failed", "unknown", "cancelled"}:
            raise ValueError(f"invalid terminal run status: {status}")
        # The terminal status is the event itself.  Do not pass a second
        # ``event`` field through payload because it would overwrite the
        # durable terminal event and leave the ledger marked ``running``.
        payload.pop("event", None)
        return self.append(status, **payload)

