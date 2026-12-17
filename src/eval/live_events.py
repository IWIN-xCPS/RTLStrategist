"""Append-only live eval event stream."""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LiveEventWriter:
    def __init__(self, run_root: Path | None, task_dir: Path | None = None) -> None:
        self.run_root = Path(run_root) if run_root is not None else None
        self.task_dir = Path(task_dir) if task_dir is not None else None
        self._lock = threading.Lock()
        self.run_id = os.getenv("RTLSTRATEGIST_RUN_ID") or uuid.uuid4().hex
        self._seq = 0
        self._paths: list[Path] = []
        if self.run_root is not None:
            self._paths.append(self.run_root / "live" / "events.jsonl")
        if self.task_dir is not None:
            self._paths.append(self.task_dir / "live" / "events.jsonl")

    @property
    def enabled(self) -> bool:
        return bool(self._paths)

    def emit(self, event: str, **payload: Any) -> None:
        if not self._paths:
            return
        with self._lock:
            self._seq += 1
            row = {
                "schema": "rtlstrategist.live_event.v1",
                "run_id": self.run_id,
                "seq": self._seq,
                "time_utc": now_utc(),
                "event": event,
                **payload,
            }
            line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
            for path in self._paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    if fcntl is not None:
                        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
                    if fcntl is not None:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

