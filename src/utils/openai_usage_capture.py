from __future__ import annotations

import atexit
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows uses the process lock
    fcntl = None  # type: ignore[assignment]
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


_PATCHED = False
_LOCK = threading.Lock()


def _usage_jsonl_path() -> Path | None:
    raw = os.getenv("RTLSTRATEGIST_BASELINE_USAGE_JSONL")
    return Path(raw) if raw else None


def _summary_json_path() -> Path | None:
    raw = os.getenv("RTLSTRATEGIST_BASELINE_USAGE_SUMMARY_JSON")
    return Path(raw) if raw else None


def _usage_value(usage: Any, name: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get(name, 0) or 0)
    return int(getattr(usage, name, 0) or 0)


def _record_response(resp: Any, kwargs: dict[str, Any], *, status: str = "succeeded", error: str | None = None) -> None:
    path = _usage_jsonl_path()
    if path is None:
        return
    usage = getattr(resp, "usage", None)
    prompt = _usage_value(usage, "prompt_tokens")
    completion = _usage_value(usage, "completion_tokens")
    model = str(kwargs.get("model") or getattr(resp, "model", None) or "unknown")
    row = {
        "schema": "rtlstrategist.usage_event.v1",
        "operation_id": str(kwargs.get("operation_id") or uuid.uuid4().hex),
        "ts": time.time(),
        "model": model,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "usage_status": "known" if usage is not None else "unknown",
        "status": status,
    }
    if error:
        row["error"] = error[-2000:]
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def summarise_usage_jsonl(path: Path) -> dict[str, Any]:
    by_model: dict[str, dict[str, int]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            model = str(row.get("model") or "unknown")
            bucket = by_model.setdefault(model, {"prompt": 0, "completion": 0, "calls": 0, "unknown_usage": 0})
            bucket["prompt"] += int(row.get("prompt_tokens", row.get("prompt", 0)) or 0)
            bucket["completion"] += int(row.get("completion_tokens", row.get("completion", 0)) or 0)
            bucket["calls"] += 1
            if row.get("usage_status") == "unknown":
                bucket["unknown_usage"] += 1
    return {"by_model": by_model}


def write_summary() -> None:
    usage_path = _usage_jsonl_path()
    summary_path = _summary_json_path()
    if usage_path is None or summary_path is None:
        return
    summary = summarise_usage_jsonl(usage_path)
    if not summary["by_model"]:
        return
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{summary_path.name}.", dir=str(summary_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_name, summary_path)
        temp_name = None
    finally:
        if temp_name:
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def patch_openai_usage_capture() -> bool:
    global _PATCHED
    with _LOCK:
        if _PATCHED:
            return True
        if _usage_jsonl_path() is None:
            return False
        try:
            from openai.resources.chat import completions as chat_completions
        except Exception:
            return False

        orig_sync = chat_completions.Completions.create

        def wrapped_sync(self, *args, **kwargs):
            try:
                resp = orig_sync(self, *args, **kwargs)
            except Exception as exc:
                _record_response(None, kwargs, status="unknown", error=f"{type(exc).__name__}: {exc}")
                raise
            _record_response(resp, kwargs)
            return resp

        chat_completions.Completions.create = wrapped_sync

        try:
            orig_async = chat_completions.AsyncCompletions.create

            async def wrapped_async(self, *args, **kwargs):
                try:
                    resp = await orig_async(self, *args, **kwargs)
                except Exception as exc:
                    _record_response(None, kwargs, status="unknown", error=f"{type(exc).__name__}: {exc}")
                    raise
                _record_response(resp, kwargs)
                return resp

            chat_completions.AsyncCompletions.create = wrapped_async
        except Exception:
            pass

        atexit.register(write_summary)
        _PATCHED = True
        return True
