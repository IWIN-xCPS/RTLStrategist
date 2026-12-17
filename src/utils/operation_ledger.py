"""Durable identity and outcome tracking for external model operations.

The ledger assigns each request an ID before dispatch. If a failure leaves
the remote outcome unknown, the ledger records ``unknown`` and blocks
automatic retries for that request fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows uses the process lock
    fcntl = None  # type: ignore[assignment]


_CURRENT: ContextVar["OperationLedger | None"] = ContextVar(
    "rtlstrategist_operation_ledger", default=None
)


class UnknownOperationError(RuntimeError):
    """Raised when an operation may have executed and must be reconciled."""


def _strip_transient_request_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_transient_request_fields(v)
            for k, v in obj.items()
            if k not in {"timeout", "read_timeout", "write_timeout", "connect_timeout"}
        }
    if isinstance(obj, list):
        return [_strip_transient_request_fields(v) for v in obj]
    return obj


def request_hash(request: Any) -> str:
    payload = json.dumps(
        _strip_transient_request_fields(request),
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def response_bytes(response: Any) -> bytes:
    if hasattr(response, "model_dump"):
        try:
            payload = response.model_dump(mode="json")
        except TypeError:
            payload = response.model_dump()
    else:
        payload = response
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")
    ).encode("utf-8")


def response_hash(response: Any) -> str:
    return hashlib.sha256(response_bytes(response)).hexdigest()


def _usage_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        prompt = int(usage.get("prompt_tokens", usage.get("prompt", 0)) or 0)
        completion = int(usage.get("completion_tokens", usage.get("completion", 0)) or 0)
        total = int(usage.get("total_tokens", prompt + completion) or 0)
    else:
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", prompt + completion) or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
    }


def _is_unknown_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if "timeout" in name or "connection" in name or "transport" in name:
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status >= 500


class OperationLedger:
    """Append-only operation ledger with a folded in-memory index."""

    schema = "rtlstrategist.operation_ledger.v1"

    def __init__(self, path: str | Path | None = None, *, run_id: str | None = None) -> None:
        self.path = Path(path) if path else None
        self.run_id = run_id or os.getenv("RTLSTRATEGIST_RUN_ID") or uuid.uuid4().hex
        self.instance_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._seq = 0
        self._latest: dict[str, dict[str, Any]] = {}
        self._load()

    @classmethod
    def from_env(cls, *, run_id: str | None = None) -> "OperationLedger | None":
        raw = os.getenv("RTLSTRATEGIST_OPERATION_LEDGER_PATH")
        return cls(raw, run_id=run_id) if raw else None

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            for line in self.path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                self._seq = max(self._seq, int(row.get("seq", 0) or 0))
                op_id = row.get("operation_id")
                if op_id:
                    self._latest[str(op_id)] = row
        except (OSError, ValueError, TypeError):
            # A corrupt ledger is a hard boundary for safe retries.  Keep the
            # object usable for diagnostics while refusing implicit retries.
            self._latest["__ledger_corrupt__"] = {"status": "unknown"}

    def _append(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            operation_id = str(row["operation_id"])
            previous = dict(self._latest.get(operation_id, {}))
            merged = dict(previous)
            merged.update(row)
            row = {
                **merged,
                "schema": self.schema,
                "seq": self._seq,
                "ts": time.time(),
                "run_id": self.run_id,
                "instance_id": self.instance_id,
            }
            self._latest[operation_id] = row
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def begin(
        self,
        *,
        provider: str,
        model: str,
        request: Any,
        operation_id: str | None = None,
        allow_local_retry: bool = False,
        cost_status: str = "unknown",
        quota_preflight: str | None = None,
        price_source: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if "__ledger_corrupt__" in self._latest:
                raise UnknownOperationError("operation ledger is corrupt; refusing implicit retry")
            fingerprint = request_hash(request)
            for row in self._latest.values():
                if row.get("request_hash") == fingerprint and row.get("status") in {"sent", "unknown"}:
                    if (
                        allow_local_retry
                        and row.get("cost_status") == "not_applicable_local"
                        and row.get("quota_preflight") == "local_model_no_provider_quota"
                    ):
                        continue
                    raise UnknownOperationError(
                        f"operation requires reconciliation before retry: {fingerprint}"
                    )
            op_id = operation_id or uuid.uuid4().hex
            row = {
                "operation_id": op_id,
                "idempotency_key": op_id,
                "provider": provider,
                "model": model,
                "request_hash": fingerprint,
                "status": "prepared",
                "usage_status": "unknown",
                "cost_status": cost_status,
                **({"quota_preflight": quota_preflight} if quota_preflight is not None else {}),
                **({"price_source": price_source} if price_source is not None else {}),
            }
            self._append(row)
            return row

    def mark(self, operation_id: str, status: str, **fields: Any) -> None:
        if status not in {"sent", "succeeded", "failed", "unknown", "reconciled"}:
            raise ValueError(f"invalid operation status: {status}")
        self._append({"operation_id": operation_id, "status": status, **fields})

    def records(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items() if not k.startswith("__")}

    @contextmanager
    def scope(self) -> Iterator["OperationLedger"]:
        token = _CURRENT.set(self)
        try:
            yield self
        finally:
            _CURRENT.reset(token)


def current_operation_ledger() -> OperationLedger | None:
    return _CURRENT.get()


def guarded_call(
    call: Callable[[], Any],
    *,
    provider: str,
    model: str,
    request: Any,
    ledger: OperationLedger | None = None,
    cost_status: str = "not_applicable_local",
    quota_preflight: str = "local_model_no_provider_quota",
    price_source: str | None = None,
    allow_local_retry: bool = False,
) -> Any:
    """Call a provider once and record a conservative terminal outcome."""
    active = ledger or current_operation_ledger()
    if active is None:
        return call()
    prepared = active.begin(
        provider=provider,
        model=model,
        request=request,
        allow_local_retry=allow_local_retry,
        cost_status=cost_status,
        quota_preflight=quota_preflight,
        price_source=price_source,
    )
    operation_id = str(prepared["operation_id"])
    active.mark(
        operation_id,
        "sent",
        cost_status=cost_status,
        quota_preflight=quota_preflight,
        price_source=price_source,
    )
    try:
        response = call()
    except Exception as exc:
        status = "unknown" if _is_unknown_error(exc) else "failed"
        active.mark(
            operation_id,
            status,
            error_type=type(exc).__name__,
            error=str(exc)[-2000:],
            cost_status=cost_status,
            quota_preflight=quota_preflight,
            price_source=price_source,
        )
        raise
    usage = getattr(response, "usage", None)
    usage_status = "known" if usage is not None else "unknown"
    active.mark(
        operation_id,
        "succeeded",
        usage_status=usage_status,
        usage=_usage_dict(usage),
        response_sha256=response_hash(response),
        cost_status=cost_status,
        quota_preflight=quota_preflight,
        price_source=price_source,
    )
    return response

