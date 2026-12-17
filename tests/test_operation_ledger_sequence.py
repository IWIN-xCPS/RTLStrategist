import json
from types import SimpleNamespace

import pytest

from src.utils.operation_ledger import OperationLedger, guarded_call, response_hash


def _response() -> SimpleNamespace:
    return SimpleNamespace(
        id="response-1",
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


def test_operation_events_have_monotonic_sequences(tmp_path):
    path = tmp_path / "operations.jsonl"
    ledger = OperationLedger(path, run_id="sequence-test")
    prepared = ledger.begin(
        provider="test",
        model="model",
        request={"prompt": "hello"},
    )
    ledger.mark(prepared["operation_id"], "sent")
    ledger.mark(prepared["operation_id"], "succeeded", usage_status="known")

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["seq"] for row in rows] == [1, 2, 3]
    assert [row["status"] for row in rows] == ["prepared", "sent", "succeeded"]


def test_guarded_call_records_response_hash_and_usage(tmp_path):
    path = tmp_path / "operations.jsonl"
    ledger = OperationLedger(path, run_id="response-test")
    response = _response()

    observed = guarded_call(
        lambda: response,
        provider="test",
        model="model",
        request={"prompt": "hello"},
        ledger=ledger,
    )

    assert observed is response
    row = next(iter(ledger.records().values()))
    assert row["status"] == "succeeded"
    assert row["usage_status"] == "known"
    assert row["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert row["response_sha256"] == response_hash(response)
    assert row["cost_status"] == "not_applicable_local"
    assert row["quota_preflight"] == "local_model_no_provider_quota"
    assert row["price_source"] is None


def test_guarded_call_records_remote_cost_and_quota_provenance(tmp_path):
    ledger = OperationLedger(tmp_path / "operations.jsonl", run_id="remote-test")
    guarded_call(
        lambda: _response(),
        provider="openai-compatible",
        model="remote-model",
        request={"prompt": "hello"},
        ledger=ledger,
        cost_status="estimated_published_rate",
        quota_preflight="provider_usage_receipt",
        price_source="https://example.invalid/prices",
    )

    row = next(iter(ledger.records().values()))
    assert row["cost_status"] == "estimated_published_rate"
    assert row["quota_preflight"] == "provider_usage_receipt"
    assert row["price_source"] == "https://example.invalid/prices"


def test_guarded_call_records_provenance_on_failure(tmp_path):
    ledger = OperationLedger(tmp_path / "operations.jsonl", run_id="failure-test")

    def fail():
        raise ValueError("bad request")

    with pytest.raises(ValueError, match="bad request"):
        guarded_call(
            fail,
            provider="openai-compatible",
            model="remote-model",
            request={"prompt": "hello"},
            ledger=ledger,
            cost_status="estimated_published_rate",
            quota_preflight="provider_usage_receipt",
            price_source="https://example.invalid/prices",
        )

    row = next(iter(ledger.records().values()))
    assert row["status"] == "failed"
    assert row["cost_status"] == "estimated_published_rate"
    assert row["quota_preflight"] == "provider_usage_receipt"
    assert row["price_source"] == "https://example.invalid/prices"


def test_guarded_call_allow_local_retry_only_for_local_records(tmp_path):
    from src.utils.operation_ledger import UnknownOperationError

    ledger = OperationLedger(tmp_path / "operations.jsonl", run_id="local-retry-test")

    def timeout_fn():
        raise TimeoutError("local timeout")

    with pytest.raises(TimeoutError):
        guarded_call(
            timeout_fn,
            provider="openai-compatible",
            model="Qwen/Qwen2.5-Coder-14B-Instruct",
            request={"prompt": "local"},
            ledger=ledger,
            cost_status="not_applicable_local",
            quota_preflight="local_model_no_provider_quota",
        )

    # Strict default still blocks retry
    with pytest.raises(UnknownOperationError):
        guarded_call(
            lambda: _response(),
            provider="openai-compatible",
            model="Qwen/Qwen2.5-Coder-14B-Instruct",
            request={"prompt": "local"},
            ledger=ledger,
            allow_local_retry=False,
        )

    # Local loopback opt-in allows safe retry
    resp = guarded_call(
        lambda: _response(),
        provider="openai-compatible",
        model="Qwen/Qwen2.5-Coder-14B-Instruct",
        request={"prompt": "local"},
        ledger=ledger,
        allow_local_retry=True,
    )
    assert resp.id == "response-1"

    # Paid remote operations remain strictly blocked even if allow_local_retry=True
    with pytest.raises(TimeoutError):
        guarded_call(
            timeout_fn,
            provider="openai-compatible",
            model="gpt-4o-mini",
            request={"prompt": "paid"},
            ledger=ledger,
            cost_status="estimated_published_rate",
            quota_preflight="provider_usage_receipt",
            allow_local_retry=True,
        )
    with pytest.raises(UnknownOperationError):
        guarded_call(
            lambda: _response(),
            provider="openai-compatible",
            model="gpt-4o-mini",
            request={"prompt": "paid"},
            ledger=ledger,
            cost_status="estimated_published_rate",
            quota_preflight="provider_usage_receipt",
            allow_local_retry=True,
        )
