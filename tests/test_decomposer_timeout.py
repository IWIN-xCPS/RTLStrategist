"""Tests for DesignDecomposerAgent dynamic HTTP timeout configuration."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from src.utils.operation_ledger import request_hash
from src.workers.designer import candidate_http_deadline
from src.workers.planner import DesignDecomposerAgent, _decomposer_timeout


class _DummyCompletions:
    def __init__(self, recorded: list[dict], timeout: float | None) -> None:
        self._recorded = recorded
        self._timeout = timeout

    def create(self, **kwargs):
        self._recorded.append({"timeout": self._timeout, "request": dict(kwargs)})
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"submodules": [], "integration_strategy": "direct"}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class _ClientWithOptions:
    def __init__(self, recorded: list[dict], timeout: float | None = None) -> None:
        self._recorded = recorded
        self._timeout = timeout
        self.chat = SimpleNamespace(completions=_DummyCompletions(recorded, timeout))

    def with_options(self, *, timeout: float) -> "_ClientWithOptions":
        return _ClientWithOptions(self._recorded, timeout=timeout)


class _BareClient:
    def __init__(self, recorded: list[dict]) -> None:
        self._recorded = recorded
        self.chat = SimpleNamespace(completions=_DummyCompletions(recorded, None))


def test_decomposer_timeout_default(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", raising=False)
    assert _decomposer_timeout() == 360.0


def test_decomposer_timeout_env_override_preserves_request_hash(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", raising=False)
    recorded: list[dict] = []
    with patch("src.workers.planner.OpenAI", return_value=_ClientWithOptions(recorded, timeout=360.0)):
        agent = DesignDecomposerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18805/v1")

    agent.decompose("module top(input a, output b);")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", "600")
    agent.decompose("module top(input a, output b);")

    assert len(recorded) == 2
    assert recorded[0]["timeout"] == 360.0
    assert recorded[1]["timeout"] == 600.0
    assert request_hash(recorded[0]["request"]) == request_hash(recorded[1]["request"])


def test_decomposer_timeout_capped_by_candidate_deadline(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", "600")
    with candidate_http_deadline(12.5):
        timeout = _decomposer_timeout()
    assert 0.01 <= timeout <= 12.6


def test_decomposer_bare_client_without_with_options(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    recorded: list[dict] = []
    with patch("src.workers.planner.OpenAI", return_value=_BareClient(recorded)):
        agent = DesignDecomposerAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18805/v1")
    plan = agent.decompose("module top(input a, output b);")
    assert plan.integration_strategy == "direct"
    assert len(recorded) == 1
