"""Tests for SVAWriterAgent dynamic HTTP timeout configuration."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx

from src.utils.operation_ledger import request_hash
from src.workers.designer import candidate_http_deadline
from src.workers.sva_writer import SVAWriterAgent, _httpx_timeout


class _DummyCompletions:
    def __init__(self, recorded: list[dict], timeout: httpx.Timeout | None) -> None:
        self._recorded = recorded
        self._timeout = timeout

    def create(self, **kwargs):
        self._recorded.append({"timeout": self._timeout, "request": dict(kwargs)})
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="1. ```systemverilog\nassert property (1);\n```"
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class _ClientWithOptions:
    def __init__(self, recorded: list[dict], timeout: httpx.Timeout | None = None) -> None:
        self._recorded = recorded
        self._timeout = timeout
        self.chat = SimpleNamespace(completions=_DummyCompletions(recorded, timeout))

    def with_options(self, *, timeout: httpx.Timeout) -> "_ClientWithOptions":
        return _ClientWithOptions(self._recorded, timeout=timeout)


class _BareClient:
    def __init__(self, recorded: list[dict]) -> None:
        self._recorded = recorded
        self.chat = SimpleNamespace(completions=_DummyCompletions(recorded, None))


def test_sva_writer_timeout_default(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_OPENAI_TOTAL_TIMEOUT_SEC", raising=False)
    t = _httpx_timeout()
    assert t.read == 180.0
    assert t.connect == 10.0


def test_sva_writer_timeout_env_override_preserves_request_hash(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("RTLSTRATEGIST_HTTPX_OPENAI_TOTAL_TIMEOUT_SEC", raising=False)
    recorded: list[dict] = []
    with patch("src.workers.sva_writer.OpenAI", return_value=_ClientWithOptions(recorded)):
        agent = SVAWriterAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18806/v1")

    agent.from_spec("spec", "module top(input a, output b);")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", "600")
    agent.from_spec("spec", "module top(input a, output b);")

    assert len(recorded) == 2
    assert recorded[0]["timeout"].read == 180.0
    assert recorded[1]["timeout"].read == 600.0
    assert request_hash(recorded[0]["request"]) == request_hash(recorded[1]["request"])


def test_sva_writer_timeout_capped_by_candidate_deadline(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_TOTAL_TIMEOUT_SEC", "600")
    with candidate_http_deadline(12.5):
        t = _httpx_timeout()
    assert 0.01 <= t.read <= 12.6
    assert 0.01 <= t.write <= 12.6


def test_sva_writer_bare_client_without_with_options(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_HTTPX_READ_TIMEOUT_SEC", "600")
    recorded: list[dict] = []
    with patch("src.workers.sva_writer.OpenAI", return_value=_BareClient(recorded)):
        agent = SVAWriterAgent(model="Qwen/Qwen2.5-Coder-14B-Instruct", base_url="http://127.0.0.1:18806/v1")
    props = agent.from_spec("spec", "module top(input a, output b);")
    assert props == ["assert property (1);"]
    assert len(recorded) == 1
