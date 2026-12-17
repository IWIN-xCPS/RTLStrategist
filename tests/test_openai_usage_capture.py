from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


def test_openai_usage_capture_writes_and_summarises_jsonl(tmp_path: Path, monkeypatch) -> None:
    from src.utils import openai_usage_capture as cap

    usage_path = tmp_path / "usage.jsonl"
    monkeypatch.setenv("RTLSTRATEGIST_BASELINE_USAGE_JSONL", str(usage_path))

    resp = SimpleNamespace(
        model="gpt-4o-mini",
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
    )
    cap._record_response(resp, {"model": "gpt-4o-mini"})
    cap._record_response(resp, {"model": "gpt-4o-mini"})

    rows = [json.loads(line) for line in usage_path.read_text().splitlines()]
    assert len(rows) == 2
    summary = cap.summarise_usage_jsonl(usage_path)
    assert summary["by_model"]["gpt-4o-mini"]["prompt"] == 24
    assert summary["by_model"]["gpt-4o-mini"]["completion"] == 8
    assert summary["by_model"]["gpt-4o-mini"]["calls"] == 2
