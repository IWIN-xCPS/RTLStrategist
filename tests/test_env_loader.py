"""Unit tests for src/utils/env.py."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.utils.env import load_dotenv


def test_load_dotenv_sets_keys(tmp_path: Path,
                                monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / ".env"
    p.write_text("FOO=bar\nBAZ=\"quoted value\"\n# comment\n\nQUX='single'\n")
    monkeypatch.delenv("FOO", raising=False)
    monkeypatch.delenv("BAZ", raising=False)
    monkeypatch.delenv("QUX", raising=False)

    written = load_dotenv(p)
    assert os.environ["FOO"] == "bar"
    assert os.environ["BAZ"] == "quoted value"
    assert os.environ["QUX"] == "single"
    assert "FOO" in written


def test_load_dotenv_does_not_override_existing(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / ".env"
    p.write_text("KEEP_ME=fromenv\n")
    monkeypatch.setenv("KEEP_ME", "preset")
    load_dotenv(p)
    assert os.environ["KEEP_ME"] == "preset"


def test_load_dotenv_override_flag(tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / ".env"
    p.write_text("REPLACE_ME=fromfile\n")
    monkeypatch.setenv("REPLACE_ME", "preset")
    load_dotenv(p, override=True)
    assert os.environ["REPLACE_ME"] == "fromfile"


def test_load_dotenv_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "nope.env") == {}
