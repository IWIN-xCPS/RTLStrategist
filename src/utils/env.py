"""Unified .env loader invoked once by CLI entrypoints before importing runtime modules.

Reads .env from the project root (gitignored) in KEY=VALUE format without overwriting
already-defined environment variables so CI/shell exports take precedence.
"""
from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def load_dotenv(path: Path | None = None, override: bool = False) -> dict[str, str]:
    """Load .env variables and return the key-value pairs written to os.environ."""
    import os
    cwd_env = Path.cwd() / ".env"
    p = path or (cwd_env if cwd_env.exists() else (project_root() / ".env"))
    if not p.exists():
        return {}

    try:
        from dotenv import dotenv_values  # type: ignore
        pairs = dotenv_values(p)
    except ImportError:
        pairs = _naive_parse(p)

    written: dict[str, str] = {}
    for k, v in pairs.items():
        if v is None:
            continue
        if not override and k in os.environ:
            continue
        os.environ[k] = v
        written[k] = v
    return written


def _naive_parse(p: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out
