from __future__ import annotations

import os
import tempfile
from pathlib import Path

from src.workflow_runtime.workspace import current_workspace_policy


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def managed_eda_tempdir(prefix: str) -> tempfile.TemporaryDirectory[str]:
    configured = os.getenv("RTLSTRATEGIST_EDA_TMPDIR")
    policy = current_workspace_policy()
    if policy is not None:
        root = policy.temp_root(configured)
    elif configured:
        candidate = Path(configured).expanduser().resolve()
        repo_root = _repo_root()
        if candidate == repo_root:
            root = repo_root / "runs" / "tmp" / "eda"
        else:
            root = candidate
    else:
        root = Path(tempfile.gettempdir()) / "rtlstrategist_eda"
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(root))
