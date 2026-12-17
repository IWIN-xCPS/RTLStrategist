"""Workspace containment checks for EDA temporary and resource paths."""
from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path


class WorkspaceViolation(PermissionError):
    """Raised when a path escapes the execution workspace."""


_CURRENT: ContextVar["WorkspacePolicy | None"] = ContextVar(
    "rtlstrategist_workspace_policy", default=None
)


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class WorkspacePolicy:
    """Rooted read/write policy with symlink escape detection."""

    def __init__(self, root: str | Path, *, read_roots: tuple[str | Path, ...] = ()) -> None:
        self.root = Path(root).expanduser().resolve()
        self.read_roots = tuple(Path(p).expanduser().resolve() for p in read_roots)
        self.root.mkdir(parents=True, exist_ok=True)

    def _check_symlinks(self, original: Path, resolved: Path, *, write: bool = False) -> None:
        allowed_roots = (self.root,) if write else (self.root, *self.read_roots)
        matched_root = next((r for r in allowed_roots if _under(resolved, r)), None)
        if matched_root is None:
            raise WorkspaceViolation(f"path escapes workspace: {original}")
        parts = list(original.parts)
        probe = Path(parts[0]) if parts else original
        for part in parts[1:]:
            probe = probe / part
            if probe.is_symlink():
                probe_resolved = probe.resolve(strict=False)
                # Permit OS/parent symlinks leading into the root (e.g., macOS /var -> /private/var).
                if _under(matched_root, probe_resolved):
                    continue
                if not any(_under(probe_resolved, r) for r in allowed_roots):
                    raise WorkspaceViolation(f"symlink escapes workspace: {probe}")

    def resolve(self, path: str | Path, *, write: bool = False) -> Path:
        original = Path(path).expanduser()
        resolved = original.resolve(strict=False)
        self._check_symlinks(original, resolved, write=write)
        if write and not _under(resolved, self.root):
            raise WorkspaceViolation(f"write path is outside workspace: {path}")
        return resolved

    def temp_root(self, configured: str | Path | None = None) -> Path:
        candidate = Path(configured).expanduser() if configured else self.root / "runs" / "tmp" / "eda"
        return self.resolve(candidate, write=True)

    def resource(self, path: str | Path) -> Path:
        return self.resolve(path, write=False)

    def child(self, root: str | Path) -> "WorkspacePolicy":
        child = self.resolve(root, write=True)
        return WorkspacePolicy(child, read_roots=self.read_roots)


def current_workspace_policy() -> WorkspacePolicy | None:
    return _CURRENT.get()


def policy_from_env(default_root: str | Path | None = None) -> WorkspacePolicy | None:
    raw = os.getenv("RTLSTRATEGIST_WORKSPACE_ROOT")
    if raw:
        return WorkspacePolicy(raw)
    if default_root is not None and os.getenv("RTLSTRATEGIST_ENFORCE_WORKSPACE_POLICY") == "1":
        return WorkspacePolicy(default_root)
    return None


class workspace_scope:
    def __init__(self, policy: WorkspacePolicy | None) -> None:
        self.policy = policy
        self.token = None

    def __enter__(self):
        self.token = _CURRENT.set(self.policy)
        return self.policy

    def __exit__(self, exc_type, exc, tb):
        if self.token is not None:
            _CURRENT.reset(self.token)
        return False

