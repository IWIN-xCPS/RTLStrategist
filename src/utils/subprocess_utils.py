"""Subprocess process-group execution and credential-scrubbing utilities."""
from __future__ import annotations

import inspect
import os
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Optional, Sequence

_ORIG_SUBPROCESS_RUN = subprocess.run


# Tool subprocesses do not need provider configuration or arbitrary host secrets.
_TOOL_ENV = frozenset({
    "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
    "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONDONTWRITEBYTECODE", "PYTHONUTF8",
    "VERILATOR_ROOT", "YOSYS_DATDIR", "SBY_ENGINE_PATH", "IVERILOG_ICONFIG",
    "COCOTB_REDUCED_LOG_FMT", "COCOTB_LOG_LEVEL", "RTLSTRATEGIST_CVDP_HARNESS_SEED",
})


def scrub_sensitive_env(env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Pass only the toolchain environment to untrusted child processes."""
    source = os.environ if env is None else env
    return {str(k): str(v) for k, v in source.items() if str(k).upper() in _TOOL_ENV}


def safe_cleanup_tempdir(tempdir: Optional[tempfile.TemporaryDirectory]) -> None:
    """Clean up the temporary directory and ignore OS errors such as file locks."""
    if tempdir is None:
        return
    try:
        tempdir.cleanup()
    except OSError:
        pass


def _kill_process_group(proc: subprocess.Popen) -> None:
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
    elif os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def run_process_group(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path | str] = None,
    env: Optional[Mapping[str, str]] = None,
    timeout: Optional[float] = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    """Run ``cmd`` in its own process group so timeouts reap all children."""
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        sig = inspect.signature(subprocess.run)
        accepts_env = (
            "env" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
        run_kwargs: dict = {
            "cwd": str(cwd) if cwd is not None else None,
            "capture_output": True,
            "text": text,
            "timeout": timeout,
        }
        if accepts_env and env is not None:
            run_kwargs["env"] = dict(env)
        return subprocess.run(list(cmd), **run_kwargs)

    kwargs: dict = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": text,
        **({"encoding": "utf-8", "errors": "replace"} if text else {}),
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
    elif os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(list(cmd), **kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc)
        try:
            tail_out, tail_err = proc.communicate(timeout=2)
        except Exception:
            tail_out, tail_err = None, None
        raise subprocess.TimeoutExpired(
            cmd=list(cmd),
            timeout=timeout or 0.0,
            output=tail_out if tail_out is not None else exc.output,
            stderr=tail_err if tail_err is not None else exc.stderr,
        ) from exc
    except BaseException:
        _kill_process_group(proc)
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
        raise
    return subprocess.CompletedProcess(
        args=list(cmd),
        returncode=proc.returncode,
        stdout=stdout or ("" if text else b""),
        stderr=stderr or ("" if text else b""),
    )
