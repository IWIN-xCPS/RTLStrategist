"""FormalVerifierAgent: SymbiYosys (sby) bounded model checking and induction wrapper.

Concatenates candidate RTL with SVA properties into design.sv and executes `sby`.
Returns an error_msg cleanly when `sby` is unavailable on PATH.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.utils.subprocess_utils import (
    run_process_group,
    safe_cleanup_tempdir,
    scrub_sensitive_env,
)
from src.workers._tempdirs import managed_eda_tempdir


@dataclass
class CEX:
    property_name: str
    cycle: int
    signal_values: dict
    waveform_vcd: str


@dataclass
class BMCResult:
    proven: bool
    counterexamples: list[CEX] = field(default_factory=list)
    timed_out: list[str] = field(default_factory=list)
    log: str = ""
    error_msg: Optional[str] = None


_PASS_RE = re.compile(r"DONE\s*\(PASS,\s*rc=0\)|Status:\s*PASSED", re.IGNORECASE)


def _sby_command() -> list[str] | None:
    """Return an sby command with a Python version compatible with modern SBY."""
    executable = shutil.which("sby")
    if not executable:
        return None
    if os.name == "nt" or Path(executable).suffix.lower() in {".bat", ".cmd", ".exe"}:
        return [executable]
    try:
        first_line = Path(executable).read_bytes().splitlines()[0].lower()
    except (OSError, IndexError):
        first_line = b""
    if b"python" not in first_line:
        return [executable]
    if sys.version_info >= (3, 9):
        return [sys.executable, executable]
    for name in ("python3.13", "python3.12", "python3.11", "python3.10", "python3.9"):
        interpreter = shutil.which(name)
        if interpreter:
            return [interpreter, executable]
    return [executable]
_FAIL_RE = re.compile(r"DONE\s*\(FAIL,\s*rc=\d+\)|Status:\s*FAILED", re.IGNORECASE)
_TIMEOUT_RE = re.compile(r"Status:\s*TIMEOUT|DONE\s*\(TIMEOUT", re.IGNORECASE)
_ASSERT_FAIL_RE = re.compile(
    r"Assert failed in \S+:\s*(\S+)|engine_\d+:\s*Assert failed in \S+:\s*(\S+)",
    re.IGNORECASE,
)
_STEP_RE = re.compile(r"reached\s+(?:after\s+)?(\d+)\s+steps?|trace_step\s*=?\s*(\d+)", re.IGNORECASE)


def _build_sby(mode: str, depth: int, timeout_sec: int) -> str:
    if mode not in {"bmc", "prove"}:
        raise ValueError(f"unsupported formal mode: {mode!r}")
    if type(depth) is not int or not (1 <= depth <= 1000):
        raise ValueError(f"invalid formal depth: {depth!r}")
    if type(timeout_sec) is not int or not (1 <= timeout_sec <= 3600):
        raise ValueError(f"invalid formal timeout_sec: {timeout_sec!r}")
    return (
        "[options]\n"
        f"mode {mode}\n"
        f"depth {depth}\n"
        f"timeout {timeout_sec}\n"
        "\n"
        "[engines]\n"
        "smtbmc z3\n"
        "\n"
        "[script]\n"
        "read -formal design.sv\n"
        "prep -auto-top\n"
        "\n"
        "[files]\n"
        "design.sv\n"
    )


def _sby_env() -> dict[str, str]:
    env = scrub_sensitive_env()
    py_dir = str(Path(sys.executable).parent)
    old_path = env.get("PATH", "")
    env["PATH"] = py_dir if not old_path else f"{py_dir}{os.pathsep}{old_path}"
    return env


def _strip_sv_comments_preserving_len(text: str) -> str:
    def _blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\r\n]", " ", m.group(0))

    no_block = re.sub(r"/\*.*?\*/", _blank, str(text or ""), flags=re.S)
    return re.sub(r"//[^\r\n]*", _blank, no_block)


def _inject_sva_into_rtl(rtl: str, sva: str) -> str:
    base = str(rtl or "")
    sva_text = str(sva or "").strip()
    if not sva_text:
        return base + "\n"
    if re.search(r"^\s*(?:module|checker|bind)\b", sva_text, re.M):
        return base + "\n" + sva_text + "\n"
    cleaned = _strip_sv_comments_preserving_len(base)
    matches = list(re.finditer(r"\bendmodule\b", cleaned))
    if not matches:
        return base + "\n" + sva_text + "\n"
    target = matches[-1]
    top_mod = re.search(r"\bmodule\s+(?:TopModule|top_module)\b", cleaned)
    if top_mod is not None:
        after_top = [m for m in matches if m.start() > top_mod.end()]
        if after_top:
            target = after_top[0]
    guarded = "\n`ifdef FORMAL\n" + sva_text + "\n`endif\n"
    return base[:target.start()] + guarded + base[target.start():]


def _find_vcd(taskdir: Path) -> Optional[str]:
    for c in list(taskdir.glob("engine_*/trace*.vcd")) + list(taskdir.glob("engine_*/*.vcd")):
        if c.is_file():
            return str(c.resolve())
    return None


def _parse_log(log: str, taskdir: Optional[Path]) -> tuple[bool, list[CEX], list[str]]:
    """Parse (proven, cex_list, timed_out_list) from SymbiYosys output."""
    if _TIMEOUT_RE.search(log):
        return False, [], ["(unknown)"]

    if _FAIL_RE.search(log):
        prop_names: list[str] = []
        for m in _ASSERT_FAIL_RE.finditer(log):
            name = m.group(1) or m.group(2)
            if name and name not in prop_names:
                prop_names.append(name)
        if not prop_names:
            prop_names = ["(unknown)"]
        cycle = 0
        m = _STEP_RE.search(log)
        if m:
            cycle = int(m.group(1) or m.group(2) or 0)
        vcd = _find_vcd(taskdir) if taskdir else None
        cex_list = [
            CEX(
                property_name=n,
                cycle=cycle,
                signal_values={},
                waveform_vcd=vcd or "",
            )
            for n in prop_names
        ]
        return False, cex_list, []

    if _PASS_RE.search(log):
        return True, [], []

    # Ambiguous status in log: conservatively report unproven.
    return False, [], []


class FormalVerifierAgent:
    """SymbiYosys bounded model checking and k-induction wrapper."""

    def bmc(
        self,
        rtl: str,
        sva: str,
        depth: int = 20,
        timeout_sec: int = 300,
    ) -> BMCResult:
        return self._run("bmc", rtl, sva, depth, timeout_sec)

    def induction(
        self,
        rtl: str,
        sva: str,
        timeout_sec: int = 300,
    ) -> BMCResult:
        return self._run("prove", rtl, sva, depth=20, timeout_sec=timeout_sec)

    def _run(
        self,
        mode: str,
        rtl: str,
        sva: str,
        depth: int,
        timeout_sec: int,
    ) -> BMCResult:
        if mode not in {"bmc", "prove"}:
            raise ValueError(f"unsupported formal mode: {mode!r}")
        if type(depth) is not int or not (1 <= depth <= 1000):
            raise ValueError(f"invalid formal depth: {depth!r}")
        if type(timeout_sec) is not int or not (1 <= timeout_sec <= 3600):
            raise ValueError(f"invalid formal timeout_sec: {timeout_sec!r}")
        sby_command = _sby_command()
        if sby_command is None:
            return BMCResult(proven=False, error_msg="sby not on PATH")

        tempdir = None
        try:
            tempdir = managed_eda_tempdir("rtlstrategist_formal_")
            workdir = Path(tempdir.name)
            (workdir / "design.sv").write_text(_inject_sva_into_rtl(rtl, sva), encoding="utf-8")
            sby_path = workdir / "job.sby"
            sby_path.write_text(_build_sby(mode, depth, timeout_sec), encoding="utf-8")

            try:
                proc = run_process_group(
                    [*sby_command, "-f", "job.sby"],
                    cwd=workdir,
                    timeout=timeout_sec + 30,
                    env=_sby_env(),
                )
            except subprocess.TimeoutExpired:
                return BMCResult(
                    proven=False,
                    timed_out=["(wall-clock)"],
                    error_msg=f"sby wall timeout (>{timeout_sec + 30}s)",
                )

            log = proc.stdout + proc.stderr
            taskdir = workdir / "job"
            proven, cexs, timed = _parse_log(log, taskdir if taskdir.exists() else None)
            error_msg = None
            if proc.returncode != 0 and not proven and not cexs and not timed:
                tail = " ".join((log or "").strip().splitlines()[-3:])
                error_msg = f"sby failed with rc={proc.returncode}: {tail[:500]}"
            result = BMCResult(
                proven=proven,
                counterexamples=cexs,
                timed_out=timed,
                log=log,
                error_msg=error_msg,
            )
            if any(c.waveform_vcd and Path(c.waveform_vcd).is_file() for c in cexs):
                weakref.finalize(result, safe_cleanup_tempdir, tempdir)
                tempdir = None
            return result
        except Exception as e:
            return BMCResult(proven=False, error_msg=f"formal wrapper crash: {e!r}")
        finally:
            safe_cleanup_tempdir(tempdir)
