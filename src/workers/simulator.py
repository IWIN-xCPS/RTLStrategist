"""SimulatorAgent: Verilator / Icarus Verilog execution wrapper.

Testbench verdict parsing precedence:
  1. VerilogEval-v2(-ext) style:
     - "Mismatches: K in N samples" -> pass_rate = (N - K) / N in [0, 1]
       (continuous signal for reward shaping; evaluation gate requires >= 1.0)
     - "First mismatch occurred at time" without summary -> 0.0
  2. Standard dev testbench style:
     - "SIMULATION PASSED" -> 1.0
     - "SIMULATION FAILED - K MISMATCHES DETECTED" -> 0.0
  3. RTLStrategist line-level markers: "PASS: <name>" / "FAIL: <reason>"
     - pass_rate = n_PASS / (n_PASS + n_FAIL)
  4. Unrecognized output -> pass_rate = 0.0 (zero returncode alone never passes).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from src.utils.subprocess_utils import (
    run_process_group,
    safe_cleanup_tempdir,
    scrub_sensitive_env,
)
from src.workers._tempdirs import managed_eda_tempdir


@dataclass
class SimResult:
    pass_rate: float
    failed_tests: list[str] = field(default_factory=list)
    error_msg: Optional[str] = None
    waveform_vcd: Optional[str] = None
    log: str = ""


_PASS_RE = re.compile(r"^\s*PASS:\s*(.*)$", re.MULTILINE)
_FAIL_RE = re.compile(r"^\s*FAIL:\s*(.*)$", re.MULTILINE)

# Standard VerilogEval golden testbench verdict markers
_FIRST_MISMATCH_RE = re.compile(r"First mismatch occurred at time", re.IGNORECASE)
_MISMATCHES_COUNT_RE = re.compile(
    r"Mismatches:\s*(\d+)\s+in\s+(\d+)\s+samples", re.IGNORECASE
)
# Alternative testbench verdict format (lacking the canonical "Mismatches:" line):
#   fail -> "Total mismatched samples is K out of N samples."
#   pass -> "No mismatched samples."
_TOTAL_MM_COUNT_RE = re.compile(
    r"Total mismatched samples is\s+(\d+)\s+out of\s+(\d+)\s+samples", re.IGNORECASE
)
_NO_MM_RE = re.compile(r"No mismatched samples", re.IGNORECASE)
# Standard simulation pass/fail banner style
# RTLLM golden TB style: mutually-exclusive final verdict
#   pass -> "===========Your Design Passed==========="
#   fail -> "===========Error===========" / "===========Failed==========="
_RTLLM_PASS_RE = re.compile(r"Your Design Passed", re.IGNORECASE)
_RTLLM_FAIL_RE = re.compile(r"={3,}\s*(?:Error|Failed)\s*={3,}", re.IGNORECASE)
_RTLLM_COMPLETED_FAIL_RE = re.compile(
    r"Test completed with\s+(\d+)\s*(?:/\s*(\d+)\s*)?failures?",
    re.IGNORECASE,
)
_SIM_PASSED_RE = re.compile(r"SIMULATION PASSED", re.IGNORECASE)
_SIM_FAILED_RE = re.compile(
    r"SIMULATION FAILED\s*-\s*(\d+)\s+MISMATCHES DETECTED", re.IGNORECASE
)
_AUX_PASS_RE = re.compile(r"^\s*AUX_PASS:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_AUX_FAIL_RE = re.compile(r"^\s*AUX_FAIL:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_PER_OUT_MM_RE = re.compile(
    r"(?:Hint:\s*)?Output\s+'(\w+)'\s+has\s+(\d+)\s+mismatches?", re.IGNORECASE
)


_TB_TOP_PREFER = ("tb", "testbench", "top", "stim_top", "stimulus", "test")

_DUMP_PRESENT_RE = re.compile(r"\$dump(file|vars)\b")

# Match the testbench's *instantiation* of the gen module to learn its expected type name:
#   "TopModule top_module1 (..."  →  type=TopModule
#   "top_module top_module1 (..."  →  type=top_module
_GEN_TYPE_FROM_TB_RE = re.compile(
    r"\b(TopModule|top_module)\s+top_module1\s*[\(\#]", re.IGNORECASE,
)


def _expected_gen_type(tb_text: str) -> Optional[str]:
    """Return the type-name (TopModule vs top_module) the TB expects to instantiate."""
    m = _GEN_TYPE_FROM_TB_RE.search(tb_text)
    return m.group(1) if m else None


_MODULE_DECL_RE = re.compile(
    r"(^|\n)(\s*module\s+)(\w+)(\s*[\(#])", re.MULTILINE
)


def _rename_top_module_decl(rtl: str, expected_type: str) -> str:
    """If gen RTL declares the top module under a case-mismatched name
    (TopModule vs top_module), rewrite it to match what the TB expects.

    Only rewrites if exactly one of {TopModule, top_module} is declared and
    differs from expected_type. Leaves anything else untouched."""
    if not expected_type:
        return rtl
    decls = _MODULE_DECL_RE.findall(rtl)
    names = [d[2] for d in decls]
    cand = {"TopModule", "top_module"}
    present = [n for n in names if n in cand]
    if len(present) != 1:
        return rtl
    actual = present[0]
    if actual == expected_type:
        return rtl

    def _sub(m: re.Match) -> str:
        if m.group(3) == actual:
            return f"{m.group(1)}{m.group(2)}{expected_type}{m.group(4)}"
        return m.group(0)

    return _MODULE_DECL_RE.sub(_sub, rtl)


def _strip_sv_comments_preserving_len(text: str) -> str:
    def _blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\r\n]", " ", m.group(0))

    no_block = re.sub(r"/\*.*?\*/", _blank, str(text or ""), flags=re.S)
    return re.sub(r"//[^\r\n]*", _blank, no_block)


def _inject_dumpvars(tb_text: str, top_name: str) -> str:
    """Inject `$dumpfile/$dumpvars` so a VCD is always produced for diff.

    No-op if the TB already calls $dumpvars (don't overwrite the user's filename).
    Appends a new `initial` block just before `endmodule` of `top_name`.
    """
    if _DUMP_PRESENT_RE.search(tb_text):
        return tb_text
    snippet = (
        "\n  initial begin\n"
        f"    $dumpfile(\"trace.vcd\");\n"
        f"    $dumpvars(0, {top_name});\n"
        "  end\n"
    )
    cleaned = _strip_sv_comments_preserving_len(tb_text)
    end_matches = list(re.finditer(r"\bendmodule\b", cleaned))
    if not end_matches:
        return tb_text + snippet  # No endmodule insertion point.
    mod_m = re.search(r"\bmodule\s+" + re.escape(top_name) + r"\b", cleaned)
    target = end_matches[-1]
    if mod_m is not None:
        after_mod = [m for m in end_matches if m.start() > mod_m.end()]
        if after_mod:
            target = after_mod[0]
    idx = target.start()
    return tb_text[:idx] + snippet + tb_text[idx:]


def _detect_tb_top(tb_text: str) -> str:
    """Pick the testbench top-module name. Prefers common names; falls back to last decl."""
    decls = re.findall(r"^\s*module\s+(\w+)", tb_text, re.MULTILINE)
    if not decls:
        return "tb"
    names = set(decls)
    for cand in _TB_TOP_PREFER:
        if cand in names:
            return cand
    return decls[-1]


def _scan_pass_fail(stdout: str, returncode: int) -> tuple[float, list[str]]:
    """Return the pass rate and failed tests using the module-level verdict rules.

    VerilogEval reports K mismatches in N samples. Training uses (N - K) / N
    as a continuous signal, and evaluation requires a pass rate of 1.0.
    A fatal exit without verdict markers yields a simulation crash diagnostic.
    """
    # (1) VerilogEval-v2(-EXT) golden TB style — check failure markers and
    # use the last summary so an earlier spoofed line cannot mask later failures.
    mcount_matches = list(_MISMATCHES_COUNT_RE.finditer(stdout))
    if mcount_matches:
        failing = [m for m in mcount_matches if int(m.group(2)) <= 0 or int(m.group(1)) > 0]
        mcount_match = failing[-1] if failing else mcount_matches[-1]
        k = int(mcount_match.group(1))
        n = int(mcount_match.group(2))
        if n <= 0:
            return 0.0, ["Mismatches summary reports 0 samples — TB ran no checks"]
        if k == 0 and not _SIM_FAILED_RE.search(stdout) and not _FIRST_MISMATCH_RE.search(stdout):
            return 1.0, []
        if k == 0:
            k = 1
        diag = []
        per_out = {}
        for line in stdout.splitlines():
            s = line.strip()
            if "First mismatch occurred at time" in s:
                diag.append(s)
            mh = _PER_OUT_MM_RE.match(s)
            if mh:
                per_out[mh.group(1)] = max(per_out.get(mh.group(1), 0), int(mh.group(2)))
        if per_out:
            top = sorted(per_out.items(), key=lambda kv: -kv[1])[:5]
            diag.append("Per-output mismatches: " + ", ".join(
                f"{name}={cnt}" for name, cnt in top))
        diag.append(f"Mismatches: {k} in {n} samples")
        return max(0.0, (n - k) / n), diag[:12]

    # (1b) ChipBench cpu_ip variant: "Total mismatched samples is K out of N".
    tcount_matches = list(_TOTAL_MM_COUNT_RE.finditer(stdout))
    if tcount_matches:
        failing_t = [m for m in tcount_matches if int(m.group(2)) <= 0 or int(m.group(1)) > 0]
        tcount_match = failing_t[-1] if failing_t else tcount_matches[-1]
        k = int(tcount_match.group(1))
        n = int(tcount_match.group(2))
        if n <= 0:
            return 0.0, ["Total-mismatch summary reports 0 samples"]
        if k == 0 and not _SIM_FAILED_RE.search(stdout) and not _FIRST_MISMATCH_RE.search(stdout):
            return 1.0, []
        return max(0.0, (n - max(k, 1)) / n), [f"Total mismatched samples is {max(k, 1)} out of {n}"]
    # "No mismatched samples." with no count line -> all-pass unless fail markers exist.
    if _NO_MM_RE.search(stdout) and not _FIRST_MISMATCH_RE.search(stdout) and not _SIM_FAILED_RE.search(stdout):
        return 1.0, []

    # No final Mismatches line — fall back to first_mismatch as binary fail
    # (TB may have aborted mid-run).
    if _FIRST_MISMATCH_RE.search(stdout):
        diag = []
        for line in stdout.splitlines():
            if "First mismatch occurred at time" in line or "mismatches" in line.lower():
                diag.append(line.strip())
        return 0.0, diag[:10]

    # (2) Standard dev TB banner style
    failed_m = _SIM_FAILED_RE.search(stdout)
    if failed_m is not None:
        return 0.0, [f"SIMULATION FAILED - {failed_m.group(1)} mismatches"]
    if _SIM_PASSED_RE.search(stdout):
        return 1.0, []

    aux_fails = _AUX_FAIL_RE.findall(stdout)
    if aux_fails:
        return 0.0, [f"AUX_FAIL: {text.strip()}" for text in aux_fails]
    if _AUX_PASS_RE.search(stdout):
        return 1.0, []

    # (2c) RTLLM golden TB verdict
    rtllm_completed = _RTLLM_COMPLETED_FAIL_RE.search(stdout)
    if rtllm_completed is not None:
        k = int(rtllm_completed.group(1))
        n = int(rtllm_completed.group(2)) if rtllm_completed.group(2) else 0
        if k == 0:
            return 1.0, []
        pr = max(0.0, (n - k) / n) if n > 0 else 0.0
        msg = (
            f"RTLLM testbench reported {k} of {n} failures"
            if n > 0
            else f"RTLLM testbench reported {k} failures"
        )
        return pr, [msg]
    if _RTLLM_FAIL_RE.search(stdout):
        return 0.0, ["RTLLM testbench reported failure"]
    if _RTLLM_PASS_RE.search(stdout):
        return 1.0, []

    # (3) RTLStrategist PASS:/FAIL: lines
    passes = _PASS_RE.findall(stdout)
    fails = _FAIL_RE.findall(stdout)
    total = len(passes) + len(fails)
    if total > 0:
        return len(passes) / total, [f.strip() for f in fails]

    # (4) No markers AND simulator binary crashed (signal-killed) — distinct
    # diagnostic: the RTL itself triggered a crash (out-of-range index, runaway
    # recursion, etc.), not a logic mismatch. Designer should look for
    # synthesis-illegal constructs and unbounded array indexing.
    crash_signal = None
    if returncode and returncode < 0:
        crash_signal = abs(returncode)
    elif returncode and returncode >= 128:
        crash_signal = returncode - 128
    if crash_signal is not None:
        return 0.0, [
            f"RTL caused simulator crash (signal {crash_signal}, likely SIGABRT/SEGV). "
            "Inspect bit-width arithmetic, array/loop indices, division by zero, "
            "and any unbounded constructs."
        ]

    # (5) No recognized markers — strict default: FAIL (returncode==0 is not enough)
    return 0.0, ["no PASS/FAIL markers found in TB output"]


def _find_vcd(workdir: Path) -> Optional[str]:
    """Find the first VCD trace file under workdir or obj_dir."""
    for candidate in list(workdir.glob("*.vcd")) + list(workdir.glob("obj_dir/*.vcd")):
        if candidate.is_file():
            return str(candidate.resolve())
    return None


_RESERVED_AUX_FILENAMES = frozenset({
    "design.v",
    "tb.v",
    "candidate.sv",
    "official_tb.sv",
    "reference.sv",
    "verdict.json",
    "aux_files.json",
})


def validate_aux_files(aux_files: dict[str, str] | None) -> dict[str, str]:
    """Validate flat testbench auxiliary filenames and string contents."""
    if aux_files is None:
        return {}
    if not isinstance(aux_files, dict):
        raise ValueError("aux_files must be a mapping of filename to text content")
    cleaned: dict[str, str] = {}
    for name, content in aux_files.items():
        if not isinstance(name, str) or not isinstance(content, str):
            raise ValueError("aux_files keys and values must be strings")
        if (
            not name
            or name.strip() != name
            or name in {".", ".."}
            or ".." in name
            or "/" in name
            or "\\" in name
            or "\x00" in name
            or Path(name).name != name
            or name.lower() in _RESERVED_AUX_FILENAMES
        ):
            raise ValueError(f"invalid auxiliary testbench filename: {name!r}")
        cleaned[name] = content
    return cleaned


class SimulatorAgent:
    """RTL simulation wrapper supporting Verilator and Icarus Verilog."""

    def __init__(
        self,
        simulator: Literal["verilator", "iverilog"] = "verilator",
        *,
        trace: bool = True,
    ):
        if simulator not in ("verilator", "iverilog"):
            raise ValueError(f"unsupported simulator: {simulator}")
        self.simulator = simulator
        self.trace = bool(trace)

    def run(
        self,
        rtl: str,
        testbench: str,
        timeout_sec: int = 60,
        aux_files: dict[str, str] | None = None,
    ) -> SimResult:
        """Run one simulation and return SimResult, capturing exceptions into error_msg."""
        validated_aux = validate_aux_files(aux_files)
        tempdir = None
        try:
            tempdir = managed_eda_tempdir("rtlstrategist_sim_")
            workdir = Path(tempdir.name)
            tb_top = _detect_tb_top(testbench)
            expected_type = _expected_gen_type(testbench)
            rtl_normalized = _rename_top_module_decl(rtl, expected_type) if expected_type else rtl
            (workdir / "design.v").write_text(rtl_normalized, encoding="utf-8")
            tb_with_dump = _inject_dumpvars(testbench, tb_top) if self.trace else testbench
            (workdir / "tb.v").write_text(tb_with_dump, encoding="utf-8")
            for name, content in validated_aux.items():
                (workdir / name).write_text(content, encoding="utf-8")
            if self.simulator == "verilator":
                result = self._run_verilator(workdir, timeout_sec)
            else:
                result = self._run_iverilog(workdir, timeout_sec)
            if result.waveform_vcd and Path(result.waveform_vcd).is_file():
                weakref.finalize(result, safe_cleanup_tempdir, tempdir)
                tempdir = None
            return result
        except Exception as e:
            return SimResult(pass_rate=0.0, error_msg=f"simulator wrapper crash: {e!r}")
        finally:
            safe_cleanup_tempdir(tempdir)

    # -- backends ----------------------------------------------------------

    def _run_verilator(self, workdir: Path, timeout_sec: int) -> SimResult:
        if not shutil.which("verilator"):
            return SimResult(pass_rate=0.0, error_msg="verilator not on PATH")

        deadline = time.time() + timeout_sec
        tb_text = (workdir / "tb.v").read_text(encoding="utf-8", errors="ignore")
        top = _detect_tb_top(tb_text)
        allow_ccache = os.getenv("RTLSTRATEGIST_VERILATOR_ALLOW_CCACHE", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        build_cmd = [
            "verilator",
            "--binary",
            "-j", os.getenv("RTLSTRATEGIST_VERILATOR_BUILD_JOBS", "2"),
            "-CFLAGS", "-O0",   # skip gcc -O3; verilator sim is short-running, opt wastes wall
            *([] if allow_ccache else ["-MAKEFLAGS", "OBJCACHE="]),
            "--quiet",
            "-Wno-fatal",
            "-Wno-WIDTH",
            "-Wno-CASEINCOMPLETE",
            "-Wno-UNOPTFLAT",
            "-Wno-BLKANDNBLK",      # poor practice but legal; some refs use it
            "-Wno-COMBDLY",
            "-Wno-MULTIDRIVEN",
            "-Wno-TIMESCALEMOD",    # downgrades timescale-missing from warning
            "-Wno-INITIALDLY",      # NB-in-initial is legal in Verilog spec
            "--top-module", top,
            "-o", "tb_v",
            "design.v",
            "tb.v",
        ]
        if self.trace:
            build_cmd.insert(-4, "--trace")
        build = self._spawn(build_cmd, workdir, deadline)
        if build is None:
            return SimResult(pass_rate=0.0, error_msg=f"verilator build timeout (>{timeout_sec}s)")
        if build.returncode != 0:
            return SimResult(
                pass_rate=0.0,
                error_msg="verilator compile failed",
                log=build.stdout + build.stderr,
            )

        binary = workdir / "obj_dir" / "tb_v"
        if not binary.exists() and (workdir / "obj_dir" / "tb_v.exe").exists():
            binary = workdir / "obj_dir" / "tb_v.exe"
        if not binary.exists():
            return SimResult(
                pass_rate=0.0,
                error_msg=f"verilator binary missing: {binary}",
                log=build.stdout + build.stderr,
            )

        sim = self._spawn([str(binary)], workdir, deadline)
        if sim is None:
            return SimResult(pass_rate=0.0, error_msg=f"verilator sim timeout (>{timeout_sec}s)")

        pass_rate, failed = _scan_pass_fail(sim.stdout + "\n" + sim.stderr, sim.returncode)

        # Some generated RTLs can trigger Verilator optimizer faults or emit
        # 0 samples under -O1; retry once with --Mdir obj_dir_vo0 at -O0.
        retry_flag = os.getenv(
            "RTLSTRATEGIST_VERILATOR_CRASH_RETRY",
            os.getenv("RTLSTRATEGIST_VERILATOR_O1_CRASH_RETRY", "1"),
        ).strip().lower()
        zero_sample_bug = (
            sim.returncode == 0
            and failed == ["Mismatches summary reports 0 samples — TB ran no checks"]
        )
        if (
            ((sim.returncode < 0 or sim.returncode >= 128) or zero_sample_bug)
            and retry_flag not in {"0", "false", "no", "off"}
            and (deadline - time.time()) > 5.0
        ):
            vo0_dir = workdir / "obj_dir_vo0"
            vo0_cmd = list(build_cmd)
            bin_idx = vo0_cmd.index("--binary")
            vo0_cmd.insert(bin_idx + 1, "-O0")
            vo0_cmd.insert(-4, "--Mdir")
            vo0_cmd.insert(-4, str(vo0_dir))
            b_vo0 = self._spawn(vo0_cmd, workdir, deadline)
            vo0_bin = vo0_dir / "tb_v"
            if not vo0_bin.exists() and (vo0_dir / "tb_v.exe").exists():
                vo0_bin = vo0_dir / "tb_v.exe"
            if b_vo0 is not None and b_vo0.returncode == 0 and vo0_bin.exists():
                sim_vo0 = self._spawn([str(vo0_bin)], workdir, deadline)
                if sim_vo0 is not None and sim_vo0.returncode == 0:
                    vo0_pass, vo0_failed = _scan_pass_fail(sim_vo0.stdout, sim_vo0.returncode)
                    if vo0_failed != ["Mismatches summary reports 0 samples — TB ran no checks"]:
                        return SimResult(
                            pass_rate=vo0_pass,
                            failed_tests=vo0_failed,
                            error_msg=None,
                            waveform_vcd=_find_vcd(workdir),
                            log=sim_vo0.stdout + sim_vo0.stderr,
                        )

        err = None if sim.returncode == 0 else f"verilator sim returncode={sim.returncode}"
        return SimResult(
            pass_rate=pass_rate,
            failed_tests=failed,
            error_msg=err,
            waveform_vcd=_find_vcd(workdir),
            log=sim.stdout + sim.stderr,
        )

    def _run_iverilog(self, workdir: Path, timeout_sec: int) -> SimResult:
        if not shutil.which("iverilog") or not shutil.which("vvp"):
            return SimResult(pass_rate=0.0, error_msg="iverilog or vvp not on PATH")

        deadline = time.time() + timeout_sec
        build_cmd = ["iverilog", "-g2012", "-o", "tb.vvp", "design.v", "tb.v"]
        build = self._spawn(build_cmd, workdir, deadline)
        if build is None:
            return SimResult(pass_rate=0.0, error_msg=f"iverilog build timeout (>{timeout_sec}s)")
        if build.returncode != 0:
            return SimResult(
                pass_rate=0.0,
                error_msg="iverilog compile failed",
                log=build.stdout + build.stderr,
            )

        sim = self._spawn(["vvp", "tb.vvp"], workdir, deadline)
        if sim is None:
            return SimResult(pass_rate=0.0, error_msg=f"vvp timeout (>{timeout_sec}s)")

        pass_rate, failed = _scan_pass_fail(sim.stdout + "\n" + sim.stderr, sim.returncode)
        err = None if sim.returncode == 0 else f"vvp returncode={sim.returncode}"
        return SimResult(
            pass_rate=pass_rate,
            failed_tests=failed,
            error_msg=err,
            waveform_vcd=_find_vcd(workdir),
            log=sim.stdout + sim.stderr,
        )

    # -- subprocess helper -------------------------------------------------

    @staticmethod
    def _spawn(
        cmd: list[str],
        cwd: Path,
        deadline: float,
    ) -> Optional[subprocess.CompletedProcess]:
        """Run a subprocess step; return None if remaining budget is exhausted or it times out."""
        budget = deadline - time.time()
        if budget <= 0:
            return None
        try:
            return run_process_group(
                cmd,
                cwd=cwd,
                env=scrub_sensitive_env(),
                timeout=budget,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return None
