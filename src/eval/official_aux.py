"""Official-golden plus auxiliary verifier support for evaluation.

The official benchmark testbench is the final oracle. This module only adds
deterministic diagnostics around it and generates private auxiliary checks.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.utils.subprocess_utils import scrub_sensitive_env


@dataclass(frozen=True)
class TBPatchReport:
    original_sha256: str
    patched_sha256: str
    patched: bool
    safe: bool
    reason: str


@dataclass(frozen=True)
class GoldenTBRecord:
    original_tb: str
    safe_tb: str
    patch_report: TBPatchReport


@dataclass(frozen=True)
class ContractPort:
    name: str
    direction: str
    width: int = 1
    range_expr: Optional[str] = None


@dataclass(frozen=True)
class AuxContract:
    source_of_truth: str
    module_name: str
    ports: list[ContractPort] = field(default_factory=list)
    clock: Optional[str] = None
    reset: Optional[str] = None
    reset_active: Optional[str] = None
    risk_tags: list[str] = field(default_factory=list)
    aux_checks: list[str] = field(default_factory=list)
    official_tb_sha256: Optional[str] = None
    raw_module_header: Optional[str] = None
    has_parameters: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["ports"] = [asdict(p) for p in self.ports]
        return out


@dataclass(frozen=True)
class VerificationVerdict:
    passed: bool
    pass_rate: float = 0.0
    mismatches: Optional[int] = None
    first_mismatch_time: Optional[int] = None
    per_output_mismatches: dict[str, int] = field(default_factory=dict)
    failed_tests: list[str] = field(default_factory=list)
    error_msg: Optional[str] = None
    diagnostic_quality: float = 0.0

    @staticmethod
    def from_sim_result(sim_result: Any) -> "VerificationVerdict":
        log = str(getattr(sim_result, "log", "") or "")
        failed = list(getattr(sim_result, "failed_tests", None) or [])
        pr = float(getattr(sim_result, "pass_rate", 0.0) or 0.0)
        err = getattr(sim_result, "error_msg", None)
        return VerificationVerdict(
            passed=(pr >= 1.0 and err is None),
            pass_rate=pr,
            mismatches=_extract_mismatch_count(log, failed),
            first_mismatch_time=_extract_first_mismatch_time(log, failed),
            per_output_mismatches=_extract_per_output_mismatches(log, failed),
            failed_tests=failed,
            error_msg=err,
            diagnostic_quality=_diagnostic_quality(log, failed),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DUMP_RE = re.compile(r"\$dump(?:file|vars)\b")
_MODULE_RE = re.compile(r"\bmodule\s+([a-zA-Z_][a-zA-Z0-9_$]*)\s*(?:#\s*\([^;]*?\)\s*)?\((.*?)\)\s*;", re.S)
_MODULE_NAME_RE = re.compile(r"\bmodule\s+([a-zA-Z_][a-zA-Z0-9_$]*)\b", re.S)
_INSTANCE_RE = re.compile(
    r"\b([a-zA-Z_][a-zA-Z0-9_$]*)\s+"
    r"(?:#\s*\([^;]*?\)\s*)?"
    r"([a-zA-Z_][a-zA-Z0-9_$]*)\s*\((.*?)\)\s*;",
    re.S,
)
_PORT_CONN_RE = re.compile(
    r"\.([a-zA-Z_][a-zA-Z0-9_$]*)\s*(?:\(\s*([^)]+?)\s*\))?(?=,|\s*\)|\s*$)",
    re.S,
)
_DESC_PORT_RE = re.compile(
    r"^\s*(?:[-*]\s*)?"
    r"\b(input|output|inout)\b\s+"
    r"(?:wire|reg|logic|signed|unsigned|\s)*"
    r"(\[[^\]]+\])?\s*"
    r"`?([a-zA-Z_][a-zA-Z0-9_$]*)`?\b"
    r"(?:\s*\(\s*(\d+)\s*bits?\s*\))?",
    re.M,
)
_DESC_BULLET_PORT_RE = re.compile(
    r"^\s*[-*]\s+"
    r"\b(input|output|inout)\b\s+"
    r"(?:wire|reg|logic|signed|unsigned|\s)*"
    r"(\[[^\]]+\])?\s*"
    r"`?([a-zA-Z_][a-zA-Z0-9_$]*)`?\b"
    r"(?:\s*\(\s*(\d+)\s*bits?\s*\))?",
    re.M,
)
_DESC_PORT_LINE_RE = re.compile(
    r"^\s*(?P<bullet>[-*]\s+)?"
    r"(?P<direction>input|output|inout)\b\s+"
    r"(?:(?:wire|reg|logic|signed|unsigned)\s+)*"
    r"(?P<range>\[[^\]]+\])?\s*"
    r"(?P<names>.+?)\s*$",
    re.I,
)
_SIGNAL_DECL_RE = re.compile(
    r"\b(?:logic|wire|reg)\b\s*(?:signed|unsigned|\s)*"
    r"(\[[^\]]+\])?\s*([^;]+);",
    re.S,
)
_ANSI_PORT_RE = re.compile(
    r"\b(input|output|inout)\b\s*(?:wire|reg|logic|signed|unsigned|\s)*"
    r"(\[[^\]]+\])?\s*([a-zA-Z_][a-zA-Z0-9_$]*)\b",
    re.S,
)
_FIRST_TIME_RE = re.compile(r"First mismatch occurred at time\s+(\d+)", re.I)
_MISMATCHES_RE = re.compile(r"Mismatches:\s*(\d+)\s+in\s+(\d+)\s+samples", re.I)
_PER_OUT_RE = re.compile(r"Output\s+'([^']+)'\s+has\s+(\d+)\s+mismatches", re.I)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_rel_path(path: str) -> Path:
    p = Path(str(path).replace("\\", "/"))
    if not p.parts or p.anchor or ":" in str(p) or ".." in p.parts:
        raise ValueError(f"unsafe CVDP harness path: {path}")
    return p


def _parse_cvdp_env(text: str, root: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        value = re.sub(
            r"/(?:code/src|code|src)(?=/|$|:|\s)",
            lambda m: (root / "src").as_posix() if m.group(0) in {"/code/src", "/src"} else root.as_posix(),
            value.strip(),
        )
        env[key.strip()] = value
    return env


def parse_pytest_summary(log: str) -> dict[str, Any]:
    status_re = re.compile(r"\b(\d+)\s+(passed|failed|errors?)\b")
    for line in reversed(str(log or "").splitlines()):
        if not re.search(r"\bin\s+\d+(?:\.\d+)?s\b", line):
            continue
        counts = {"passed": 0, "failed": 0, "errors": 0}
        for value, label in status_re.findall(line):
            key = "errors" if label.startswith("error") else label
            counts[key] += int(value)
        total = counts["passed"] + counts["failed"] + counts["errors"]
        if total:
            return {
                **counts,
                "total": total,
                "pass_rate": counts["passed"] / total,
            }
    return {"passed": 0, "failed": 0, "errors": 0, "total": 0, "pass_rate": 0.0}


def _terminate_process_tree(proc: subprocess.Popen[str], *, force: bool) -> None:
    """Terminate a process and descendants on the current platform."""
    if os.name == "nt":
        command = ["taskkill", "/PID", str(proc.pid), "/T"]
        if force:
            command.append("/F")
        try:
            subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            try:
                proc.kill() if force else proc.terminate()
            except ProcessLookupError:
                pass
        return
    signal_to_send = signal.SIGKILL if force else signal.SIGTERM
    try:
        os.killpg(proc.pid, signal_to_send)
    except ProcessLookupError:
        pass


def _run_process_group(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        stdout, _ = proc.communicate(timeout=max(0.01, float(timeout_sec)))
    except subprocess.TimeoutExpired as exc:
        _terminate_process_tree(proc, force=False)
        try:
            stdout, _ = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            stdout = ""
        finally:
            _terminate_process_tree(proc, force=True)
        final_stdout, _ = proc.communicate()
        if final_stdout:
            stdout = final_stdout
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=timeout_sec,
            output=stdout or exc.output,
        ) from exc
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=stdout or "")


def run_cvdp_harness(
    rtl: str,
    metadata: dict[str, Any],
    workdir: Path,
    *,
    timeout_sec: int = 120,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Run a CVDP pytest/cocotb harness reconstructed from RTLSpec metadata."""
    root = (Path(workdir) / "cvdp_harness").resolve()
    files = (((metadata or {}).get("cvdp_harness") or {}).get("files") or {})
    target_files = list((metadata or {}).get("cvdp_target_files") or [])
    if not files:
        return {
            "passed": False,
            "pass_rate": 0.0,
            "simulator": "cvdp-pytest",
            "error_msg": "cvdp harness files missing",
            "infra_failure": True,
            "infra_failure_reason": "cvdp_harness_missing",
        }
    if not target_files:
        top = str((metadata or {}).get("cvdp_top_module") or "dut")
        target_files = [f"rtl/{top}.sv"]
    try:
        for rel, content in files.items():
            dst = root / _safe_rel_path(str(rel))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(content), encoding="utf-8")
        for rel in target_files:
            dst = root / _safe_rel_path(str(rel))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(rtl or ""), encoding="utf-8")
    except Exception as e:
        return {
            "passed": False,
            "pass_rate": 0.0,
            "simulator": "cvdp-pytest",
            "error_msg": f"cvdp harness materialization failed: {type(e).__name__}: {e}",
            "infra_failure": True,
            "infra_failure_reason": "cvdp_harness_materialize_failed",
        }

    env = scrub_sensitive_env()
    allowed = {"SIM", "TOPLEVEL_LANG", "VERILOG_SOURCES", "VHDL_SOURCES", "TOPLEVEL",
               "MODULE", "HASH", "WAVE", "COCOTB_TEST_MODULES"}
    parsed = _parse_cvdp_env(files.get("src/.env", ""), root)
    env.update({k: v for k, v in parsed.items() if k in allowed})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    seed_text = str(env.get("RTLSTRATEGIST_CVDP_HARNESS_SEED", "75031")).strip()
    try:
        harness_seed = int(seed_text)
    except ValueError:
        return {
            "passed": False,
            "pass_rate": 0.0,
            "simulator": "cvdp-pytest",
            "error_msg": f"invalid RTLSTRATEGIST_CVDP_HARNESS_SEED={seed_text!r}",
            "infra_failure": True,
            "infra_failure_reason": "cvdp_harness_seed_invalid",
        }
    env["RTLSTRATEGIST_CVDP_HARNESS_SEED"] = str(harness_seed)
    env["PYTHONHASHSEED"] = str(harness_seed)
    env["RANDOM_SEED"] = str(harness_seed)
    env["COCOTB_RANDOM_SEED"] = str(harness_seed)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    rundir = root / "rundir"
    rundir.mkdir(parents=True, exist_ok=True)
    test_runner = root / "src" / "test_runner.py"
    if not test_runner.exists():
        tests = sorted((root / "src").glob("test*.py"))
        test_runner = tests[0] if tests else test_runner
    pytest_driver = (
        "import random,sys,pytest;"
        "random.seed(int(sys.argv[1]));"
        "raise SystemExit(pytest.main(['-q',sys.argv[2]]))"
    )
    cmd = [
        str(python_executable or sys.executable),
        "-c",
        pytest_driver,
        str(harness_seed),
        str(test_runner),
    ]
    try:
        proc = _run_process_group(
            cmd,
            cwd=rundir,
            env=env,
            timeout_sec=max(1, int(timeout_sec)),
        )
        log = proc.stdout or ""
        pytest_summary = parse_pytest_summary(log)
        passed = proc.returncode == 0 and pytest_summary["passed"] > 0
        infra_reason = None
        if not passed and (
            "ERROR collecting" in log
            or "ModuleNotFoundError" in log
            or "ImportError while importing test module" in log
        ):
            infra_reason = "cvdp_pytest_collection_failed"
        elif not passed and (
            "Unable to find libpython" in log
            or "No module named pytest" in log
        ):
            infra_reason = "cvdp_pytest_runtime_environment_failed"
        elif proc.returncode not in (0, 1) or (proc.returncode == 0 and not passed):
            # pytest reserves exit code 1 for failed tests. Interrupts, internal
            # errors, usage errors, and empty collections yield no verdict.
            infra_reason = "cvdp_pytest_no_verdict"
        out = {
            "passed": passed,
            "pass_rate": 1.0 if passed else float(pytest_summary["pass_rate"]),
            "simulator": "cvdp-pytest",
            "error_msg": (
                f"cvdp pytest failed returncode={proc.returncode}"
                if (infra_reason or proc.returncode not in (0, 1))
                else None
            ),
            "log": log,
            "diagnostic_quality": 1.0 if log else 0.5,
            "cvdp_harness_dir": str(root),
            "pytest_summary": pytest_summary,
            "cvdp_harness_seed": harness_seed,
        }
        if infra_reason:
            out["infra_failure"] = True
            out["infra_failure_reason"] = infra_reason
        return out
    except subprocess.TimeoutExpired as e:
        return {
            "passed": False,
            "pass_rate": 0.0,
            "simulator": "cvdp-pytest",
            "error_msg": f"cvdp pytest timeout after {timeout_sec}s",
            "log": str(e.stdout or ""),
            "timed_out": True,
            "failure_reason": "cvdp_harness_timeout",
            "diagnostic_quality": 0.5,
            "cvdp_harness_dir": str(root),
            "cvdp_harness_seed": harness_seed,
        }
    except Exception as e:
        return {
            "passed": False,
            "pass_rate": 0.0,
            "simulator": "cvdp-pytest",
            "error_msg": f"cvdp pytest exception: {type(e).__name__}: {e}",
            "infra_failure": True,
            "infra_failure_reason": "cvdp_harness_exception",
            "cvdp_harness_dir": str(root),
            "cvdp_harness_seed": harness_seed,
        }


def _safe_identifier(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "dut"


def _strip_sv_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//.*?$", "", text, flags=re.M)


def _sanitize_single_line_module_header(text: str) -> str:
    """Strip inline // comments flattened onto a single line before header parsing."""
    raw = str(text or "")
    if not raw or "\n" in raw or "//" not in raw:
        return raw
    cleaned = re.sub(r"/\*.*?\*/", " ", raw)
    cleaned = re.sub(
        r"//.*?(?=\b(?:input|output|inout|parameter|localparam)\b|\)\s*;|$)",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_ANSI_DIR_PREFIX_RE = re.compile(
    r"^\s*(input|output|inout)\b\s*"
    r"(?:(?:wire|reg|logic|signed|unsigned)\s+)*"
    r"(\[[^\]]+\])?\s*(.+)$",
    re.I | re.S,
)
_PORT_IDENT_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_$]*)\s*(?:=.*)?$", re.S)


def _parse_ansi_port_list(port_blob: str) -> list[ContractPort]:
    """Parse ANSI ports including comma-grouped declarations like `input [7:0] a, b`."""
    ports: list[ContractPort] = []
    current_dir: Optional[str] = None
    current_width = 1
    current_range_expr: Optional[str] = None
    for segment in str(port_blob or "").split(","):
        item = segment.strip()
        if not item:
            continue
        dir_match = _ANSI_DIR_PREFIX_RE.match(item)
        if dir_match is not None:
            current_dir = dir_match.group(1).lower()
            raw_range = dir_match.group(2)
            current_range_expr = raw_range.strip() if raw_range and raw_range.strip() else None
            current_width = _width_from_range(raw_range)
            rest = dir_match.group(3).strip()
            # Strip repeated qualifiers after range if any (e.g., `input [7:0] signed a`)
            rest = re.sub(
                r"^(?:(?:wire|reg|logic|signed|unsigned)\s+)+",
                "",
                rest,
                flags=re.I,
            ).strip()
            name_match = _PORT_IDENT_RE.match(rest)
            if name_match is not None:
                ports.append(
                    ContractPort(
                        name=name_match.group(1),
                        direction=current_dir,
                        width=current_width,
                        range_expr=current_range_expr,
                    )
                )
            continue
        if current_dir is None:
            continue
        name_match = _PORT_IDENT_RE.match(item)
        if name_match is not None:
            ports.append(
                ContractPort(
                    name=name_match.group(1),
                    direction=current_dir,
                    width=current_width,
                    range_expr=current_range_expr,
                )
            )
    return ports


_NUMERIC_RANGE_RE = re.compile(r"^\[\s*(\d+)\s*:\s*(\d+)\s*\]$")


def _width_from_range(range_text: Optional[str]) -> int:
    if not range_text:
        return 1
    text = str(range_text).strip()
    m = _NUMERIC_RANGE_RE.match(text)
    if m:
        return abs(int(m.group(1)) - int(m.group(2))) + 1
    # Never turn symbolic parameter ranges like [WIDTH-1:0] into numeric digits [1:0] -> 2.
    if re.search(r"[A-Za-z_$]", text):
        return 1
    nums = [int(x) for x in re.findall(r"\d+", text)]
    if len(nums) >= 2:
        return abs(nums[0] - nums[1]) + 1
    return 1


def _extract_balanced_module_header(text: str) -> tuple[Optional[str], Optional[str], Optional[str], bool]:
    """Return (module_name, port_blob, full_header, has_parameters) supporting nested #(...)."""
    m = _MODULE_NAME_RE.search(text or "")
    if not m:
        return None, None, None, False
    module_name = m.group(1)
    pos = m.end()
    has_params = False
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos < len(text) and text[pos] == "#":
        has_params = True
        pos += 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "(":
            return module_name, None, None, has_params
        end_p = _find_matching_paren(text, pos)
        if end_p is None:
            return module_name, None, None, has_params
        pos = end_p + 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
    if pos >= len(text) or text[pos] != "(":
        return module_name, None, None, has_params
    end_ports = _find_matching_paren(text, pos)
    if end_ports is None:
        return module_name, None, None, has_params
    tail = text[end_ports + 1 :].lstrip()
    if not tail.startswith(";"):
        return module_name, None, None, has_params
    semi_idx = text.find(";", end_ports + 1)
    full_header = " ".join(text[m.start() : semi_idx + 1].split())
    return module_name, text[pos + 1 : end_ports], full_header, has_params


def _parse_non_ansi_body_ports(clean_text: str, port_names: list[str]) -> list[ContractPort]:
    """Extract direction and range_expr for Verilog-1995 non-ANSI module declarations."""
    if not port_names or not clean_text:
        return []
    wanted = set(port_names)
    decl_map: dict[str, ContractPort] = {}
    decl_re = re.compile(
        r"\b(input|output|inout)\b\s*(?:(?:wire|reg|logic|signed|unsigned)\s+)*(\[[^\]]+\])?\s*([^;]+);",
        re.I | re.S,
    )
    for dm in decl_re.finditer(clean_text):
        direction = dm.group(1).lower()
        raw_range = dm.group(2)
        range_expr = raw_range.strip() if raw_range and raw_range.strip() else None
        width = _width_from_range(raw_range)
        for item in dm.group(3).split(","):
            nm = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_$]*)\s*(?:=.*)?$", item.strip())
            if nm and nm.group(1) in wanted and nm.group(1) not in decl_map:
                decl_map[nm.group(1)] = ContractPort(
                    name=nm.group(1),
                    direction=direction,
                    width=width,
                    range_expr=range_expr,
                )
    if len(decl_map) == len(wanted) or decl_map:
        return [decl_map[p] for p in port_names if p in decl_map]
    return []


def parse_module_contract(
    *,
    module_signature: str,
    description: str = "",
    official_tb: str = "",
) -> AuxContract:
    desc_ports = _extract_description_ports(description)
    dut_inst = _extract_official_dut_instantiation(official_tb)
    explicit_module_name = _extract_explicit_description_module_name(description)
    description_header = _extract_first_module_header(description)
    description_header_match = _MODULE_RE.search(_strip_sv_comments(description_header))
    description_header_name = description_header_match.group(1) if description_header_match else None
    text = module_signature.strip()
    if not text and description_header and (
        not explicit_module_name
        or description_header_name == explicit_module_name
        or not desc_ports
    ):
        text = description_header
    if not text and dut_inst is None:
        text = _extract_first_module_header(official_tb)
    clean = _strip_sv_comments(_sanitize_single_line_module_header(text))
    mod_name, port_blob, raw_header, has_params = _extract_balanced_module_header(clean)
    name_only = re.fullmatch(r"module\s+([A-Za-z_][A-Za-z0-9_$]*)", text)
    if name_only:
        mod_name = name_only.group(1)
        desc_ports = {}
    module_name = mod_name or "TopModule"
    ports: list[ContractPort] = []
    if mod_name and port_blob is not None:
        module_name = mod_name
        ports = _parse_ansi_port_list(port_blob)
        if not ports:
            bare_names = [
                nm.group(1)
                for seg in port_blob.split(",")
                if (nm := re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_$]*)\s*$", seg))
            ]
            if bare_names:
                ports = _parse_non_ansi_body_ports(clean, bare_names)
    if not ports:
        if dut_inst is not None:
            if not mod_name:
                module_name = dut_inst[0]
            signal_widths = _extract_signal_widths(official_tb)
            signal_kinds = _extract_signal_kinds(official_tb)
            ports = _ports_from_official_instantiation(
                dut_inst[1],
                desc_ports=desc_ports,
                signal_widths=signal_widths,
                signal_kinds=signal_kinds,
            )
        elif desc_ports:
            if not mod_name:
                module_name = explicit_module_name or _extract_description_module_name(description) or module_name
            ports = list(desc_ports.values())

    inputs = [p.name for p in ports if p.direction == "input"]
    clock = _infer_clock(inputs)
    reset = _infer_reset(inputs)
    reset_active = _infer_reset_active(reset)
    risk_tags = _infer_risk_tags(description)
    aux_checks = _checks_for_risks(risk_tags, clock=clock, reset=reset)
    return AuxContract(
        source_of_truth="official_tb" if official_tb else "spec",
        module_name=module_name,
        ports=ports,
        clock=clock,
        reset=reset,
        reset_active=reset_active,
        risk_tags=risk_tags,
        aux_checks=aux_checks,
        official_tb_sha256=sha256_text(official_tb) if official_tb else None,
        raw_module_header=raw_header,
        has_parameters=has_params,
    )


def format_contract_module_signature(contract: AuxContract) -> str:
    ports = contract.ports or []
    has_symbolic = any(
        p.range_expr and re.search(r"[A-Za-z_$]", p.range_expr)
        for p in ports
    )
    if contract.raw_module_header and (contract.has_parameters or has_symbolic):
        header = contract.raw_module_header.strip()
        if not header.endswith(";"):
            header += ";"
        return f"{header}\nendmodule"
    if not ports:
        return f"module {contract.module_name or 'top_module'}(); endmodule"
    lines = [f"module {contract.module_name or 'top_module'}("]
    for i, p in enumerate(ports):
        comma = "," if i < len(ports) - 1 else ""
        width = f" {p.range_expr}" if p.range_expr else _sv_range(p.width)
        lines.append(f"  {p.direction}{width} {p.name}{comma}")
    lines.append(");")
    lines.append("endmodule")
    return "\n".join(lines)


def _extract_first_module_header(tb: str) -> str:
    m = _MODULE_RE.search(_strip_sv_comments(tb or ""))
    return m.group(0) if m else ""


def _extract_description_module_name(description: str) -> Optional[str]:
    explicit = _extract_explicit_description_module_name(description)
    if explicit:
        return explicit
    header = _MODULE_RE.search(_strip_sv_comments(description or ""))
    return header.group(1) if header else None


def _extract_explicit_description_module_name(description: str) -> Optional[str]:
    m = re.search(
        r"\bmodule\s+named\s+`?([a-zA-Z_][a-zA-Z0-9_$]*)`?",
        description or "",
        re.I,
    )
    return m.group(1) if m else None


def _extract_description_ports(description: str) -> dict[str, ContractPort]:
    def collect(*, require_bullet: bool) -> dict[str, ContractPort]:
        ports: dict[str, ContractPort] = {}
        started = False
        for line in (description or "").splitlines():
            match = _DESC_PORT_LINE_RE.match(line)
            matches_kind = bool(match) and bool(match.group("bullet")) == require_bullet
            if not matches_kind:
                if started:
                    if not line.strip():
                        continue
                    break
                continue
            started = True
            direction = str(match.group("direction")).lower()
            width_text = match.group("range")
            names_text = str(match.group("names") or "")
            if ":" in names_text or "=" in names_text:
                if started and ports:
                    break
                continue
            paren_bits = re.search(r"\(\s*(\d+)\s*bits?\s*\)\s*$", names_text, re.I)
            width = int(paren_bits.group(1)) if paren_bits else _width_from_range(width_text)
            if paren_bits:
                names_text = names_text[:paren_bits.start()].strip()
            for raw_name in names_text.split(","):
                name_match = re.match(r"\s*`?([a-zA-Z_][a-zA-Z0-9_$]*)`?", raw_name)
                if not name_match:
                    continue
                name = name_match.group(1)
                ports[name] = ContractPort(name=name, direction=direction, width=width)
        return ports

    return collect(require_bullet=True) or collect(require_bullet=False)


def _extract_official_dut_instantiation(official_tb: str) -> Optional[tuple[str, list[tuple[str, str]]]]:
    clean = _strip_sv_comments(official_tb or "")
    if not clean:
        return None
    defined = set(_MODULE_NAME_RE.findall(clean))
    candidates: list[tuple[str, str, str]] = []
    for module_name, inst_name, port_blob in _iter_module_instantiations(clean):
        if module_name in defined:
            continue
        if module_name in {"RefModule", "reference_module"}:
            continue
        if module_name.startswith("$"):
            continue
        candidates.append((module_name, inst_name, port_blob))
    if not candidates:
        return None
    preferred = next(
        (c for c in candidates if c[0] in {"TopModule", "top_module"}),
        candidates[0],
    )
    ports: list[tuple[str, str]] = []
    for pm in _PORT_CONN_RE.finditer(preferred[2]):
        port = pm.group(1)
        signal = (pm.group(2) or port).strip()
        signal = re.sub(r"\s+", "", signal)
        ports.append((port, signal))
    return preferred[0], ports


def _iter_module_instantiations(clean: str) -> list[tuple[str, str, str]]:
    starts = re.compile(
        r"\b([a-zA-Z_][a-zA-Z0-9_$]*)\s+"
        r"(?:#\s*\([^;]*?\)\s*)?"
        r"([a-zA-Z_][a-zA-Z0-9_$]*)\s*\(",
        re.S,
    )
    out: list[tuple[str, str, str]] = []
    for m in starts.finditer(clean):
        module_name, inst_name = m.group(1), m.group(2)
        if module_name == "module":
            continue
        open_idx = m.end() - 1
        close_idx = _find_matching_paren(clean, open_idx)
        if close_idx is None:
            continue
        tail = clean[close_idx + 1:].lstrip()
        if not tail.startswith(";"):
            continue
        out.append((module_name, inst_name, clean[open_idx + 1:close_idx]))
    return out


def _find_matching_paren(text: str, open_idx: int) -> Optional[int]:
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return None


def _extract_signal_widths(official_tb: str) -> dict[str, int]:
    clean = _strip_sv_comments(official_tb or "")
    widths: dict[str, int] = {}
    for m in _SIGNAL_DECL_RE.finditer(clean):
        width = _width_from_range(m.group(1))
        for raw in m.group(2).split(","):
            name_m = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_$]*)\b", raw)
            if name_m:
                widths[name_m.group(1)] = width
    return widths


def _extract_signal_kinds(official_tb: str) -> dict[str, str]:
    clean = _strip_sv_comments(official_tb or "")
    kinds: dict[str, str] = {}
    kind_re = re.compile(
        r"\b(wire|reg|logic)\b\s*(?:signed|unsigned|\s)*(?:\[[^\]]+\]\s*)?([^;]+);",
        re.S,
    )
    for m in kind_re.finditer(clean):
        kind = m.group(1).lower()
        for raw in m.group(2).split(","):
            name_m = re.search(r"\b([a-zA-Z_][a-zA-Z0-9_$]*)\b", raw)
            if name_m:
                kinds[name_m.group(1)] = kind
    return kinds


def _ports_from_official_instantiation(
    inst_ports: list[tuple[str, str]],
    *,
    desc_ports: dict[str, ContractPort],
    signal_widths: dict[str, int],
    signal_kinds: dict[str, str] | None = None,
) -> list[ContractPort]:
    out: list[ContractPort] = []
    kinds = signal_kinds or {}
    for port, signal in inst_ports:
        if port in desc_ports:
            out.append(desc_ports[port])
            continue
        width = signal_widths.get(signal, signal_widths.get(port, 1))
        direction = (
            "output"
            if signal.endswith("_dut") or kinds.get(signal) == "wire"
            else "input"
        )
        out.append(ContractPort(name=port, direction=direction, width=width))
    return out


def _infer_clock(inputs: list[str]) -> Optional[str]:
    for name in inputs:
        low = name.lower()
        if low in {"clk", "clock"} or low.endswith("clk") or "clock" in low:
            return name
    return None


def _infer_reset(inputs: list[str]) -> Optional[str]:
    for name in inputs:
        low = name.lower()
        if low in {"rst", "reset", "areset", "resetn", "rst_n", "reset_n"}:
            return name
    for name in inputs:
        low = name.lower()
        if "reset" in low or "rst" in low:
            return name
    return None


def _infer_reset_active(reset: Optional[str]) -> Optional[str]:
    if not reset:
        return None
    low = reset.lower()
    return "low" if low.endswith("_n") or low.endswith("n") else "high"


def _infer_risk_tags(description: str) -> list[str]:
    d = (description or "").lower()
    tags: list[str] = []
    if any(k in d for k in ("fsm", "state", "transition")):
        tags.append("fsm_transition")
    if any(k in d for k in ("valid", "ready", "handshake", "req", "ack", "protocol")):
        tags.append("protocol_hold")
    if any(k in d for k in ("latency", "cycle", "posedge", "negedge", "edge", "pulse")):
        tags.append("latency_edge")
    if any(k in d for k in ("reset", "rst", "areset")):
        tags.append("reset_semantics")
    if any(k in d for k in ("overflow", "underflow", "signed", "unsigned", "multiply", "divide", "adder", "arithmetic")):
        tags.append("arithmetic_boundary")
    if any(k in d for k in ("truth table", "kmap", "k-map", "combinational", "mux")):
        tags.append("truth_table_corner")
    if "x" in d or "unknown" in d:
        tags.append("x_unknown")
    if not tags:
        tags.append("basic_sanity")
    return sorted(set(tags))


def _checks_for_risks(risk_tags: list[str], *, clock: Optional[str], reset: Optional[str]) -> list[str]:
    checks = ["x_unknown_output", "interface_instantiation"]
    if reset:
        checks.append("reset_polarity_smoke")
    if clock:
        checks.append("edge_sampling_smoke")
    if "fsm_transition" in risk_tags:
        checks.append("fsm_transition_smoke")
    if "protocol_hold" in risk_tags:
        checks.append("valid_ready_hold_smoke")
    if "arithmetic_boundary" in risk_tags:
        checks.append("arithmetic_boundary_values")
    if "truth_table_corner" in risk_tags:
        checks.append("combinational_corner_values")
    return sorted(set(checks))


class GoldenTBManager:
    """Prepare immutable official TB plus a deterministic diagnostic wrapper."""

    def __init__(self, workdir: Optional[Path] = None) -> None:
        self.workdir = Path(workdir) if workdir is not None else None

    def prepare(self, official_tb: str, *, task_id: str = "task") -> GoldenTBRecord:
        original_sha = sha256_text(official_tb)
        safe_tb, report = self._patch_dumpvars_only(official_tb, original_sha=original_sha)
        rec = GoldenTBRecord(original_tb=official_tb, safe_tb=safe_tb, patch_report=report)
        if self.workdir is not None:
            self._write_record(rec, task_id=task_id)
        return rec

    def _write_record(self, record: GoldenTBRecord, *, task_id: str) -> None:
        task_dir = self.workdir / _safe_identifier(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "official_tb.original.sv").write_text(record.original_tb, encoding="utf-8")
        (task_dir / "official_tb.safe.sv").write_text(record.safe_tb, encoding="utf-8")
        (task_dir / "official_tb.patch_report.json").write_text(
            json.dumps(asdict(record.patch_report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _patch_dumpvars_only(self, tb: str, *, original_sha: str) -> tuple[str, TBPatchReport]:
        if _DUMP_RE.search(tb):
            report = TBPatchReport(
                original_sha256=original_sha,
                patched_sha256=original_sha,
                patched=False,
                safe=True,
                reason="official TB already contains dumpfile/dumpvars",
            )
            return tb, report
        module_names = [m.group(1) for m in _MODULE_NAME_RE.finditer(_strip_sv_comments(tb))]
        if not module_names:
            report = TBPatchReport(
                original_sha256=original_sha,
                patched_sha256=original_sha,
                patched=False,
                safe=False,
                reason="no module scope found for dumpvars; left official TB unchanged",
            )
            return tb, report
        dump_scope = module_names[-1]
        insert = (
            "\n  initial begin\n"
            "    $dumpfile(\"official_trace.vcd\");\n"
            f"    $dumpvars(0, {dump_scope});\n"
            "  end\n"
        )
        idx = tb.rfind("endmodule")
        if idx < 0:
            report = TBPatchReport(
                original_sha256=original_sha,
                patched_sha256=original_sha,
                patched=False,
                safe=False,
                reason="no endmodule found; left official TB unchanged",
            )
            return tb, report
        patched = tb[:idx] + insert + tb[idx:]
        safe = patched.replace(insert, "", 1) == tb
        if not safe:
            report = TBPatchReport(
                original_sha256=original_sha,
                patched_sha256=original_sha,
                patched=False,
                safe=False,
                reason="dumpvars patch failed round-trip safety check",
            )
            return tb, report
        patched_sha = sha256_text(patched)
        report = TBPatchReport(
            original_sha256=original_sha,
            patched_sha256=patched_sha,
            patched=True,
            safe=True,
            reason="added deterministic dumpfile/dumpvars block only",
        )
        return patched, report


class AuxTBGenerator:
    """Generate a private diagnostic testbench from official-grounded inputs."""

    def generate(self, contract: AuxContract, *, golden_tb: str | None = None) -> str:
        if golden_tb:
            return golden_tb
        module_name = contract.module_name or "top_module"
        ports = contract.ports
        inputs = [p for p in ports if p.direction == "input"]
        outputs = [p for p in ports if p.direction == "output"]
        clk = contract.clock
        rst = contract.reset
        if not ports:
            return "\n".join([
                "`timescale 1ns/1ps",
                "module aux_tb;",
                "  initial begin",
                '    $display("AUX_PASS: no declared output ports for synthetic check");',
                "    $finish;",
                "  end",
                "endmodule",
                "",
            ])
        lines: list[str] = [
            "`timescale 1ns/1ps",
            "module aux_tb;",
            "  integer aux_failures = 0;",
            "  integer aux_cycle = 0;",
        ]
        for p in inputs:
            lines.append(f"  reg{_sv_range(p.width)} {p.name};")
        for p in outputs:
            lines.append(f"  wire{_sv_range(p.width)} {p.name};")
        lines.extend(_render_instantiation(module_name, ports))
        if clk:
            lines.append(f"  initial {clk} = 1'b0;")
            lines.append(f"  always #5 {clk} = ~{clk};")
        lines.extend([
            "",
            "  task automatic aux_check_outputs_known;",
            "    begin",
        ])
        for p in outputs:
            lines.append(f"      if (^{p.name} === 1'bx) begin")
            lines.append(f"        $display(\"FAIL: aux_x_unknown {p.name} at %0t\", $time);")
            lines.append("        aux_failures = aux_failures + 1;")
            lines.append("      end")
        lines.extend(["    end", "  endtask", ""])
        lines.extend(self._render_initial(inputs, outputs, clk=clk, reset=rst, reset_active=contract.reset_active))
        lines.append("endmodule")
        return "\n".join(lines) + "\n"

    def _render_initial(
        self,
        inputs: list[ContractPort],
        outputs: list[ContractPort],
        *,
        clk: Optional[str],
        reset: Optional[str],
        reset_active: Optional[str],
    ) -> list[str]:
        non_clock_inputs = [p for p in inputs if p.name not in {clk, reset}]
        lines = ["  initial begin"]
        for p in non_clock_inputs:
            lines.append(f"    {p.name} = '0;")
        if reset:
            active_val = "1'b0" if reset_active == "low" else "1'b1"
            inactive_val = "1'b1" if reset_active == "low" else "1'b0"
            lines.append(f"    {reset} = {active_val};")
        if clk:
            lines.append("    repeat (2) @(posedge " + clk + ");")
        else:
            lines.append("    #2;")
        lines.append("    aux_check_outputs_known;")
        if reset:
            inactive_val = "1'b1" if reset_active == "low" else "1'b0"
            lines.append(f"    {reset} = {inactive_val};")
        for idx in range(8):
            for p in non_clock_inputs:
                lines.append(f"    {p.name} = {p.width}'d{(idx + 1) % max(2, 2 ** min(p.width, 8))};")
            if clk:
                lines.append("    @(posedge " + clk + ");")
            else:
                lines.append("    #1;")
            lines.append("    aux_cycle = aux_cycle + 1;")
            lines.append("    aux_check_outputs_known;")
        lines.append("    if (aux_failures == 0) $display(\"AUX_PASS: auxiliary diagnostics passed\");")
        lines.append("    else $display(\"AUX_FAIL: %0d auxiliary diagnostics failed\", aux_failures);")
        lines.append("    $finish;")
        lines.append("  end")
        return lines


class AuxSVAGenerator:
    """Generate private contract-derived SVA diagnostics.

    These assertions are never a final judge; they only provide repair evidence.
    """

    def generate(self, contract: AuxContract) -> str:
        ports = contract.ports
        outputs = [p for p in ports if p.direction == "output"]
        clk = contract.clock
        rst = contract.reset
        module_name = contract.module_name or "top_module"
        lines = ["module AuxVerifier("]
        for i, p in enumerate(ports):
            comma = "," if i < len(ports) - 1 else ""
            lines.append(f"  input logic{_sv_range(p.width)} {p.name}{comma}")
        lines.append(");")
        if not outputs:
            lines.append("  initial begin end")
        elif clk:
            disable = ""
            if rst:
                active = f"!{rst}" if contract.reset_active == "low" else rst
                disable = f" disable iff ({active})"
            for p in outputs:
                lines.append(
                    f"  assert property (@(posedge {clk}){disable} !$isunknown({p.name}));"
                )
        else:
            for p in outputs:
                lines.append(f"  always @* assert (!$isunknown({p.name}));")
        lines.append("endmodule")
        lines.append("")
        lines.append(f"bind {module_name} AuxVerifier aux_verifier_inst (.*);")
        return "\n".join(lines) + "\n"


def _sv_range(width: int) -> str:
    return "" if int(width) <= 1 else f" [{int(width) - 1}:0]"


def _render_instantiation(module_name: str, ports: list[ContractPort]) -> list[str]:
    lines = [f"  {module_name} dut ("]
    for i, p in enumerate(ports):
        comma = "," if i < len(ports) - 1 else ""
        lines.append(f"    .{p.name}({p.name}){comma}")
    lines.append("  );")
    return lines


def _extract_mismatch_count(log: str, failed_tests: list[str]) -> Optional[int]:
    text = "\n".join([log, *failed_tests])
    m = _MISMATCHES_RE.search(text)
    if m:
        return int(m.group(1))
    counts = [int(x.group(2)) for x in _PER_OUT_RE.finditer(text)]
    return sum(counts) if counts else None


def _extract_per_output_mismatches(log: str, failed_tests: list[str]) -> dict[str, int]:
    text = "\n".join([log, *failed_tests])
    out: dict[str, int] = {}
    for m in _PER_OUT_RE.finditer(text):
        out[m.group(1)] = max(out.get(m.group(1), 0), int(m.group(2)))
    for entry in failed_tests:
        if "Per-output mismatches:" not in entry:
            continue
        tail = entry.split("Per-output mismatches:", 1)[1]
        for pair in tail.split(","):
            if "=" not in pair:
                continue
            name, val = pair.split("=", 1)
            try:
                out[name.strip()] = max(out.get(name.strip(), 0), int(val.strip()))
            except ValueError:
                continue
    return out


def _extract_first_mismatch_time(log: str, failed_tests: list[str]) -> Optional[int]:
    text = "\n".join([log, *failed_tests])
    times = [int(m.group(1)) for m in _FIRST_TIME_RE.finditer(text)]
    return min(times) if times else None


def _diagnostic_quality(log: str, failed_tests: list[str]) -> float:
    text = "\n".join([log, *failed_tests])
    score = 0.0
    if _FIRST_TIME_RE.search(text):
        score += 0.4
    if _PER_OUT_RE.search(text):
        score += 0.4
    if _MISMATCHES_RE.search(text):
        score += 0.2
    return min(score, 1.0)


def build_official_trace_report(
    rtl: str,
    official_verdict: dict[str, Any] | VerificationVerdict,
) -> dict[str, Any]:
    """Build a compact trace-grounded repair artifact from official TB evidence."""
    verdict = _coerce_verdict(official_verdict)
    suspect_signals = sorted(
        verdict.per_output_mismatches,
        key=lambda s: -verdict.per_output_mismatches[s],
    )
    return {
        "source": "official_tb",
        "passed": verdict.passed,
        "pass_rate": verdict.pass_rate,
        "total_mismatches": verdict.mismatches,
        "first_mismatch_time": verdict.first_mismatch_time,
        "fail_outputs": [
            {"signal": name, "mismatches": cnt}
            for name, cnt in sorted(verdict.per_output_mismatches.items(), key=lambda kv: -kv[1])
        ],
        "failed_tests": verdict.failed_tests[:12],
        "error_msg": verdict.error_msg,
        "suspect_signals": suspect_signals,
        "suspect_blocks": _find_suspect_blocks(rtl, suspect_signals),
        "repair_policy": {
            "scope": "modify RTL candidate only",
            "must_rerun": "official_tb",
            "stop_condition": "official_tb_pass",
        },
    }


def _coerce_verdict(raw: dict[str, Any] | VerificationVerdict) -> VerificationVerdict:
    if isinstance(raw, VerificationVerdict):
        return raw
    return VerificationVerdict(
        passed=bool(raw.get("passed")),
        pass_rate=float(raw.get("pass_rate", 0.0) or 0.0),
        mismatches=raw.get("mismatches"),
        first_mismatch_time=raw.get("first_mismatch_time"),
        per_output_mismatches=dict(raw.get("per_output_mismatches") or {}),
        failed_tests=list(raw.get("failed_tests") or []),
        error_msg=raw.get("error_msg"),
        diagnostic_quality=float(raw.get("diagnostic_quality", 0.0) or 0.0),
    )


def _find_suspect_blocks(rtl: str, signals: list[str]) -> list[dict[str, Any]]:
    if not rtl or not signals:
        return []
    lines = rtl.splitlines()
    hits: list[tuple[int, int]] = []
    signal_res = [re.compile(rf"\b{re.escape(sig)}\b") for sig in signals if sig]
    for idx, line in enumerate(lines):
        if not any(rx.search(line) for rx in signal_res):
            continue
        stripped = line.strip()
        priority = 0
        if stripped.startswith(("assign", "always", "always_ff", "always_comb")):
            priority = 2
        elif any(op in stripped for op in ("<=", "=")) and not stripped.startswith(("input", "output", "module")):
            priority = 1
        hits.append((priority, idx))
    out: list[dict[str, Any]] = []
    for _priority, idx in sorted(hits, key=lambda x: (-x[0], x[1])):
        start = max(0, idx - 2)
        end = min(len(lines), idx + 3)
        out.append({
            "start_line": start + 1,
            "end_line": end,
            "code_snippet": "\n".join(lines[start:end]),
        })
        if len(out) >= 8:
            break
    return out


def rank_candidates_official_first(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank candidates while keeping official golden TB as the dominant oracle."""
    real = [c for c in candidates if not c.get("candidate_shortfall")]
    markers = [c for c in candidates if c.get("candidate_shortfall")]
    for i, c in enumerate(real):
        c.setdefault("original_candidate_index", i)
        c["selected"] = False

    def verdict(c: dict[str, Any], key: str) -> VerificationVerdict:
        raw = c.get(key)
        if isinstance(raw, VerificationVerdict):
            return raw
        if isinstance(raw, dict):
            return _coerce_verdict(raw)
        reward = c.get("reward") or {}
        pr = float(reward.get("sim", 0.0) or 0.0)
        return VerificationVerdict(passed=pr >= 1.0, pass_rate=pr)

    def key(c: dict[str, Any]) -> tuple:
        official = verdict(c, "official_verdict")
        aux = verdict(c, "aux_verdict")
        reward = c.get("reward") or {}
        mismatch_rank = -official.mismatches if official.mismatches is not None else -10**12
        first_time_rank = official.first_mismatch_time if official.first_mismatch_time is not None else -1
        return (
            official.passed,
            official.pass_rate,
            mismatch_rank,
            first_time_rank,
            aux.passed,
            aux.diagnostic_quality,
            bool(c.get("formal_proven") or float(reward.get("formal", 0.0) or 0.0) >= 1.0),
            float(reward.get("synth", 0.0) or 0.0),
            float(reward.get("syntax", 0.0) or 0.0),
            -int(c.get("original_candidate_index", 0) or 0),
        )

    ordered = sorted(real, key=key, reverse=True)
    if ordered:
        ordered[0]["selected"] = True
    for c in markers:
        c.setdefault("original_candidate_index", None)
        c["selected"] = False
    return ordered + markers
