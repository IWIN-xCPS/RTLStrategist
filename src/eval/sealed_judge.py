from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from src.eval.official_aux import run_cvdp_harness
from src.reward.quality_tb import strict_training_verdict
from src.utils.subprocess_utils import run_process_group, scrub_sensitive_env
from src.workers.simulator import SimulatorAgent, validate_aux_files

_SPOOF_MARKER_RE = re.compile(
    r"Mismatches:|No mismatched samples|Total mismatched samples|Your Design Passed|"
    r"PASS:\s*rtllm|\bPASS:|SIMULATION PASSED|AUX_PASS:|Test completed with 0 failures",
    re.IGNORECASE,
)
_DISALLOWED_CANDIDATE_CONSTRUCT_RE = re.compile(
    r"\bRefModule\b|"
    r"\b(?:tb|testbench|stim_top|good1|ref_dut)\s*\.|"
    r"\$root\s*\.|"
    r"\b(?:force|release|bind|defparam)\b|"
    r"\$\s*(?:finish|stop|fatal|exit|system|c(?:32|64)?|writemem[hb])\b|"
    r"`(?:include|define|undef|undefall|systemc_\w+|pragma|protect)\b|"
    r'\b(?:import|export)\s+"DPI(?:-C)?"',
    re.IGNORECASE,
)


def candidate_rtl_is_disallowed(rtl: str, *, scoring: bool = False) -> bool:
    """Return True if candidate RTL contains spoofed verdict markers or harness-escape constructs."""
    cleaned = re.sub(
        r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*.*?\*/',
        lambda m: m.group() if m.group().startswith('"') else " ", str(rtl or ""), flags=re.S,
    )
    if _SPOOF_MARKER_RE.search(cleaned):
        return True
    if scoring and re.search(
        r"\$(?:f?(?:display|write|monitor|strobe)[boh]?|info|warning|error|fopen|readmem[hb]|dump\w*)\b",
        cleaned, re.I,
    ):
        return True
    return bool(_DISALLOWED_CANDIDATE_CONSTRUCT_RE.search(cleaned))
_ORIG_SUBPROCESS_RUN = subprocess.run


def _exec_judge_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_sec: float):
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
    return run_process_group(
        cmd,
        cwd=cwd,
        env=env,
        timeout=timeout_sec,
        text=False,
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verdict_bytes(verdict: dict) -> bytes:
    return (json.dumps(verdict, indent=2) + "\n").encode("utf-8")


def _read_verdict(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    verdict = json.loads(raw)
    if (
        not isinstance(verdict, dict)
        or set(verdict) != {"passed"}
        or not isinstance(verdict.get("passed"), bool)
    ):
        raise ValueError("sealed judge returned an invalid verdict")
    return verdict, raw


def _write_receipt(path: Path | None, receipt: dict[str, Any]) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _prepend_reference(rtl: str, testbench: str, reference_rtl: str) -> str:
    if reference_rtl and "RefModule" in testbench and "module RefModule" not in testbench:
        return reference_rtl + "\n\n" + rtl
    return rtl


def _minimal_verdict(sim_result, simulator: str) -> dict:
    pass_rate = float(getattr(sim_result, "pass_rate", 0.0) or 0.0)
    err = getattr(sim_result, "error_msg", None)
    return {"passed": bool(pass_rate >= 1.0 and err is None)}


def _judge_files(workdir: Path, simulator: str, timeout_sec: int) -> dict:
    rtl = (workdir / "candidate.sv").read_text(encoding="utf-8")
    testbench = (workdir / "official_tb.sv").read_text(encoding="utf-8")
    reference_rtl = (workdir / "reference.sv").read_text(encoding="utf-8")
    if not testbench.strip():
        raise RuntimeError("official testbench missing")
    if candidate_rtl_is_disallowed(rtl, scoring=True):
        return {"passed": False}
    full_rtl = _prepend_reference(rtl, testbench, reference_rtl)
    aux_path = workdir / "aux_files.json"
    aux_files = validate_aux_files(json.loads(aux_path.read_text(encoding="utf-8"))) if aux_path.is_file() else {}
    # The sealed verdict uses only the testbench result. VCD instrumentation can crash Verilator.
    result = SimulatorAgent(simulator, trace=False).run(
        full_rtl,
        testbench,
        timeout_sec=timeout_sec,
        aux_files=aux_files,
    )
    error = result.error_msg or ""
    if (
        error in {"verilator not on PATH", "iverilog or vvp not on PATH"}
        or error.startswith(("simulator wrapper crash:", "verilator binary missing:"))
        or "timeout" in error.lower()
    ):
        raise RuntimeError(f"official simulator infrastructure error: {error}")
    strict = strict_training_verdict(testbench, result)
    return _minimal_verdict(result, simulator) if strict is None else {"passed": strict and result.error_msg is None}


def _judge_cvdp_files(workdir: Path, timeout_sec: int) -> dict:
    rtl = (workdir / "candidate.sv").read_text(encoding="utf-8")
    if candidate_rtl_is_disallowed(rtl, scoring=True):
        return {"passed": False}
    metadata = json.loads((workdir / "metadata.json").read_text(encoding="utf-8"))
    result = run_cvdp_harness(
        rtl,
        metadata,
        workdir / "execution",
        timeout_sec=timeout_sec,
        python_executable=sys.executable,
    )
    if result.get("infra_failure") or type(result.get("passed")) is not bool:
        raise RuntimeError("CVDP harness did not return a candidate verdict")
    return {"passed": result["passed"]}


def run_sealed_official_judge(
    rtl: str,
    *,
    testbench: str,
    reference_rtl: str,
    simulator: str = "verilator",
    timeout_sec: int = 180,
    output_path: Path | None = None,
    receipt_path: Path | None = None,
    aux_files: dict[str, str] | None = None,
) -> dict:
    validated_aux = validate_aux_files(aux_files)
    aux_raw = json.dumps(validated_aux, sort_keys=True, ensure_ascii=False).encode("utf-8") if validated_aux else None
    effective_rtl = _prepend_reference(rtl, testbench, reference_rtl)
    inputs: dict[str, Any] = {
        "candidate_rtl_sha256": _sha256(rtl.encode("utf-8")),
        "effective_rtl_sha256": _sha256(effective_rtl.encode("utf-8")),
        "testbench_sha256": _sha256(testbench.encode("utf-8")),
        "reference_rtl_sha256": _sha256(reference_rtl.encode("utf-8")),
    }
    if aux_raw is not None:
        inputs["aux_files_sha256"] = _sha256(aux_raw)
    receipt: dict[str, Any] = {
        "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
        "status": "unknown",
        "judge": "verilog_tb",
        "simulator": simulator,
        "timeout_sec": int(timeout_sec),
        "returncode": None,
        "timed_out": False,
        "verdict_sha256": None,
        "inputs": inputs,
        "judge_code_sha256": _sha256(Path(__file__).read_bytes()),
        "simulator_code_sha256": _sha256((Path(__file__).resolve().parents[1] / "workers" / "simulator.py").read_bytes()),
        "quality_tb_code_sha256": _sha256((Path(__file__).resolve().parents[1] / "reward" / "quality_tb.py").read_bytes()),
    }
    verdict_raw: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="rtlstrategist-sealed-judge-") as tmp:
        workdir = Path(tmp)
        (workdir / "candidate.sv").write_text(rtl, encoding="utf-8")
        (workdir / "official_tb.sv").write_text(testbench, encoding="utf-8")
        (workdir / "reference.sv").write_text(reference_rtl, encoding="utf-8")
        if aux_raw is not None:
            (workdir / "aux_files.json").write_bytes(aux_raw)
        result_path = workdir / "verdict.json"
        cmd = [
            sys.executable,
            "-m",
            "src.eval.sealed_judge",
            "--worker",
            "--workdir",
            str(workdir),
            "--simulator",
            simulator,
            "--timeout-sec",
            str(int(timeout_sec)),
            "--output",
            str(result_path),
        ]
        try:
            completed = _exec_judge_subprocess(
                cmd,
                cwd=Path(__file__).resolve().parents[2],
                env=scrub_sensitive_env(),
                timeout_sec=max(1, int(timeout_sec)) + 30,
            )
            receipt["returncode"] = completed.returncode
            if completed.returncode == 0 and result_path.exists():
                try:
                    verdict, verdict_raw = _read_verdict(result_path)
                    receipt["status"] = "succeeded"
                    receipt["verdict_sha256"] = _sha256(verdict_raw)
                except (OSError, ValueError, TypeError):
                    verdict = {"passed": False}
            else:
                verdict = {"passed": False}
        except subprocess.TimeoutExpired:
            receipt["timed_out"] = True
            verdict = {"passed": False}
    receipt["verdict"] = verdict
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(verdict_raw if verdict_raw is not None else _verdict_bytes(verdict))
    _write_receipt(receipt_path, receipt)
    return verdict


def run_sealed_cvdp_judge(
    rtl: str,
    *,
    metadata: dict,
    timeout_sec: int = 180,
    output_path: Path | None = None,
    receipt_path: Path | None = None,
) -> dict:
    metadata_raw = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    receipt: dict[str, Any] = {
        "schema_version": "rtlstrategist.sealed_judge_receipt.v1",
        "status": "unknown",
        "judge": "cvdp_python_harness",
        "timeout_sec": int(timeout_sec),
        "returncode": None,
        "timed_out": False,
        "verdict_sha256": None,
        "inputs": {
            "candidate_rtl_sha256": _sha256(rtl.encode("utf-8")),
            "metadata_sha256": _sha256(metadata_raw),
        },
        "judge_code_sha256": _sha256(Path(__file__).read_bytes()),
        "simulator_code_sha256": _sha256((Path(__file__).resolve().parents[1] / "workers" / "simulator.py").read_bytes()),
        "quality_tb_code_sha256": _sha256((Path(__file__).resolve().parents[1] / "reward" / "quality_tb.py").read_bytes()),
    }
    verdict_raw: bytes | None = None
    with tempfile.TemporaryDirectory(prefix="rtlstrategist-sealed-cvdp-") as tmp:
        workdir = Path(tmp)
        (workdir / "candidate.sv").write_text(rtl, encoding="utf-8")
        (workdir / "metadata.json").write_bytes(metadata_raw)
        result_path = workdir / "verdict.json"
        cmd = [
            sys.executable,
            "-m",
            "src.eval.sealed_judge",
            "--worker",
            "--cvdp",
            "--workdir",
            str(workdir),
            "--timeout-sec",
            str(int(timeout_sec)),
            "--output",
            str(result_path),
        ]
        try:
            completed = _exec_judge_subprocess(
                cmd,
                cwd=Path(__file__).resolve().parents[2],
                env=scrub_sensitive_env(),
                timeout_sec=max(1, int(timeout_sec)) + 30,
            )
            receipt["returncode"] = completed.returncode
            if completed.returncode == 0 and result_path.exists():
                try:
                    verdict, verdict_raw = _read_verdict(result_path)
                    receipt["status"] = "succeeded"
                    receipt["verdict_sha256"] = _sha256(verdict_raw)
                except (OSError, ValueError, TypeError):
                    verdict = {"passed": False}
            else:
                verdict = {"passed": False}
        except subprocess.TimeoutExpired:
            receipt["timed_out"] = True
            verdict = {"passed": False}
    verdict = {"passed": bool(verdict.get("passed"))}
    receipt["verdict"] = verdict
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(verdict_raw if verdict_raw is not None else _verdict_bytes(verdict))
    _write_receipt(receipt_path, receipt)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cvdp", action="store_true")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--simulator", default="verilator")
    parser.add_argument("--timeout-sec", type=int, default=180)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.worker or args.workdir is None or args.output is None:
        parser.error("sealed judge must be invoked with --worker, --workdir, and --output")
    verdict = (
        _judge_cvdp_files(args.workdir, args.timeout_sec)
        if args.cvdp
        else _judge_files(args.workdir, args.simulator, args.timeout_sec)
    )
    args.output.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
