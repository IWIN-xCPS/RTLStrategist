"""Bind locally stored results to the requested task, settings and sealed decision."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def task_digest(spec: dict) -> str:
    # Optional annotations are bound separately to the run configuration.
    meta = dict(spec.get("metadata") or {})
    for key in ("reporting_family", "reporting_risk_vector", "cvdp_source_file"):
        meta.pop(key, None)
    return digest({**spec, "metadata": meta})


def _cvdp_top_from_env(env_text: str) -> str:
    match = re.search(r"^\s*TOPLEVEL\s*=\s*([A-Za-z_][A-Za-z0-9_$]*)", env_text, re.M)
    return match.group(1) if match else ""


def task_directory_name(task_id: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in task_id)[:120]
    if (not safe or safe.endswith(".")
            or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", safe.split(".")[0], re.I)):
        raise ValueError(f"invalid artifact directory for task {task_id!r}")
    return safe


def check_task_ids(specs: list[dict]) -> None:
    seen = {}
    for spec in specs:
        tid = spec["task_id"]
        key = task_directory_name(tid).casefold()
        if key in seen:
            raise ValueError(f"duplicate or colliding task ids: {seen[key]!r}, {tid!r}")
        seen[key] = tid


def load_result(root: Path, spec: dict, identity: str | None = None) -> dict:
    tid = spec["task_id"]
    directory = root / task_directory_name(tid)
    item = json.loads((directory / "result.json").read_bytes())
    if not isinstance(item, dict) or item.get("task_id") != tid:
        raise ValueError("wrong task id")
    scores = item.get("pass_at_k")
    if not isinstance(scores, dict) or type(scores.get("1")) is not bool:
        raise ValueError("missing boolean Pass@1")
    if item.get("eval_status") not in {"pass", "rtl_fail", "incomplete_infra", "incomplete_generation"}:
        raise ValueError("unknown evaluation status")
    if (item["eval_status"] == "pass") != scores["1"]:
        raise ValueError("inconsistent pass status")
    if identity is not None:
        if item.get("run_identity") != identity or item.get("spec_digest") != task_digest(spec):
            raise ValueError("settings or task content changed")
        if item["eval_status"].startswith("incomplete"):
            raise ValueError("incomplete evaluation")
        if item.get("submitted") is False:
            if scores["1"] or item.get("sealed_official_verdict") != {"passed": False}:
                raise ValueError("task without RTL cannot pass")
            return item
        receipt = json.loads((directory / "sealed_official_receipt.json").read_bytes())
        raw = (directory / "sealed_official_verdict.json").read_bytes()
        rtl = (directory / "final_selected_rtl.sv").read_bytes()
        verdict = {"passed": scores["1"]}
        observed = json.loads(raw)
        if (not isinstance(receipt, dict) or receipt.get("status") != "succeeded"
                or receipt.get("verdict") != verdict or item.get("sealed_official_verdict") != verdict
                or observed != verdict or type(observed["passed"]) is not bool
                or receipt.get("verdict_sha256") != hashlib.sha256(raw).hexdigest()
                or not isinstance(receipt.get("inputs"), dict)
                or receipt["inputs"].get("candidate_rtl_sha256") != hashlib.sha256(rtl).hexdigest()):
            raise ValueError("sealed verdict or final RTL mismatch")
    return item


def panel_digest(specs: list[dict]) -> str:
    """Canonical content, excluding installation paths and optional reporting labels."""
    rows = {}
    check_task_ids(specs)
    for spec in specs:
        meta = spec.get("metadata") or {}
        rows[spec["task_id"]] = [
            spec["description"], spec["module_signature"], spec.get("reference_rtl"),
            spec.get("testbench"), meta.get("cvdp_harness"), meta.get("cvdp_target_files"),
        ]
    return digest(rows)


def check_panel(benchmark: str, specs: list[dict]) -> None:
    manifest = json.loads((Path(__file__).resolve().parents[2] / "configs" / "benchmark_panels.json").read_bytes())
    entry = manifest.get(benchmark)
    if not entry or len(specs) != entry["size"] or panel_digest(specs) != entry["digest"]:
        raise ValueError(f"{benchmark}: incomplete or modified panel. Reimport the pinned release.")
    if benchmark == "cvdp":
        for spec in specs:
            meta = spec.get("metadata") or {}
            sig = str(spec.get("module_signature") or "").strip()
            match = re.match(r"module\s+([A-Za-z_][A-Za-z0-9_$]*)", sig)
            top = match.group(1) if match else ""
            expected = meta.get("cvdp_top_module")
            if not top or not expected or expected != top:
                raise ValueError(f"{benchmark}: missing or inconsistent cvdp_top_module for {spec.get('task_id')!r}")
            files = (meta.get("cvdp_harness") or {}).get("files") or {}
            public_top = _cvdp_top_from_env(str(files.get("src/.env") or "")) if isinstance(files, dict) else ""
            if public_top and public_top != expected:
                raise ValueError(f"{benchmark}: harness TOPLEVEL mismatch for {spec.get('task_id')!r}")
            if "(" not in sig and meta.get("interface_source") != "description":
                raise ValueError(f"{benchmark}: missing port specification source for {spec.get('task_id')!r}")
