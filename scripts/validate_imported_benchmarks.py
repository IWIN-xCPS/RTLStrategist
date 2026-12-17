"""Validate imported benchmark JSONL files at the loader/schema level.

Verifies that imported records are usable by BenchmarkLoader and that required
benchmark metadata survived normalization.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.loader import BenchmarkLoader
from src.eval.artifact_integrity import check_panel
from scripts.import_cvdp_cid03 import _top_from_env


PANEL_SIZES = {"verilogeval-v2": 156, "verilogeval-v2-ext": 209,
               "rtllm-v2": 50, "rtllm-v2.0": 50, "cvdp": 78}


REQUIRED_META = {
    "chipbench": ("benchmark",),
    "verilogeval-v2": ("benchmark",),
    "verilogeval-v2-ext": ("benchmark",),
    "rtllm-v2": ("benchmark",),
    "rtllm-v2.0": ("benchmark",),
    "cvdp": ("benchmark",),
}


def _nonempty(value: object) -> bool:
    return value is not None and str(value).strip() != ""


def _validate_spec(name: str, spec: dict) -> list[str]:
    errors: list[str] = []
    if not _nonempty(spec.get("task_id")):
        errors.append("missing task_id")
    if not _nonempty(spec.get("description")):
        errors.append("missing description")
    md = spec.get("metadata") or {}
    if not isinstance(md, dict):
        errors.append("metadata is not a dict")
        md = {}
    for key in REQUIRED_META.get(name, ()):
        if not _nonempty(md.get(key)):
            errors.append(f"metadata.{key} missing")

    if name in {"chipbench", "verilogeval-v2", "verilogeval-v2-ext", "rtllm-v2", "rtllm-v2.0"}:
        if name != "chipbench" and not (_nonempty(spec.get("module_signature")) or "module " in str(spec.get("description") or "")):
            errors.append("missing module_signature")
        if not _nonempty(spec.get("reference_rtl")):
            errors.append("missing reference_rtl")
        if not _nonempty(spec.get("testbench")):
            errors.append("missing testbench")
    elif name == "cvdp":
        if not _nonempty(spec.get("module_signature")):
            errors.append("missing module_signature")
        harness = md.get("cvdp_harness")
        if not isinstance(harness, dict) or not isinstance(harness.get("files"), dict) or not harness.get("files"):
            errors.append("missing metadata.cvdp_harness.files")

    signature = str(spec.get("module_signature") or "").strip()
    match = re.match(r"module\s+([A-Za-z_][A-Za-z0-9_$]*)", signature)
    top = match.group(1) if match else ""
    if name in PANEL_SIZES:
        expected = md.get("cvdp_top_module" if name == "cvdp" else "top_module")
        if not top or (expected and expected != top):
            errors.append("missing or inconsistent module name")
        if re.search(r"\(\s*(?:\.\.\.)?\s*\)\s*;", signature):
            errors.append("empty or placeholder port list")
        if name == "cvdp":
            files = harness.get("files") if isinstance(harness, dict) else None
            public_top = _top_from_env(str(files.get("src/.env") or "")) if isinstance(files, dict) else ""
            if public_top and public_top != top:
                errors.append("harness TOPLEVEL mismatch")
            if "(" not in signature and md.get("interface_source") != "description":
                errors.append("missing port specification source")
        if name.startswith("rtllm") and top and not re.search(
            rf"\b{re.escape(top)}\s+(?:#\s*\(|\w+\s*\()", str(spec.get("testbench") or "")
        ):
            errors.append("testbench has no matching DUT instance")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["verilogeval-v2", "verilogeval-v2-ext", "rtllm-v2", "rtllm-v2.0", "cvdp", "chipbench", "cfa"])
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--dataset-jsonl", type=Path, default=None, help="explicit JSONL path overriding --split lookup")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--report", default=None, help="optional JSON report path")
    ap.add_argument("--show-fails", type=int, default=10)
    ap.add_argument("--full-panel", action="store_true", help="require the complete paper benchmark size")
    args = ap.parse_args()

    specs = BenchmarkLoader.load(
        args.benchmark,
        args.split,
        source_path=args.dataset_jsonl,
    )
    if args.limit is not None:
        specs = specs[: args.limit]

    failures: list[dict] = []
    if not specs:
        failures.append({"task_id": "<dataset>", "errors": ["dataset is empty"]})
    if args.full_panel:
        try:
            check_panel(args.benchmark, specs)
        except ValueError as exc:
            failures.append({"task_id": "<dataset>", "errors": [str(exc)]})
    counts = Counter(row.get("task_id") for row in specs)
    for spec in specs:
        errs = _validate_spec(args.benchmark, spec)
        if counts[spec.get("task_id")] > 1:
            errs.append("duplicate task_id")
        if errs:
            failures.append({"task_id": spec.get("task_id"), "errors": errs})

    report = {
        "benchmark": args.benchmark,
        "split": args.split,
        "n": len(specs),
        "passed": max(0, len(specs) - len(failures)),
        "failed": len(failures),
        "failures": failures,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    for f in failures[: args.show_fails]:
        print(f"FAIL {f['task_id']}: {', '.join(f['errors'])}")
    if len(failures) > args.show_fails:
        print(f"... +{len(failures) - args.show_fails} more")

    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
