"""Import official CVDP cid003 non-agentic code-generation rows.

Input is the HuggingFace dataset directory downloaded from
`nvidia/cvdp-benchmark-dataset`. The importer keeps CVDP harness files in
metadata so EvalRunner can use a benchmark-specific official judge without
changing RTLSpec.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable


DEFAULT_FILES = (
    "cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl",
)
COMMERCIAL_FILES = (
    "cvdp_v1.1.0_nonagentic_code_generation_no_commercial.jsonl",
    "cvdp_v1.1.0_nonagentic_code_generation_commercial.jsonl",
)


def _read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _module_name_from_prompt(prompt: str) -> str:
    patterns = (
        r"\bmodule\s+named\b\s+[\x22\x27\x60]*([A-Za-z_][A-Za-z0-9_$]*)",
        r"\bmodule\s+name\b[ \t]*:\s*\x60?([A-Za-z_][A-Za-z0-9_$]*)",
        r"\bmodule\s+\x60([A-Za-z_][A-Za-z0-9_$]*)\x60",
        r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)\s*(?:#\s*)?\(",
    )
    for pat in patterns:
        m = re.search(pat, prompt or "", re.I)
        if m:
            return m.group(1)
    return ""


def _top_from_env(env_text: str) -> str:
    m = re.search(r"^\s*TOPLEVEL\s*=\s*([A-Za-z_][A-Za-z0-9_$]*)\s*$", env_text or "", re.M)
    return m.group(1) if m else ""


def _target_files(row: dict) -> list[str]:
    ctx = ((row.get("output") or {}).get("context") or {})
    return sorted(str(k) for k in ctx if str(k).startswith("rtl/"))


def _difficulty(categories: list) -> str | None:
    for item in categories:
        s = str(item)
        if s != "cid003":
            return s
    return None


def _normalize_row(row: dict, *, source_file: Path) -> dict | None:
    categories = [str(x) for x in (row.get("categories") or [])]
    if "cid003" not in categories:
        return None
    prompt = str((row.get("input") or {}).get("prompt") or "")
    input_context = (row.get("input") or {}).get("context")
    harness = row.get("harness") if isinstance(row.get("harness"), dict) else {}
    files = harness.get("files") if isinstance(harness.get("files"), dict) else {}
    env_text = str(files.get("src/.env") or "")
    # The published harness binds the DUT. Never infer ports from the solution.
    public_top = _top_from_env(env_text)
    top_module = public_top or _module_name_from_prompt(prompt)
    if not top_module:
        raise ValueError(f"{row.get('id')}: no public top-level name")
    from scripts.import_verilogeval import _extract_balanced_module_header, _strip_comments

    header = _extract_balanced_module_header(_strip_comments(prompt), require_name=top_module)
    if not header or not re.search(r"\b(input|output|inout)\b", header):
        header = None
    target_files = _target_files(row)
    metadata = {
        "benchmark": "cvdp",
        "subset": "cid003",
        "category": "cid003",
        "difficulty": _difficulty(categories),
        "cvdp_categories": categories,
        "cvdp_source_file": str(source_file),
        "cvdp_target_files": target_files,
        "cvdp_top_module": top_module,
        "interface_source": "public_declaration" if header else "description",
        "top_source": "harness" if public_top else "description",
        "cvdp_harness": {"files": files},
    }
    if isinstance(input_context, dict) and input_context:
        metadata["cvdp_input_context"] = input_context
    return {
        "task_id": str(row.get("id") or ""),
        "description": prompt,
        "module_signature": header or f"module {top_module}",
        "testbench": None,
        "reference_rtl": None,
        "metadata": metadata,
    }


def _input_files(input_dir: Path, filenames: list[str] | None, *, include_commercial: bool = False) -> list[Path]:
    names = filenames or list(COMMERCIAL_FILES if include_commercial else DEFAULT_FILES)
    files = [input_dir / n for n in names]
    present = [p for p in files if p.exists()]
    if not present:
        expected = ", ".join(str(p) for p in files)
        raise FileNotFoundError(
            "CVDP source JSONL missing. Expected one of: "
            f"{expected}. Download with: hf download "
            "nvidia/cvdp-benchmark-dataset --repo-type dataset --local-dir data/cvdp_raw"
        )
    return present


def import_cvdp_cid03(
    input_dir: Path,
    output: Path,
    filenames: list[str] | None = None,
    *,
    include_commercial: bool = False,
) -> int:
    rows: list[dict] = []
    seen: set[str] = set()
    for path in _input_files(input_dir, filenames, include_commercial=include_commercial):
        for row in _read_jsonl(path):
            norm = _normalize_row(row, source_file=path)
            if norm is None:
                continue
            task_id = norm["task_id"]
            if not task_id or task_id in seen:
                raise ValueError(f"missing or duplicate CVDP id {task_id!r}")
            seen.add(task_id)
            rows.append(norm)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="data/cvdp_raw")
    ap.add_argument("--output", default="data/cvdp/test.jsonl")
    ap.add_argument("--file", action="append", default=None,
                    help="source JSONL filename under --input-dir; repeatable")
    ap.add_argument("--include-commercial", action="store_true",
                    help="also include CVDP commercial simulator tasks")
    args = ap.parse_args()
    n = import_cvdp_cid03(
        Path(args.input_dir),
        Path(args.output),
        args.file,
        include_commercial=bool(args.include_commercial),
    )
    print(f"wrote {n} CVDP cid003 rows -> {args.output}")


if __name__ == "__main__":
    main()
