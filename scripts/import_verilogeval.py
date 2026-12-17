"""Import VerilogEval v2 (spec-to-rtl) or legacy v1 JSONL tasks into RTLStrategist JSONL.

Supported source layouts (NVlabs/verilog-eval):
  1. VerilogEval v2 (`dataset_spec-to-rtl/` or directory containing `*_test.sv`):
     - `<task_id>_prompt.txt` -> description (+ optional `module TopModule ...;`)
     - `<task_id>_test.sv`    -> testbench (exact match for --public-testbench-dir)
     - `<task_id>_ref.sv`     -> reference_rtl
  2. Legacy VerilogEval v1 (`data/VerilogEval_*.jsonl` + `descriptions/VerilogDescription_*.jsonl`).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


_MOD_DECL_RE = re.compile(r"(?m)^\s*module\s+([A-Za-z_][A-Za-z0-9_$]*)\b|\bmodule\s+(TopModule)\b")


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\r\n]*", " ", text)


def _balanced_paren(text: str, open_idx: int) -> int | None:
    if open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "(":
            depth += 1
        elif text[idx] == ")":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _extract_balanced_module_header(text: str, *, require_name: str | None = None) -> str | None:
    pat = (
        re.compile(r"\bmodule\s+" + re.escape(require_name) + r"\b")
        if require_name
        else re.compile(r"(?m)^\s*module\s+[A-Za-z_][A-Za-z0-9_$]*\b")
    )
    for m in pat.finditer(text):
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == "#":
            pos += 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
            end_p = _balanced_paren(text, pos)
            if end_p is None:
                continue
            pos = end_p + 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
        end_ports = _balanced_paren(text, pos)
        if end_ports is None:
            continue
        semi_idx = text.find(";", end_ports + 1)
        if semi_idx < 0 or text[end_ports + 1 : semi_idx].strip():
            continue
        header = " ".join(text[m.start() : semi_idx + 1].split())
        if not re.search(r"\b(?:input|output|inout)\b", header):
            end_mod = re.search(r"\bendmodule\b", text[semi_idx + 1 :])
            body = (
                text[semi_idx + 1 : semi_idx + 1 + end_mod.start()]
                if end_mod
                else text[semi_idx + 1 :]
            )
            body = re.sub(r"(?is)\bfunction\b.*?\bendfunction\b", " ", body)
            body = re.sub(r"(?is)\btask\b.*?\bendtask\b", " ", body)
            port_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", text[pos + 1 : end_ports]))
            tail = body
            seen_params: list[str] = []
            while decl := re.match(
                r"\s*(?:(parameter|localparam)\b[^;]*;|(?:input|output|inout)\b[^;]*;)",
                tail,
                flags=re.I,
            ):
                stmt = " ".join(decl.group(0).split())
                tail = tail[decl.end() :]
                if decl.group(1):
                    seen_params.append(stmt)
                    continue
                if port_names:
                    stripped = re.sub(r"\[[^\]]*\]", " ", stmt)
                    stripped = re.sub(
                        r"\b(?:input|output|inout|wire|reg|logic|signed|unsigned|tri|integer)\b",
                        " ",
                        stripped,
                        flags=re.I,
                    )
                    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", stripped))
                    if not (names & port_names):
                        continue
                for param_stmt in seen_params:
                    header += "\n  " + param_stmt
                seen_params.clear()
                header += "\n  " + stmt
        return header
    return None


def _extract_module_signature(prompt_text: str, ref_text: str) -> str:
    clean_prompt = _strip_comments(prompt_text)
    header = _extract_balanced_module_header(clean_prompt, require_name="TopModule")
    if header:
        return header
    clean_ref = _strip_comments(ref_text)
    ref_header = _extract_balanced_module_header(clean_ref)
    if ref_header:
        return re.sub(r"^module\s+\w+\b", "module TopModule", ref_header, count=1)
    return "module TopModule();"


def _detect_v2_dir(source_root: Path) -> Path | None:
    spec_to_rtl = source_root / "dataset_spec-to-rtl"
    if spec_to_rtl.is_dir() and any(spec_to_rtl.glob("*_test.sv")):
        return spec_to_rtl
    if any(source_root.glob("*_test.sv")):
        return source_root
    return None


def import_v2(dataset_dir: Path, out_path: Path, *, benchmark: str = "verilogeval-v2") -> int:
    rows: list[dict] = []
    skipped: list[str] = []
    for tb_path in sorted(dataset_dir.glob("*_test.sv")):
        task_id = tb_path.name[: -len("_test.sv")]
        ref_path = dataset_dir / f"{task_id}_ref.sv"
        if not ref_path.is_file():
            skipped.append(task_id)
            continue
        prompt_path = dataset_dir / f"{task_id}_prompt.txt"
        tb_text = _normalize_text(tb_path.read_text(encoding="utf-8"))
        ref_text = _normalize_text(ref_path.read_text(encoding="utf-8"))
        prompt_text = (
            _normalize_text(prompt_path.read_text(encoding="utf-8"))
            if prompt_path.is_file()
            else ""
        )
        rows.append({
            "task_id": task_id,
            "description": prompt_text.strip(),
            "module_signature": _extract_module_signature(prompt_text, ref_text),
            "testbench": tb_text,
            "reference_rtl": ref_text,
            "metadata": {"benchmark": benchmark, "variant": "spec-to-rtl"},
        })
    if not rows:
        raise ValueError(f"no VerilogEval tasks found under {dataset_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  {benchmark}: {len(rows)} -> {out_path}")
    if skipped:
        print(f"  skipped (missing *_ref.sv): {len(skipped)}")
    return len(rows)


def _load(p: Path) -> dict[str, dict]:
    out = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d["task_id"]] = d
    return out


def merge(source_root: Path, variant: str, out_path: Path) -> int:
    eval_p = source_root / "data" / f"VerilogEval_{variant}.jsonl"
    desc_p = source_root / "descriptions" / f"VerilogDescription_{variant}.jsonl"
    eval_idx = _load(eval_p)
    desc_idx = _load(desc_p)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for tid, e in sorted(eval_idx.items()):
            d = desc_idx.get(tid, {})
            row = {
                "task_id": tid,
                "description": d.get("detail_description", ""),
                "module_signature": e.get("prompt", ""),
                "testbench": e.get("test"),
                "reference_rtl": e.get("canonical_solution"),
                "metadata": {"benchmark": "verilogeval-v1", "variant": variant.lower()},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    print(f"  {variant}: {n} -> {out_path}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True,
                    help="checkout of NVlabs/verilog-eval (v2 dataset_spec-to-rtl or Veri-Sure extended split) or legacy v1")
    ap.add_argument("--benchmark", default="verilogeval-v2",
                    choices=["verilogeval-v2", "verilogeval-v2-ext"],
                    help="target benchmark tag for v2-style *_test.sv imports")
    ap.add_argument("--output", type=Path, default=None,
                    help="output JSONL path for v2/v2-ext import")
    ap.add_argument("--human-output", type=Path,
                    default=Path("data/verilogeval_v1_human/test.jsonl"))
    ap.add_argument("--machine-output", type=Path,
                    default=Path("data/verilogeval_v1_machine/test.jsonl"))
    args = ap.parse_args()
    v2_dir = _detect_v2_dir(args.source_root)
    if v2_dir is not None:
        default_out = (
            Path("data/verilogeval_v2_ext/test.jsonl")
            if args.benchmark == "verilogeval-v2-ext"
            else Path("data/verilogeval_v2/test.jsonl")
        )
        import_v2(v2_dir, args.output or default_out, benchmark=args.benchmark)
        return
    merge(args.source_root, "Human", args.human_output)
    merge(args.source_root, "Machine", args.machine_output)


if __name__ == "__main__":
    main()
