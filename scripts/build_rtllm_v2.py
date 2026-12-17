"""Convert RTLLM v2.0 tasks into RTLStrategist eval jsonl.

Source layout: <source>/RTLLM_v2.0/<design>/
  design_description.txt   -> spec (NL + "Module name:" + ports)
  testbench.v              -> golden TB (pass marker "Your Design Passed")
  verified_<design>.v      -> reference RTL (module name verified_<design>)

Output: data/rtllm_v2/test.jsonl  with fields task_id/description/
  module_signature/testbench/reference_rtl/metadata.

TB pass-marker adaptation: RTLLM TB prints "===========Your Design Passed==========="
on success and "===========Error===========" on failure. RTLStrategist's simulator
scans for PASS:/FAIL:. We append a translation shim is NOT possible (Verilog runs
once); instead we rewrite the two $display strings to emit "PASS: rtllm" / "FAIL:
rtllm" so _scan_pass_fail (rule 3) picks them up — single PASS or single FAIL,
giving pass_rate 1.0 or 0.0.

Module-name note: each TB instantiates `<design> uut(...)` (e.g. `accu uut`), so the
generated RTL MUST be named <design> (not verified_<design>). We expose that via
module_signature derived from the reference's port list but renamed to <design>.

Usage:
  python scripts/build_rtllm_v2.py --source /path/to/RTLLM_v2.0
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

PASS_MARK = "===========Your Design Passed==========="
FAIL_MARK = "===========Error==========="


def adapt_tb(tb: str) -> str:
    """Rewrite RTLLM pass/fail $display strings to RTLStrategist PASS:/FAIL: markers."""
    tb = tb.replace(PASS_MARK, "PASS: rtllm")
    tb = tb.replace(FAIL_MARK, "FAIL: rtllm")
    return tb


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\r\n]*", " ", text)


def _balanced_group(text: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx >= len(text) or text[open_idx] != "(":
        return None
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx], idx
    return None


def module_sig_from_ref(ref_rtl: str, design: str) -> str:
    """Extract `module ...(...);` header from reference, rename to <design>."""
    cleaned = _strip_comments(ref_rtl)
    pattern = re.compile(r"\bmodule\s+(?:verified_)?" + re.escape(design) + r"\b")
    matches = list(pattern.finditer(cleaned))
    if not matches:
        matches = list(re.finditer(r"\bmodule\s+[a-zA-Z_][a-zA-Z0-9_$]*\b", cleaned))
    if not matches:
        return f"module {design}(...);"
    m = matches[-1]
    pos = m.end()
    params = ""
    while pos < len(cleaned) and cleaned[pos].isspace():
        pos += 1
    if pos < len(cleaned) and cleaned[pos] == "#":
        pos += 1
        while pos < len(cleaned) and cleaned[pos].isspace():
            pos += 1
        grp = _balanced_group(cleaned, pos)
        if grp is None:
            return f"module {design}(...);"
        inner_p, end_p = grp
        params = f"#({' '.join(inner_p.split())})"
        pos = end_p + 1
        while pos < len(cleaned) and cleaned[pos].isspace():
            pos += 1
    grp = _balanced_group(cleaned, pos)
    if grp is None:
        return f"module {design}(...);"
    inner_ports, end_ports = grp
    ports = re.sub(r"\s+", " ", inner_ports).strip()
    param_part = f"{params} " if params else ""
    header = f"module {design} {param_part}({ports});".strip()
    if not re.search(r"\b(?:input|output|inout)\b", ports, re.I):
        end_mod = re.search(r"\bendmodule\b", cleaned[end_ports:])
        body = cleaned[end_ports + 1 : end_ports + end_mod.start()] if end_mod else cleaned[end_ports + 1 :]
        body = re.sub(r"(?is)\bfunction\b.*?\bendfunction\b", " ", body)
        body = re.sub(r"(?is)\btask\b.*?\bendtask\b", " ", body)
        port_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", ports))
        decls = []
        for dm in re.finditer(r"\b(?:input|output|inout)\b[^;]*;", body, re.I):
            decl = " ".join(dm.group(0).split())
            if port_names:
                stripped = re.sub(r"\[[^\]]*\]", " ", decl)
                stripped = re.sub(
                    r"\b(?:input|output|inout|wire|reg|logic|signed|unsigned|tri|integer)\b",
                    " ",
                    stripped,
                    flags=re.I,
                )
                names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", stripped))
                if not (names & port_names):
                    continue
            decls.append(decl)
        if decls:
            return header + "\n  " + "\n  ".join(decls)
    return header


def _rename_ref_module(ref_rtl: str, design: str) -> str:
    """Rename non-comment `module verified_<design>` declaration to `module <design>`."""
    pat = re.compile(
        r"(//[^\r\n]*|/\*.*?\*/)|(\bmodule\s+verified_" + re.escape(design) + r"\b)",
        re.S,
    )
    replaced = False

    def _sub(match: re.Match[str]) -> str:
        nonlocal replaced
        if match.group(1) is not None:
            return match.group(1)
        if not replaced:
            replaced = True
            return f"module {design}"
        return match.group(2)

    out = pat.sub(_sub, ref_rtl)
    if replaced:
        return out
    fb_pat = re.compile(r"(//[^\r\n]*|/\*.*?\*/)|(\bmodule\s+verified_[A-Za-z0-9_$]+\b)", re.S)
    matches = [m for m in fb_pat.finditer(ref_rtl) if m.group(2) is not None]
    if not matches:
        return out
    last = matches[-1]
    return ref_rtl[: last.start(2)] + f"module {design}" + ref_rtl[last.end(2) :]


def build(source: Path, output: Path) -> int:
    rows = []
    skipped = []
    design_dirs = sorted({p.parent.resolve() for p in source.rglob("design_description.txt")})
    if not design_dirs:
        raise ValueError(f"no RTLLM designs found under {source}")
    for d in design_dirs:
        if not d.is_dir():
            continue
        name = d.name
        desc_f = d / "design_description.txt"
        tb_f = d / "testbench.v"
        refs = sorted(d.glob("verified_*.v"))
        if not (desc_f.exists() and tb_f.exists() and refs):
            skipped.append(name)
            continue
        desc = desc_f.read_text(encoding="utf-8", errors="replace")
        tb = adapt_tb(tb_f.read_text(encoding="utf-8", errors="replace"))
        ref = refs[0].read_text(encoding="utf-8", errors="replace")
        # reference module renamed to <design> so it matches the TB instantiation
        # v2.0 has a misspelled directory. Preserve task identity separately.
        top = name
        if name == "fixed_point_substractor" and re.search(
            r"\bfixed_point_subtractor\s+(?:#\s*\(|\w+\s*\()", _strip_comments(tb)
        ):
            top = "fixed_point_subtractor"
        ref_renamed = _rename_ref_module(ref, top)
        aux_files: dict[str, str] = {}
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.name == "design_description.txt":
                continue
            if f.suffix.lower() in {".dat", ".txt", ".mem", ".hex"}:
                aux_files[f.name] = f.read_text(encoding="utf-8", errors="replace")
        metadata: dict[str, object] = {"benchmark": "rtllm-v2.0", "top_module": top}
        if aux_files:
            metadata["testbench_files"] = aux_files
        rows.append({
            "task_id": name,
            "description": desc,
            "module_signature": module_sig_from_ref(ref, top),
            "testbench": tb,
            "reference_rtl": ref_renamed,
            "metadata": metadata,
        })
    if not rows:
        raise ValueError(f"no valid RTLLM designs found under {source} (skipped={skipped})")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} designs -> {output}")
    if skipped:
        print(f"skipped (missing files): {skipped}")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True,
                    help="RTLLM_v2.0 testbench directory")
    ap.add_argument("--output", type=Path,
                    default=Path("data/rtllm_v2/test.jsonl"))
    args = ap.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
