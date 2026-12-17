"""Build deterministic, leakage-screened SketchPlanner SFT splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train.strategy_data import normalize_training_record


def _normalized_text(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", str(text or ""), flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"\b(?:prob|problem|task)[-_ ]?\d+\b", " ", text, flags=re.I)
    text = re.sub(r"\bmodule\s+[A-Za-z_$][\w$]*", "module top", text, flags=re.I)
    return " ".join(re.findall(r"[a-z0-9_$'`]+|\S", text.lower()))


def _normalized_task_name(task_id: str) -> str:
    value = str(task_id or "").strip().lower()
    value = value.split("::", 1)[0]
    value = re.sub(r"^prob\d+[_-]*", "", value)
    return re.sub(r"[^a-z0-9]+", "", value)


def _fingerprint(spec: dict) -> dict:
    desc = _normalized_text(spec.get("description") or "")
    sig = _normalized_text(spec.get("module_signature") or "")
    tokens = desc.split()
    shingles = {" ".join(tokens[i:i + 5]) for i in range(max(1, len(tokens) - 4))}
    if len(tokens) < 5:
        shingles = {desc}
    exact = hashlib.sha256(f"{desc}\n{sig}".encode()).hexdigest()
    return {"description": desc, "signature": sig, "shingles": shingles, "exact": exact}


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _spec_from_row(row: dict) -> dict:
    return row.get("spec") if isinstance(row.get("spec"), dict) else row


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def _containment(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def _design_group(task_id: str) -> str:
    value = str(task_id or "").strip().lower().split("::adaptive", 1)[0]
    return re.sub(r"_block_\d+$", "", value)


def _read_input(raw: dict, before_teacher: bool) -> dict:
    if not before_teacher:
        return normalize_training_record(raw)
    spec = _spec_from_row(raw)
    public = {key: str(spec.get(key) or "") for key in ("task_id", "description", "module_signature")}
    if not public["task_id"] or not public["description"]:
        raise ValueError("missing public task id or description")
    return {"task_id": public["task_id"], "spec": public, "source": raw.get("source"),
            "example_type": "initial"}


def _split_components(inputs: list[Path], before_teacher: bool = False) -> dict[str, str]:
    # Transitive union across task/design IDs and exact public specifications.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    for path in inputs:
        for raw in _iter_jsonl(path):
            try:
                rec = _read_input(raw, before_teacher)
            except Exception:
                continue  # Main pass records malformed rows.
            spec = rec["spec"]
            fp = "spec:" + _fingerprint(spec)["exact"]
            find(fp)
            task_id = str(spec.get("task_id") or rec.get("task_id") or "")
            group = _design_group(task_id)
            if group:
                union(fp, "design:" + group)
    return {key: find(key) for key in parent}


def build_clean_splits(inputs: list[Path], final_tests: list[tuple[str, Path]],
                       output_dir: Path, near_threshold: float = 0.85, *, before_teacher: bool = False) -> dict:
    final_benchmarks = {name for name, _ in final_tests}
    final_rows = []
    shingle_index: dict[str, set[int]] = defaultdict(set)
    exact_final = set()
    final_task_names: dict[str, tuple[str, str]] = {}
    signature_index: dict[str, set[int]] = defaultdict(set)
    for benchmark, path in final_tests:
        for row in _iter_jsonl(path):
            spec = _spec_from_row(row)
            fp = _fingerprint(spec)
            idx = len(final_rows)
            final_rows.append((benchmark, str(spec.get("task_id") or ""), fp))
            final_id = str(spec.get("task_id") or "")
            normalized_name = _normalized_task_name(final_id)
            if normalized_name:
                final_task_names[normalized_name] = (benchmark, final_id)
            exact_final.add(fp["exact"])
            signature_index[fp["signature"]].add(idx)
            for shingle in fp["shingles"]:
                shingle_index[shingle].add(idx)

    split_components = _split_components(inputs, before_teacher)
    accepted = {"train": [], "valid": [], "dev": []}
    rejection_ledger = []
    seen_train = set()
    stats = Counter()
    for input_path in inputs:
        for raw in _iter_jsonl(input_path):
            try:
                rec = _read_input(raw, before_teacher)
            except Exception as exc:
                stats[f"invalid:{type(exc).__name__}"] += 1
                continue
            spec = rec["spec"]
            fp = _fingerprint(spec)
            task_id = str(spec.get("task_id") or rec.get("task_id") or "")
            source = str(rec.get("source") or (spec.get("metadata") or {}).get("source") or input_path.stem)
            kind = rec["example_type"]
            if kind == "adaptive":
                target_payload = json.dumps({
                    "execution_state": rec["execution_state"],
                    "adaptation_decision": rec["adaptation_decision"],
                }, sort_keys=True, ensure_ascii=False, default=str)
                unique_key = f"adaptive::{fp['exact']}::{hashlib.sha256(target_payload.encode()).hexdigest()}"
            else:
                unique_key = f"initial::{fp['exact']}"
            if unique_key in seen_train:
                stats["duplicate_train"] += 1
                continue
            source_parts = source.split(":")
            reason = (
                "final_source_split"
                if len(source_parts) >= 2
                and source_parts[0] in final_benchmarks
                and source_parts[1] == "test"
                else None
            )
            match = None
            score = 0.0
            normalized_name = _normalized_task_name(task_id)
            if reason is not None:
                score = 1.0
            elif normalized_name and normalized_name in final_task_names:
                reason = "task_id_final_match"
                match = final_task_names[normalized_name]
                score = 1.0
            elif fp["exact"] in exact_final:
                reason = "exact_final_match"
                score = 1.0
            else:
                candidates = set(signature_index.get(fp["signature"], set()))
                for shingle in fp["shingles"]:
                    candidates.update(shingle_index.get(shingle, set()))
                for idx in candidates:
                    benchmark, final_id, final_fp = final_rows[idx]
                    jaccard = _jaccard(fp["shingles"], final_fp["shingles"])
                    containment = (
                        _containment(fp["shingles"], final_fp["shingles"])
                        if min(len(fp["shingles"]), len(final_fp["shingles"])) >= 8
                        else 0.0
                    )
                    current = max(jaccard, containment)
                    if current > score:
                        score = current
                        match = (benchmark, final_id)
                        reason = (
                            "contained_final_match"
                            if containment >= near_threshold and containment > jaccard
                            else None
                        )
                if score >= near_threshold and reason is None:
                    reason = "near_final_match"
            if reason:
                rejection_ledger.append({
                    "source": source,
                    "task_id": task_id,
                    "reason": reason,
                    "score": round(score, 6),
                    "matched_benchmark": match[0] if match else None,
                    "matched_task_id": match[1] if match else None,
                })
                stats[reason] += 1
                continue
            seen_train.add(unique_key)
            clean = rec
            clean_spec = dict(clean["spec"])
            clean_spec["testbench"] = None
            clean_spec["reference_rtl"] = None
            clean_spec["metadata"] = {
                "source": source,
                "training_protocol": "grpo_cfa_v1",
            }
            clean["spec"] = clean_spec
            clean["source"] = source
            clean["label_provenance"] = str(
                clean.get("label_provenance") or clean.get("source") or "unknown"
            )
            audit_id = hashlib.sha256(f"{source}\n{task_id}\n{fp['exact']}".encode()).hexdigest()[:16]
            clean["decontamination_audit_id"] = audit_id
            group = split_components["spec:" + fp["exact"]]
            clean["split_group"] = group
            bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 1000
            split = "train" if bucket < 800 else "valid" if bucket < 900 else "dev"
            clean["split"] = split
            accepted[split].append(clean)
            stats[f"accepted_{split}"] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in accepted.items():
        (output_dir / f"sft_{split}.jsonl").write_text("".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ), encoding="utf-8", newline="\n")
    (output_dir / "rejection_ledger.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rejection_ledger
    ), encoding="utf-8", newline="\n")
    manifest = {
        "schema_version": "grpo_cfa_clean_split_v2_grouped",
        "inputs": [str(path) for path in inputs],
        "final_tests": [{"benchmark": name, "path": str(path)} for name, path in final_tests],
        "near_threshold": near_threshold,
        "counts": dict(stats),
        "split_hash": "sha256(transitive design-ID/exact-public-spec component) modulo 1000; 800/100/100",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, action="append", required=True)
    ap.add_argument("--final-test", action="append", required=True,
                    help="NAME=PATH; may be repeated")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--near-threshold", type=float, default=0.85)
    ap.add_argument("--before-teacher", action="store_true", help="filter raw public tasks and split before generating labels")
    args = ap.parse_args()
    final_tests = []
    for item in args.final_test:
        name, path = item.split("=", 1)
        final_tests.append((name, Path(path)))
    report = build_clean_splits(args.input, final_tests, args.output_dir, args.near_threshold, before_teacher=args.before_teacher)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
