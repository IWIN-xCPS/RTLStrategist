from __future__ import annotations

import json
from pathlib import Path

from scripts.build_strategy_clean_splits import build_clean_splits
from src.meta_agent.sketch_planner import heuristic_strategy_sketch


def _row(task_id: str, description: str) -> dict:
    spec = {
        "task_id": task_id,
        "description": description,
        "module_signature": "module counter(input clk, input rst, output [3:0] q);",
        "testbench": "module tb; secret stimulus; endmodule",
        "reference_rtl": "module counter; secret golden; endmodule",
        "metadata": {},
    }
    return {
        "task_id": task_id,
        "source": "source-a",
        "spec": spec,
        "strategy_sketch": heuristic_strategy_sketch(spec).to_dict(),
    }


def test_clean_split_rejects_final_match_and_strips_oracles(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(_row("leak", "Design a synchronous four bit counter with reset.")) + "\n"
        + json.dumps(_row("clean", "Design an edge detector with a one-cycle pulse.")) + "\n"
    )
    final = tmp_path / "final.jsonl"
    final.write_text(json.dumps({
        "task_id": "final-counter",
        "description": "Design a synchronous four bit counter with reset.",
        "module_signature": "module top(input clk, input rst, output [3:0] q);",
    }) + "\n")
    out = tmp_path / "clean"
    report = build_clean_splits([source], [("final", final)], out, near_threshold=0.8)
    rows = []
    for split in ("train", "valid", "dev"):
        rows.extend(json.loads(x) for x in (out / f"sft_{split}.jsonl").read_text().splitlines())
    assert [row["task_id"] for row in rows] == ["clean"]
    assert rows[0]["spec"]["testbench"] is None
    assert rows[0]["spec"]["reference_rtl"] is None
    assert rows[0]["decontamination_audit_id"]
    assert report["counts"]["exact_final_match"] == 1


def test_clean_split_keeps_initial_and_adaptive_rows_for_same_task(tmp_path: Path) -> None:
    initial = _row("clean", "Design an edge detector with a one-cycle pulse.")
    adaptive = {
        "task_id": "clean::adaptive",
        "source": "source-a",
        "example_type": "adaptive",
        "spec": initial["spec"],
        "execution_state": {
            "strategy_sketch": initial["strategy_sketch"],
            "failure_signature": "cycle_timing",
        },
        "adaptation_decision": {
            "strategy_delta": {"workflow_family": "fsm_state_table"}
        },
    }
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(initial) + "\n" + json.dumps(adaptive) + "\n")
    final = tmp_path / "final.jsonl"
    final.write_text(json.dumps({
        "task_id": "other",
        "description": "Design an unrelated arithmetic unit.",
        "module_signature": "module top(input [7:0] a,b, output [8:0] y);",
    }) + "\n")
    out = tmp_path / "clean"
    build_clean_splits([source], [("final", final)], out)
    rows = []
    for split in ("train", "valid", "dev"):
        rows.extend(json.loads(x) for x in (out / f"sft_{split}.jsonl").read_text().splitlines())
    assert {row["example_type"] for row in rows} == {"initial", "adaptive"}
    assert len({row["split"] for row in rows}) == 1


def test_clean_split_rejects_shorter_task_contained_in_expanded_final_prompt(
    tmp_path: Path,
) -> None:
    base = (
        "Implement one-hot state transition logic. State zero returns to state zero "
        "on a zero input and advances to state one on a one input. Derive all next "
        "state equations by inspection and produce two state-dependent outputs."
    )
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(_row("old-version", base)) + "\n")
    final = tmp_path / "final.jsonl"
    final.write_text(json.dumps({
        "task_id": "expanded-version",
        "description": (
            "Implement TopModule using the interface below. Inputs and outputs use "
            "the widths listed in the table. " + base + " The state vector may also "
            "contain multiple active bits, so the implementation must respond to "
            "every combination. Additional examples follow in this expanded prompt."
        ),
        "module_signature": "",
    }) + "\n")
    out = tmp_path / "clean"
    report = build_clean_splits([source], [("final", final)], out, near_threshold=0.85)
    assert sum(len((out / f"sft_{split}.jsonl").read_text().splitlines()) for split in ("train", "valid", "dev")) == 0
    assert report["counts"]["contained_final_match"] == 1


def test_clean_split_rejects_cross_version_normalized_task_name(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(_row(
        "lfsr32",
        "Build a shift register using XOR feedback taps and synchronous reset.",
    )) + "\n")
    final = tmp_path / "final.jsonl"
    final.write_text(json.dumps({
        "task_id": "Prob082_lfsr32",
        "description": "Implement a 32-bit Galois recurrence with the specified polynomial.",
        "module_signature": "",
    }) + "\n")
    out = tmp_path / "clean"
    report = build_clean_splits([source], [("final", final)], out)
    assert sum(len((out / f"sft_{split}.jsonl").read_text().splitlines()) for split in ("train", "valid", "dev")) == 0
    assert report["counts"]["task_id_final_match"] == 1


def test_clean_split_rejects_any_row_from_a_paper_final_test_source(tmp_path: Path) -> None:
    row = _row("unmatched-id", "An otherwise unmatched training prompt.")
    row["source"] = "paper-final:test"
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row) + "\n")
    final = tmp_path / "final.jsonl"
    final.write_text(json.dumps({
        "task_id": "different-id",
        "description": "A completely different held-out prompt.",
        "module_signature": "module other(input a, output y);",
    }) + "\n")
    out = tmp_path / "clean"
    report = build_clean_splits([source], [("paper-final", final)], out)
    assert sum(len((out / f"sft_{split}.jsonl").read_text().splitlines()) for split in ("train", "valid", "dev")) == 0
    assert report["counts"]["final_source_split"] == 1


def test_cross_source_design_blocks_are_split_as_one_component(tmp_path: Path) -> None:
    rows = []
    for i in range(40):
        row = _row(f"shared_design_block_{i}", f"Unique circuit behavior number {i} with clocked storage.")
        row["source"] = f"source-{i}"
        rows.append(row)
    # Exact-public-spec alias links another design ID transitively.
    alias = _row("alias_block_1", rows[0]["spec"]["description"])
    rows.append(alias)
    rows.append(_row("alias_block_2", "A second alias block with a distinct description."))
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "clean"
    build_clean_splits([source], [], out)
    accepted = [json.loads(s) for split in ["train", "dev", "valid"]
                for s in (out / f"sft_{split}.jsonl").read_text().splitlines()]
    assert len(accepted) == 41  # One exact duplicate removed, all distinct blocks retained.
    assert len({r["split"] for r in accepted}) == 1
    assert len({r["split_group"] for r in accepted}) == 1
    out2 = tmp_path / "reverse"
    source.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    build_clean_splits([source], [], out2)
    accepted2 = [json.loads(s) for split in ["train", "dev", "valid"]
                 for s in (out2 / f"sft_{split}.jsonl").read_text().splitlines()]
    assert {r["split_group"] for r in accepted2} == {r["split_group"] for r in accepted}
    assert {r["split"] for r in accepted2} == {r["split"] for r in accepted}
