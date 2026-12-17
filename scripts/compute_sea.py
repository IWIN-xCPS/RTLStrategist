#!/usr/bin/env python3
"""Offline Strategy-Evidence Alignment scorer for saved eval artifacts."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval.sea import (
    RELIABILITY,
    SEMANTIC_RISKS,
    _text_risk,
    modality_vector,
    repair_drift_rate,
    risk_targeted_revision,
    revision_target_vector,
    score_candidate,
)
from src.eval.reference_delta import (
    build_reference_delta_diagnosis,
    official_repair_improved,
)
from src.utils.pricing import PRICE_PER_M_USD, cost_usd


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(errors="ignore"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _read_text_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.read_text(errors="ignore")
    except Exception:
        return ""


_PRICE_PER_M = PRICE_PER_M_USD


def _merge_feedback_risk(modality: str, text: str) -> dict[str, float]:
    base = modality_vector(modality)
    textual = _text_risk(str(text or ""))
    return _merge_vec_max(base, textual)


def _evidence_record(
    modality: str,
    text: str,
    *,
    source: str,
    index: int,
    failed: bool | None = None,
) -> dict[str, Any]:
    return {
        "modality": modality,
        "risk_vector": _merge_feedback_risk(modality, text),
        "reliability": float(RELIABILITY[modality]),
        "dup_key": [modality, f"{source}:{index}"],
        "source": source,
        "failed": failed,
        "text_preview": str(text or "")[:500],
    }


def _matching_native_files(root: Path, task_id: str, name: str) -> list[Path]:
    if not root.exists():
        return []
    exact_task = root / str(task_id)
    if exact_task.exists():
        matches = sorted(exact_task.rglob(name))
        if matches:
            return matches
    task_key = str(task_id).lower()
    return sorted(
        path
        for path in root.rglob(name)
        if task_key in str(path).lower()
    )


def _ordered_source_revisions(source_task_dir: Path) -> list[Path]:
    def step(path: Path) -> int:
        match = re.search(r"_step(\d+)\.sv$", path.name)
        return int(match.group(1)) if match else 0

    paths = sorted(source_task_dir.glob("intermediate_cand0_step*.sv"), key=step)
    final = source_task_dir / "rtl_cand0.sv"
    if final.exists():
        paths.append(final)
    unique = []
    previous = None
    for path in paths:
        content = _canonical_rtl(path.read_text(encoding="utf-8", errors="ignore"))
        if content == previous:
            continue
        unique.append(path)
        previous = content
    return unique


_RTL_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\\[^\s]+|[A-Za-z_$][A-Za-z0-9_$]*|'
    r"\d[\w$'?]*(?:\.[\w$'?]+)?|===|!==|<<<|>>>|<<=|>>=|"
    r"<=|>=|==|!=|&&|\|\||<<|>>|\+\+|--|\*\*|[^\s]"
)


def _strip_verilog_comments(text: str) -> str:
    source = str(text or "")
    output = []
    index = 0
    while index < len(source):
        if source.startswith("//", index):
            newline = source.find("\n", index + 2)
            if newline < 0:
                break
            output.append("\n")
            index = newline + 1
            continue
        if source.startswith("/*", index):
            end = source.find("*/", index + 2)
            output.append(" ")
            index = len(source) if end < 0 else end + 2
            continue
        if source[index] == '"':
            start = index
            index += 1
            while index < len(source):
                if source[index] == "\\" and index + 1 < len(source):
                    index += 2
                    continue
                if source[index] == '"':
                    index += 1
                    break
                index += 1
            output.append(source[start:index])
            continue
        output.append(source[index])
        index += 1
    return "".join(output)


def _canonical_rtl(text: str) -> str:
    return "\x1f".join(_RTL_TOKEN_RE.findall(_strip_verilog_comments(text)))


def _match_revision_path(
    rtl: str,
    revisions: list[Path],
    *,
    start_index: int = 0,
) -> tuple[int, Path] | None:
    target = _canonical_rtl(rtl)
    if not target:
        return None
    for index in range(start_index, len(revisions)):
        content = revisions[index].read_text(encoding="utf-8", errors="ignore")
        if _canonical_rtl(content) == target:
            return index, revisions[index]
    return None


def _mage_generator_timeline(log_dir: Path, revisions: list[Path]) -> list[tuple[str, int, Path]]:
    log_path = log_dir / "mage.rtl_generator.log"
    if not log_path.exists() or not revisions:
        return []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    markers = list(re.finditer(
        r"^\[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
        r"[^\n]*\]\s*Token count:[^\n]*$",
        text,
        flags=re.MULTILINE,
    ))
    timeline = []
    next_revision = 0
    decoder = json.JSONDecoder()
    for marker_index, marker in enumerate(markers):
        end = markers[marker_index + 1].start() if marker_index + 1 < len(markers) else len(text)
        chunk = text[marker.end():end]
        fence = chunk.find("```json")
        object_start = chunk.find("{", fence if fence >= 0 else 0)
        if object_start < 0:
            continue
        try:
            payload, _ = decoder.raw_decode(chunk[object_start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("module"), str):
            continue
        matched = _match_revision_path(
            payload["module"], revisions, start_index=next_revision
        )
        if matched is None:
            continue
        revision_index, path = matched
        timeline.append((marker.group("timestamp"), revision_index, path))
        next_revision = revision_index + 1
    return timeline


def _mage_editor_timeline(log_dir: Path, revisions: list[Path]) -> list[tuple[str, int, Path]]:
    log_path = log_dir / "mage.rtl_editor.log"
    if not log_path.exists() or len(revisions) < 2:
        return []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    markers = list(re.finditer(
        r"^\[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
        r"[^\n]*\]\s*Old File Content:\s*$",
        text,
        flags=re.MULTILINE,
    ))
    timeline = []
    for marker_index, marker in enumerate(markers):
        end = markers[marker_index + 1].start() if marker_index + 1 < len(markers) else len(text)
        chunk = text[marker.end():end]
        module = re.search(
            r"^\[[^\n]*\]\s*(module\b.*?endmodule)",
            chunk,
            flags=re.MULTILINE | re.DOTALL,
        )
        action = re.search(
            r"^\[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
            r"[^\n]*\]\s*Action output:.*?['\"]is_action_executed['\"]:\s*True",
            chunk,
            flags=re.MULTILINE,
        )
        if module is None or action is None:
            continue
        matched = _match_revision_path(module.group(1), revisions)
        if matched is None:
            continue
        revision_index, _ = matched
        if revision_index + 1 >= len(revisions):
            continue
        timeline.append((
            action.group("timestamp"),
            revision_index + 1,
            revisions[revision_index + 1],
        ))
    return timeline


def _single_agent_evidence(
    source_task_dir: Path,
    method_key: str,
) -> list[dict[str, Any]]:
    manifest = _load_json(source_task_dir / "single_agent_manifest.json")
    manifest_method = str(manifest.get("method") or method_key).lower().replace("-", "_")
    source_label = (
        "single_agent_manifest"
        if manifest_method == "single_agent"
        else f"{manifest_method}.manifest"
    )
    events = []
    for index, step in enumerate(manifest.get("steps") or []):
        if not isinstance(step, dict):
            continue
        action = str(step.get("action") or "")
        if action not in {"generate", "refine", "repair"}:
            continue
        text = str(step.get("feedback") or f"passed={bool(step.get('passed'))}")
        event = _evidence_record(
            "official_simulation",
            text,
            source=source_label,
            index=index,
            failed=not bool(step.get("passed")),
        )
        event["revision_index"] = index
        events.append(event)
    return events


def _mage_evidence(
    branch_root: Path,
    benchmark: str,
    task_id: str,
    source_task_dir: Path,
) -> list[dict[str, Any]]:
    log_root = branch_root / "native" / "mage" / f"{benchmark}_logs"
    logs = _matching_native_files(log_root, task_id, "mage.sim_reviewer.log")
    if not logs:
        return []
    log_path = logs[-1]
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    pattern = re.compile(
        r"^\[(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
        r"[^\n]*\]\s*(?P<kind>Syntax check|Simulation) is_pass:\s*"
        r"(?P<passed>True|False)[^\n]*",
        flags=re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    revisions = _ordered_source_revisions(source_task_dir)
    timeline = sorted(
        _mage_generator_timeline(log_path.parent, revisions)
        + _mage_editor_timeline(log_path.parent, revisions),
        key=lambda entry: entry[0],
    )
    events = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        excerpt = text[match.start():min(end, match.start() + 4000)]
        if _feedback_is_harness_infra(excerpt):
            continue
        modality = "syntax" if match.group("kind") == "Syntax check" else "aux_simulation"
        event = _evidence_record(
            modality,
            excerpt,
            source="mage.sim_reviewer.log",
            index=index,
            failed=match.group("passed") == "False",
        )
        prior = [entry for entry in timeline if entry[0] <= match.group("timestamp")]
        if prior:
            _, revision_index, path = prior[-1]
            event["rtl_path"] = str(path)
            event["revision_index"] = revision_index
            if revision_index + 1 < len(revisions):
                event["next_rtl_path"] = str(revisions[revision_index + 1])
        events.append(event)
    return events


def _verisure_evidence(
    branch_root: Path,
    benchmark: str,
    task_id: str,
    source_task_dir: Path,
) -> list[dict[str, Any]]:
    native_root = branch_root / "native" / "verisure" / benchmark
    verifier_files = _matching_native_files(native_root, task_id, "verifier_raw_output.txt")
    if not verifier_files:
        return []
    verifier = max(verifier_files, key=lambda path: path.stat().st_mtime_ns)
    run_dir = verifier.parent
    events = [_evidence_record(
        "llm_hint",
        verifier.read_text(encoding="utf-8", errors="ignore"),
        source="verisure.verifier_raw_output",
        index=0,
        failed=None,
    )]
    sim_logs = sorted(run_dir.glob("sim_failed_log*.json"))
    sim_events = []
    for index, path in enumerate(sim_logs, start=1):
        event = _evidence_record(
            "aux_simulation",
            path.read_text(encoding="utf-8", errors="ignore"),
            source="verisure.sim_failed_log",
            index=index,
            failed=True,
        )
        events.append(event)
        sim_events.append(event)
    if not sim_logs and (run_dir / "sim_output.bin").exists():
        events.append(_evidence_record(
            "aux_simulation",
            "native generated-testbench simulation completed",
            source="verisure.sim_output",
            index=1,
            failed=False,
        ))
    revision_dir_files = sorted((run_dir / "rtl_revisions").glob("rtl_revision_*.sv"))
    root_revision_files = []
    if (run_dir / "rtl.sv").exists():
        root_revision_files.append(run_dir / "rtl.sv")
    root_revision_files.extend(sorted(run_dir.glob("rtl_regen*.sv")))
    native_revisions = (
        revision_dir_files
        if len(revision_dir_files) >= 2
        else root_revision_files or revision_dir_files
    )
    source_revisions = _ordered_source_revisions(source_task_dir)
    bound_revisions = []
    for native_revision in native_revisions:
        rtl = native_revision.read_text(encoding="utf-8", errors="ignore")
        matched = _match_revision_path(rtl, source_revisions)
        bound_revisions.append(matched[1] if matched is not None else native_revision)
    prompts = sorted(run_dir.glob("coder_prompt_regen*.txt"))
    for index, prompt in enumerate(prompts):
        text = prompt.read_text(encoding="utf-8", errors="ignore")
        failed_log = re.search(
            r"<failed_sim_log>(.*?)</failed_sim_log>", text, flags=re.DOTALL
        )
        if failed_log is not None:
            modality = "aux_simulation"
            feedback = failed_log.group(1)
            source = "verisure.regen_feedback"
        elif "could not be parsed" in text.lower() or "parser error" in text.lower():
            modality = "syntax"
            feedback = text
            source = "verisure.regen_parser_feedback"
        else:
            continue
        event = _evidence_record(
            modality,
            feedback,
            source=source,
            index=len(events),
            failed=True,
        )
        if failed_log is not None and index < len(sim_events):
            event["dup_key"] = list(sim_events[index]["dup_key"])
        if index + 1 < len(bound_revisions):
            event["rtl_path"] = str(bound_revisions[index])
            event["next_rtl_path"] = str(bound_revisions[index + 1])
        events.append(event)
    return events


def _verilogcoder_evidence(
    branch_root: Path,
    benchmark: str,
    task_id: str,
    source_task_dir: Path,
) -> list[dict[str, Any]]:
    native_task = branch_root / "native" / "verilogcoder" / benchmark / task_id
    snapshot_root = native_task / "tmp" / "snapshots"
    syntax_snapshots = sorted(snapshot_root.glob("syntax_attempt_*.sv"))
    simulation_snapshots = sorted(snapshot_root.glob("cvdp_sim_attempt_*.sv"))
    log_path = branch_root / "logs" / "verilogcoder" / benchmark / f"{task_id}.log"
    events = []
    syntax_index = 0
    simulation_index = 0
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        marker = re.compile(
            r">+\s*EXECUTING FUNCTION\s+"
            r"(verilog_syntax_check_tool|verilog_simulation_tool)\.\.\."
        )
        matches = list(marker.finditer(text))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            block = text[match.start():end]
            signal_lines = [
                line for line in block.splitlines()
                if re.search(
                    r"compiled|function check|mismatch|error|failed|success|"
                    r"timeout|wave|assert|syntax",
                    line,
                    flags=re.IGNORECASE,
                )
            ]
            feedback = "\n".join(signal_lines[:200]) or block[:4000]
            tool = match.group(1)
            if tool == "verilog_syntax_check_tool":
                failed = (
                    True if "[Compiled Failed Report]" in block or "[Error]" in block
                    else False if "[Compiled Success Verilog Module]" in block
                    else None
                )
                event = _evidence_record(
                    "syntax",
                    feedback,
                    source="verilogcoder.native_log",
                    index=index,
                    failed=failed,
                )
                if syntax_index < len(syntax_snapshots):
                    event["rtl_path"] = str(syntax_snapshots[syntax_index])
                syntax_index += 1
            else:
                failed = (
                    True if "[Function Check Failed]" in block
                    else False if "[Function Check Success]" in block
                    else None
                )
                event = _evidence_record(
                    "official_simulation",
                    feedback,
                    source="verilogcoder.native_log",
                    index=index,
                    failed=failed,
                )
                if simulation_index < len(simulation_snapshots):
                    event["rtl_path"] = str(simulation_snapshots[simulation_index])
                simulation_index += 1
            events.append(event)

    if not events:
        snapshots = syntax_snapshots or sorted(
            source_task_dir.glob("intermediate_cand0_step*.sv")
        )
        for index, path in enumerate(snapshots):
            event = _evidence_record(
                "syntax",
                "VerilogCoder syntax checker invocation preserved by candidate snapshot",
                source="verilogcoder.syntax_snapshot",
                index=index,
                failed=None,
            )
            event["rtl_path"] = str(path)
            events.append(event)

    verdicts = sorted((native_task / "tmp").glob("cvdp_official_verdict_*.json"))
    has_simulation = any(event["modality"] == "official_simulation" for event in events)
    if not has_simulation:
        for offset, path in enumerate(verdicts):
            verdict = _load_json(path)
            event = _evidence_record(
                "official_simulation",
                json.dumps(verdict, ensure_ascii=False),
                source="verilogcoder.cvdp_official_verdict",
                index=len(events),
                failed=not bool(verdict.get("passed")),
            )
            if offset < len(simulation_snapshots):
                event["rtl_path"] = str(simulation_snapshots[offset])
            events.append(event)
    if not verdicts and not has_simulation and (native_task / "tmp" / "test.vpp").exists():
        events.append(_evidence_record(
            "official_simulation",
            "benchmark testbench compiled and executed by VerilogCoder",
            source="verilogcoder.test_vpp",
            index=len(events),
            failed=None,
        ))

    timeline = sorted(
        snapshot_root.glob("*.sv"),
        key=lambda path: (path.stat().st_mtime_ns, str(path)),
    )
    final_rtl = source_task_dir / "rtl_cand0.sv"
    if final_rtl.exists() and (
        not timeline
        or _canonical_rtl(timeline[-1].read_text(encoding="utf-8", errors="ignore"))
        != _canonical_rtl(final_rtl.read_text(encoding="utf-8", errors="ignore"))
    ):
        timeline.append(final_rtl)
    timeline_index = {str(path.resolve()): index for index, path in enumerate(timeline)}
    timeline_rtl = [
        _canonical_rtl(path.read_text(encoding="utf-8", errors="ignore"))
        for path in timeline
    ]
    for event in events:
        rtl_path = Path(str(event.get("rtl_path") or ""))
        if not rtl_path.is_file():
            continue
        position = timeline_index.get(str(rtl_path.resolve()))
        if position is None:
            continue
        event["next_rtl_path"] = None
        for next_index in range(position + 1, len(timeline)):
            if timeline_rtl[next_index] == timeline_rtl[position]:
                continue
            event["next_rtl_path"] = str(timeline[next_index])
            break
    return events


def _load_verdict_from_candidate(task_dir: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    verdict = candidate.get("official_verdict")
    if isinstance(verdict, dict):
        return verdict
    if isinstance(verdict, str):
        path = _resolve_path(task_dir, verdict)
        return _load_json(path) if path is not None else {}
    return {}


def _golden_feedback_enabled(result: dict[str, Any]) -> bool:
    return bool(
        result.get("golden_tb_feedback_enabled") is True
        or result.get("oracle_isolated") is not True
    )


def _rtlstrategist_evidence(source_task_dir: Path) -> list[dict[str, Any]]:
    result = _load_json(source_task_dir / "result.json")
    revisions = _ordered_source_revisions(source_task_dir)
    golden_feedback_enabled = _golden_feedback_enabled(result)
    events = []
    for index, candidate in enumerate(result.get("candidates") or []):
        if not isinstance(candidate, dict):
            continue
        verdict = (
            _load_verdict_from_candidate(source_task_dir, candidate)
            if golden_feedback_enabled
            else {}
        )
        if verdict:
            text_bits = [
                json.dumps(verdict, ensure_ascii=False),
                str(candidate.get("candidate_feedback") or ""),
                str(candidate.get("failure_signature") or ""),
            ]
            event = _evidence_record(
                "official_simulation",
                "\n".join(bit for bit in text_bits if bit),
                source="rtlstrategist.official_verdict",
                index=index,
                failed=not bool(verdict.get("passed")),
            )
            rtl_path = _resolve_path(source_task_dir, candidate.get("rtl_artifact"))
            if rtl_path is None and index < len(revisions):
                rtl_path = revisions[index]
            if rtl_path is None and revisions:
                rtl_path = revisions[-1]
            if rtl_path is not None:
                event["rtl_path"] = str(rtl_path)
            events.append(event)
        gate = candidate.get("rtl_gate") if isinstance(candidate.get("rtl_gate"), dict) else {}
        if gate and gate.get("ok") is False:
            event = _evidence_record(
                "syntax",
                json.dumps(gate, ensure_ascii=False),
                source="rtlstrategist.rtl_gate",
                index=index,
                failed=True,
            )
            if revisions:
                event["rtl_path"] = str(revisions[min(index, len(revisions) - 1)])
            events.append(event)
        formal = candidate.get("aux_formal_verdict")
        if isinstance(formal, dict) and formal:
            event = _evidence_record(
                "formal",
                json.dumps(formal, ensure_ascii=False),
                source="rtlstrategist.aux_formal",
                index=index,
                failed=not bool(formal.get("proven") or formal.get("passed")),
            )
            if revisions:
                event["rtl_path"] = str(revisions[min(index, len(revisions) - 1)])
            events.append(event)
        trace_summary = (
            candidate.get("trace_summary")
            if isinstance(candidate.get("trace_summary"), dict)
            else {}
        )
        tool_calls = (
            trace_summary.get("tool_calls")
            if isinstance(trace_summary.get("tool_calls"), dict)
            else {}
        )
        reward = candidate.get("reward") if isinstance(candidate.get("reward"), dict) else {}
        try:
            process_failed = float(reward.get("sim") or 0.0) < 1.0
        except Exception:
            process_failed = False
        feedback_text = "\n".join(
            str(value)
            for value in (
                candidate.get("failure_signature"),
                candidate.get("failure_signature_history"),
                candidate.get("candidate_feedback"),
            )
            if value
        )
        tool_modalities: dict[str, str] = {}
        for tool, count in tool_calls.items():
            name = str(tool).lower()
            if any(token in name for token in ("iverilog", "verilator", "simulat")):
                modality = "aux_simulation"
            elif any(token in name for token in ("yosys", "synth")):
                modality = "synthesis"
            elif any(token in name for token in ("formal", "sby", "symbiyosys")):
                modality = "formal"
            elif "sva" in name or "assert" in name:
                modality = "sva"
            elif any(token in name for token in ("localiz", "waveform", "vcd", "planner", "decompos")):
                modality = "llm_hint"
            else:
                continue
            tool_modalities.setdefault(modality, f"{tool}:{count}")
        for modality, tool_summary in tool_modalities.items():
            event = _evidence_record(
                modality,
                "\n".join(bit for bit in (tool_summary, feedback_text) if bit),
                source=f"rtlstrategist.trace_summary.{tool_summary.split(':', 1)[0]}",
                index=index,
                failed=process_failed,
            )
            rtl_path = _resolve_path(source_task_dir, candidate.get("rtl_artifact"))
            if rtl_path is None and revisions:
                rtl_path = revisions[min(index, len(revisions) - 1)]
            if rtl_path is not None:
                event["rtl_path"] = str(rtl_path)
            events.append(event)
    return events


def _autochip_response_dirs(native_task: Path) -> list[Path]:
    def order(path: Path) -> tuple[int, int]:
        iteration = re.search(r"iter(\d+)", str(path.parent.parent.name))
        response = re.search(r"response(\d+)", path.parent.name)
        return (
            int(iteration.group(1)) if iteration else 0,
            int(response.group(1)) if response else 0,
        )

    return [path.parent for path in sorted(native_task.glob("iter*/response*/log.txt"), key=order)]


def _autochip_rtl_path(response_dir: Path) -> Path | None:
    direct = sorted(response_dir.glob("*.sv"))
    if direct:
        return direct[0]
    cvdp = sorted((response_dir / "cvdp_official" / "cvdp_harness" / "rtl").glob("*.sv"))
    return cvdp[0] if cvdp else None


def _autochip_logged_rtl(response_dir: Path) -> str:
    text = (response_dir / "log.txt").read_text(encoding="utf-8", errors="ignore")
    blocks = re.findall(r"```(?:verilog)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    return next((block for block in reversed(blocks) if re.search(r"\bmodule\b", block)), "")


def _autochip_rtl_paths(
    response_dirs: list[Path],
    source_task_dir: Path,
) -> list[Path | None]:
    revisions = _ordered_source_revisions(source_task_dir)
    next_revision = 0
    paths: list[Path | None] = []
    for response_dir in response_dirs:
        direct = _autochip_rtl_path(response_dir)
        if direct is not None:
            paths.append(direct)
            continue
        rtl = _autochip_logged_rtl(response_dir)
        matched = _match_revision_path(rtl, revisions, start_index=next_revision)
        if matched is None:
            matched = _match_revision_path(rtl, revisions)
        if matched is None:
            paths.append(None)
            continue
        revision_index, path = matched
        next_revision = max(next_revision, revision_index + 1)
        paths.append(path)
    return paths


def _autochip_feedback(text: str) -> tuple[str, str] | None:
    official = re.search(
        r"The official .*? failed\..*?(?=\nassistant:|Iteration rank:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if official is not None:
        return "official_simulation", official.group(0)
    compile_failure = re.search(
        r"The design failed to compile\..*?(?=Iteration rank:|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if compile_failure is not None:
        return "syntax", compile_failure.group(0)
    if "No modules found in response" in text:
        return "syntax", "No modules found in response"
    return None


def _feedback_is_harness_infra(text: str) -> bool:
    lowered = text.lower()
    if any(marker in lowered for marker in (
        "unknown module type: refmodule",
        "refmodule referenced",
        "unable to find the root module \"tb\"",
    )):
        return True
    error_paths = re.findall(r"([^\s'\"]+\.sv):\d+:[^\n]*(?:error|sorry:)", text, re.IGNORECASE)
    only_testbench_paths = bool(error_paths) and all(
        Path(path).name.lower() in {"testbench.sv", "tb.sv"}
        for path in error_paths
    )
    if "break statements not supported" in lowered:
        return only_testbench_paths
    return "the design failed to compile" in lowered and only_testbench_paths


def _autochip_evidence(
    branch_root: Path,
    benchmark: str,
    task_id: str,
    source_task_dir: Path,
) -> list[dict[str, Any]]:
    native_task = branch_root / "native" / "autochip" / benchmark / task_id
    response_dirs = _autochip_response_dirs(native_task)
    events = []
    rtl_paths = _autochip_rtl_paths(response_dirs, source_task_dir)
    for index, response_dir in enumerate(response_dirs):
        rtl_path = rtl_paths[index]
        next_rtl = rtl_paths[index + 1] if index + 1 < len(rtl_paths) else None
        verdict_path = response_dir / "cvdp_official_verdict.json"
        if verdict_path.exists() and rtl_path is not None:
            verdict = _load_json(verdict_path)
            event = _evidence_record(
                "official_simulation",
                json.dumps(verdict, ensure_ascii=False),
                source="autochip.cvdp_official_verdict",
                index=index,
                failed=not bool(verdict.get("passed")),
            )
            event["rtl_path"] = str(rtl_path)
            event["next_rtl_path"] = str(next_rtl) if next_rtl is not None else None
            events.append(event)
            continue
        log_text = (response_dir / "log.txt").read_text(
            encoding="utf-8", errors="ignore"
        )
        rank = re.search(r"Iteration rank:\s*(-?\d+)", log_text)
        if rank is not None and int(rank.group(1)) > 0 and rtl_path is not None:
            event = _evidence_record(
                "aux_simulation",
                f"AutoChip native iteration rank={rank.group(1)}",
                source="autochip.iteration_rank",
                index=index,
                failed=False,
            )
            event["rtl_path"] = str(rtl_path)
            events.append(event)
        if index == 0 or rtl_paths[index - 1] is None or rtl_path is None:
            continue
        feedback = _autochip_feedback(log_text)
        if feedback is None or _feedback_is_harness_infra(feedback[1]):
            continue
        modality, feedback_text = feedback
        event = _evidence_record(
            modality,
            feedback_text,
            source="autochip.native_log_feedback",
            index=index,
            failed=True,
        )
        event["rtl_path"] = str(rtl_paths[index - 1])
        event["next_rtl_path"] = str(rtl_path)
        events.append(event)
    return events


def extract_process_evidence(
    *,
    method: str,
    branch_root: str | Path,
    benchmark: str,
    task_id: str,
    source_task_dir: str | Path,
) -> list[dict[str, Any]]:
    """Recover only evidence executed before final RTL selection."""
    branch = Path(branch_root)
    source = Path(source_task_dir)
    method_key = str(method).lower().replace("-", "_")
    if (source / "single_agent_manifest.json").exists():
        return _single_agent_evidence(source, method_key)
    if method_key == "mage":
        return _mage_evidence(branch, benchmark, task_id, source)
    if method_key == "verisure":
        return _verisure_evidence(branch, benchmark, task_id, source)
    if method_key == "verilogcoder":
        return _verilogcoder_evidence(branch, benchmark, task_id, source)
    if method_key == "autochip":
        return _autochip_evidence(branch, benchmark, task_id, source)
    if method_key == "rtlstrategist":
        return _rtlstrategist_evidence(source)
    return []


def task_cost_usd(
    task: dict[str, Any],
    prices: dict[str, tuple[float, float]] | None = None,
) -> float:
    price_table = prices or _PRICE_PER_M
    total = 0.0
    for candidate in task.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        usage = candidate.get("token_usage") if isinstance(candidate.get("token_usage"), dict) else {}
        by_model = usage.get("by_model") if isinstance(usage.get("by_model"), dict) else {}
        for model, counts in by_model.items():
            if not isinstance(counts, dict):
                continue
            p_tok = int(counts.get("prompt", counts.get("prompt_tokens", 0)) or 0)
            c_tok = int(counts.get("completion", counts.get("completion_tokens", 0)) or 0)
            if prices is None:
                total += cost_usd(p_tok, c_tok, str(model))
            else:
                prompt_price, completion_price = price_table.get(str(model), (0.0, 0.0))
                total += (p_tok * prompt_price + c_tok * completion_price) / 1_000_000.0
    return total


def single_agent_budget_anchor(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for record in records:
        difficulty = str(record.get("difficulty") or "")
        benchmark = str(record.get("benchmark") or "")
        if not difficulty or not benchmark:
            continue
        grouped.setdefault(difficulty, {}).setdefault(benchmark, []).append(
            float(record.get("cost_usd") or 0.0)
        )
    by_benchmark = {
        difficulty: {
            benchmark: median(costs)
            for benchmark, costs in sorted(benchmark_costs.items())
            if costs
        }
        for difficulty, benchmark_costs in sorted(grouped.items())
    }
    budgets = {
        difficulty: median(list(benchmark_medians.values()))
        for difficulty, benchmark_medians in by_benchmark.items()
        if benchmark_medians
    }
    return {
        "schema": "single_agent_two_stage_median_budget_v1",
        "budgets_usd": budgets,
        "by_benchmark": by_benchmark,
    }


def _merge_vec_max(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    return {
        k: max(float(a.get(k, 0.0) or 0.0), float(b.get(k, 0.0) or 0.0))
        for k in SEMANTIC_RISKS
    }


def _spec_context_text(task_dir: Path) -> str:
    spec = _load_json(task_dir / "spec.json")
    bits = [
        str(spec.get("task_id") or ""),
        str(spec.get("description") or ""),
        str(spec.get("module_signature") or ""),
        task_dir.name,
    ]
    return "\n".join(bits)


def _iter_result_jsons(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    archive_dirs = {"retry_history", "judge_retry_history", "infra_history"}
    return sorted(
        path
        for path in root.rglob("result.json")
        if archive_dirs.isdisjoint(path.relative_to(root).parts[:-1])
    )


_REPAIR_DELTA_RE = re.compile(r"^repair_delta_cand(?P<idx>[^_]+)_repair(?P<round>\d+)\.json$")
_TRACE_REPAIR_RE = re.compile(r"^trace_report_cand(?P<idx>[^_]+)_repair(?P<round>\d+)\.json$")


def _resolve_path(task_dir: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if path.exists():
        return path
    alt = task_dir / value
    if alt.exists():
        return alt
    alt = task_dir / path.name
    if alt.exists():
        return alt
    return None


def _manifest_entries(task_dir: Path) -> dict[int, dict[str, Any]]:
    manifest = _load_json(task_dir / "training_artifacts_manifest.json")
    out: dict[int, dict[str, Any]] = {}
    for entry in manifest.get("candidate_artifacts") or []:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("original_candidate_index"))
        except Exception:
            continue
        out[idx] = entry
    return out


def _repair_delta_files(task_dir: Path, idx: int) -> list[Path]:
    matches = []
    for path in task_dir.glob(f"repair_delta_cand{idx}_repair*.json"):
        m = _REPAIR_DELTA_RE.match(path.name)
        try:
            round_idx = int(m.group("round")) if m else 0
        except Exception:
            round_idx = 0
        matches.append((round_idx, path))
    return [p for _r, p in sorted(matches)]


def _trace_report_files(task_dir: Path, idx: int) -> list[Path]:
    files: list[tuple[int, Path]] = []
    base = _resolve_path(task_dir, f"trace_report_cand{idx}.json")
    if base is not None:
        files.append((0, base))
    for path in task_dir.glob(f"trace_report_cand{idx}_repair*.json"):
        m = _TRACE_REPAIR_RE.match(path.name)
        try:
            round_idx = int(m.group("round")) + 1 if m else 1
        except Exception:
            round_idx = 1
        files.append((round_idx, path))
    return [p for _r, p in sorted(files)]


def _trace_has_failure(trace: dict[str, Any]) -> bool:
    if not isinstance(trace, dict) or not trace:
        return False
    if trace.get("passed") is True:
        return False
    if trace.get("error_msg") or trace.get("failed_tests") or trace.get("fail_outputs"):
        return True
    if trace.get("first_mismatch_time") is not None or trace.get("total_mismatches") is not None:
        return True
    try:
        return float(trace.get("pass_rate")) < 1.0
    except Exception:
        return False


def _has_live_failed_feedback_transition(task_dir: Path, idx: int) -> bool:
    path = task_dir / "live" / "events.jsonl"
    try:
        records = [json.loads(line) for line in path.read_text(errors="ignore").splitlines()]
    except Exception:
        return False
    failed_position = None
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        try:
            candidate_idx = int(record.get("candidate"))
        except Exception:
            continue
        if candidate_idx != idx:
            continue
        if record.get("event") == "sim_done" and record.get("passed") is False:
            failed_position = position
            continue
        if failed_position is not None and record.get("event") == "rtl_recorded":
            return True
    return False


def _candidate_has_failed_feedback(
    task_dir: Path,
    idx: int,
    candidate: dict[str, Any],
) -> bool:
    if _repair_delta_files(task_dir, idx):
        return True
    result = _load_json(task_dir / "result.json")
    if (
        not _golden_feedback_enabled(result)
        and _has_live_failed_feedback_transition(task_dir, idx)
    ):
        return True
    reward = candidate.get("reward") if isinstance(candidate.get("reward"), dict) else {}
    try:
        if float(reward.get("sim") or 0.0) >= 1.0:
            return False
    except Exception:
        pass
    if not _golden_feedback_enabled(result):
        trace_summary = (
            candidate.get("trace_summary")
            if isinstance(candidate.get("trace_summary"), dict)
            else {}
        )
        tool_calls = trace_summary.get("tool_calls")
        has_process_evidence = isinstance(tool_calls, dict) and bool(tool_calls)
        has_failure = bool(
            candidate.get("failure_signature")
            or candidate.get("failure_signature_history")
            or candidate.get("candidate_feedback")
        )
        return has_process_evidence and has_failure
    off = candidate.get("official_verdict") if isinstance(candidate.get("official_verdict"), dict) else {}
    if isinstance(off, dict):
        if off.get("passed") is True:
            return False
        trace = off.get("trace_report") if isinstance(off.get("trace_report"), dict) else {}
        if _trace_has_failure(trace):
            return True
        trace_path = _resolve_path(
            task_dir,
            off.get("trace_report_path") or off.get("trace_report") or f"trace_report_cand{idx}.json",
        )
        if trace_path is not None and _trace_has_failure(_load_json(trace_path)):
            return True
        if off.get("passed") is False and (off.get("failed_tests") or off.get("error_msg")):
            return True
    aux = candidate.get("aux_verdict") if isinstance(candidate.get("aux_verdict"), dict) else {}
    if isinstance(aux, dict) and aux.get("passed") is False and (aux.get("failed_tests") or aux.get("error_msg")):
        return True
    if off.get("passed") is False and _resolve_path(task_dir, "reference.sv") is not None:
        return True
    return False


def _candidate_rtl_path(task_dir: Path, candidate: dict[str, Any], idx: int) -> Path | None:
    path = _resolve_path(task_dir, candidate.get("rtl_artifact"))
    if path is not None:
        return path
    return _resolve_path(task_dir, f"rtl_cand{idx}.sv")


_REPLAN_RTL_RE = re.compile(r"^rtl_cand(?P<idx>[^_]+)_replan(?P<round>\d+)\.sv$")
_REPAIR_RTL_RE = re.compile(r"^rtl_cand(?P<idx>[^_]+)_repair(?P<round>\d+)\.sv$")
_INTERMEDIATE_RTL_RE = re.compile(r"^intermediate_cand(?P<idx>[^_]+)_step(?P<step>\d+)\.sv$")
_REPLAN_INTERMEDIATE_RTL_RE = re.compile(
    r"^intermediate_cand(?P<idx>[^_]+)_replan(?P<round>\d+)_step(?P<step>\d+)\.sv$"
)


def _intermediate_files(task_dir: Path, idx: int) -> list[Path]:
    files: list[tuple[int, Path]] = []
    for path in task_dir.glob(f"intermediate_cand{idx}_step*.sv"):
        m = _INTERMEDIATE_RTL_RE.match(path.name)
        try:
            step = int(m.group("step")) if m else 0
        except Exception:
            step = 0
        files.append((step, path))
    return [p for _step, p in sorted(files)]


def _next_revision_files(task_dir: Path, idx: int) -> list[Path]:
    files: list[tuple[int, int, int, Path]] = []
    for path in task_dir.glob(f"intermediate_cand{idx}_replan*_step*.sv"):
        m = _REPLAN_INTERMEDIATE_RTL_RE.match(path.name)
        try:
            round_idx = int(m.group("round")) if m else 0
            step_idx = int(m.group("step")) if m else 0
        except Exception:
            round_idx = 0
            step_idx = 0
        files.append((round_idx, 0, step_idx, path))
    for path in task_dir.glob(f"rtl_cand{idx}_replan*.sv"):
        m = _REPLAN_RTL_RE.match(path.name)
        try:
            round_idx = int(m.group("round")) if m else 0
        except Exception:
            round_idx = 0
        files.append((round_idx, 1, 0, path))
    for path in task_dir.glob(f"rtl_cand{idx}_repair*.sv"):
        m = _REPAIR_RTL_RE.match(path.name)
        try:
            round_idx = int(m.group("round")) if m else 0
        except Exception:
            round_idx = 0
        files.append((round_idx, 2, 0, path))
    return [p for _round, _kind, _step, p in sorted(files)]


def _compact_trace_signature(trace: dict[str, Any]) -> str:
    if not trace:
        return ""
    err = str(trace.get("error_msg") or "")
    if err:
        return "error:" + err.splitlines()[0][:80]
    outputs = trace.get("fail_outputs") or []
    if outputs and isinstance(outputs[0], dict):
        sig = str(outputs[0].get("signal") or "output")
    else:
        sig = "output"
    first = trace.get("first_mismatch_time")
    mismatches = trace.get("total_mismatches")
    failed = " ".join(str(x) for x in (trace.get("failed_tests") or [])[:2])
    if first is not None or mismatches is not None:
        return f"{sig}:t={first}:m={mismatches}"
    if failed:
        return f"{sig}:{failed[:80]}"
    return sig


def _enrich_repair_delta(
    task_dir: Path,
    delta: dict[str, Any],
    source_candidate: dict[str, Any],
) -> dict[str, Any]:
    out = dict(delta)
    diagnosis = out.get("reference_delta_diagnosis")
    if not isinstance(diagnosis, dict):
        after_path = _resolve_path(task_dir, out.get("after_rtl"))
        trace_path = _resolve_path(task_dir, out.get("trace_report"))
        reference_path = _resolve_path(task_dir, "reference.sv")
        after_rtl = _read_text_path(after_path)
        reference_rtl = _read_text_path(reference_path)
        trace_report = _load_json(trace_path) if trace_path is not None else {}
        if after_rtl or reference_rtl or trace_report:
            out["reference_delta_diagnosis"] = build_reference_delta_diagnosis(
                after_rtl,
                reference_rtl,
                trace_report,
            )
    if "accepted" not in out or "acceptance_reason" not in out:
        before = source_candidate.get("official_verdict") if isinstance(source_candidate.get("official_verdict"), dict) else {}
        after = out.get("official_verdict") if isinstance(out.get("official_verdict"), dict) else {}
        accepted, reason = official_repair_improved(before, after)
        out.setdefault("accepted", accepted)
        out.setdefault("acceptance_reason", reason)
    return out


def _candidate_with_inline_artifacts(
    candidate: dict[str, Any],
    *,
    task_dir: Path,
    idx: int,
    manifest_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cand = dict(candidate)
    manifest_entry = manifest_entry or {}
    off = cand.get("official_verdict")
    if not isinstance(off, dict):
        off_path = _resolve_path(task_dir, manifest_entry.get("official_verdict"))
        if off_path is None:
            off_path = _resolve_path(task_dir, f"official_verdict_cand{idx}.json")
        if off_path is not None:
            off = _load_json(off_path)
            if off:
                off["verdict_path"] = str(off_path)
                cand["official_verdict"] = off
    if isinstance(off, dict):
        path = (
            off.get("trace_report_path")
            or off.get("trace_report")
            or manifest_entry.get("trace_report")
            or f"trace_report_cand{idx}.json"
        )
        trace_path = _resolve_path(task_dir, path)
        if trace_path is not None and "trace_report" not in off:
            off = dict(off)
            off["trace_report_path"] = str(trace_path)
            off["trace_report"] = _load_json(trace_path)
            cand["official_verdict"] = off
    delta = cand.get("repair_delta")
    if isinstance(delta, str) and delta and Path(delta).exists():
        cand["repair_delta"] = _load_json(Path(delta))
    elif not delta:
        delta_path = _resolve_path(task_dir, manifest_entry.get("repair_delta"))
        if delta_path is not None:
            cand["repair_delta"] = _load_json(delta_path)
    existing = cand.get("repair_deltas")
    existing_list = [x for x in existing if isinstance(x, dict)] if isinstance(existing, list) else []
    if existing_list:
        repair_deltas = existing_list
    else:
        repair_deltas = []
        for path in _repair_delta_files(task_dir, idx):
            data = _load_json(path)
            if data:
                data.setdefault("repair_delta_path", str(path))
                repair_deltas.append(data)
    if repair_deltas:
        cand["repair_deltas"] = [
            _enrich_repair_delta(task_dir, delta, cand)
            for delta in repair_deltas
        ]
    if not cand.get("failure_signature_history"):
        history = []
        for trace_path in _trace_report_files(task_dir, idx):
            sig = _compact_trace_signature(_load_json(trace_path))
            if sig:
                history.append(sig)
        if history:
            cand["failure_signature_history"] = history
            cand.setdefault("failure_signature", history[-1])
    return cand


def _revision_steps_for_candidate(
    *,
    task_dir: Path,
    idx: int,
    candidate: dict[str, Any],
    sea: dict[str, Any],
) -> list[dict[str, Any]]:
    public = candidate.get("public_execution")
    if isinstance(public, dict):
        return [
            {**step, "candidate_index": idx,
             "failure_family": _dominant_family(step["observed_risk"])}
            for step in public.get("revision_opportunities", [])
        ]
    final_rtl = _candidate_rtl_path(task_dir, candidate, idx)
    if final_rtl is None:
        return []
    if not _candidate_has_failed_feedback(task_dir, idx, candidate):
        return []
    observed = sea.get("observed_risk") if isinstance(sea.get("observed_risk"), dict) else {}
    has_observed_evidence = any(float(v or 0.0) > 0.0 for v in observed.values())
    next_revisions = _next_revision_files(task_dir, idx)
    intermediates = _intermediate_files(task_dir, idx)
    base_final = _resolve_path(task_dir, f"rtl_cand{idx}.sv")
    sequence = list(intermediates)
    if base_final is not None:
        sequence.append(base_final)
    sequence.extend(next_revisions)
    if not any(path.resolve() == final_rtl.resolve() for path in sequence):
        sequence.append(final_rtl)
    deduped: list[Path] = []
    previous_rtl = None
    for item in sequence:
        rtl = _canonical_rtl(_read_text_path(item))
        if rtl == previous_rtl:
            continue
        deduped.append(item)
        previous_rtl = rtl
    steps = []
    context_risk = revision_target_vector("", _spec_context_text(task_dir))
    golden_feedback_enabled = _golden_feedback_enabled(
        _load_json(task_dir / "result.json")
    )
    for prev, next_path in zip(deduped, deduped[1:]):
        step_observed = observed
        observed_source = (
            "official_feedback"
            if golden_feedback_enabled
            else "auxiliary_process_feedback"
        )
        if not has_observed_evidence:
            step_observed = context_risk
            observed_source = "derived_public_spec_context"
        if not any(float(v or 0.0) > 0.0 for v in step_observed.values()):
            continue
        target = revision_target_vector(_read_text_path(prev), _read_text_path(next_path))
        rtr = risk_targeted_revision(step_observed, target)
        steps.append({
            "candidate_index": idx,
            "from": prev.name,
            "to": next_path.name,
            "from_path": str(prev),
            "to_path": str(next_path),
            "failure_family": _dominant_family(step_observed),
            "observed_source": observed_source,
            "observed_risk": step_observed,
            "revision_target": target,
            "rtr": rtr,
        })
    if not steps and len(deduped) == 1 and has_observed_evidence and any(float(v or 0.0) > 0.0 for v in observed.values()):
        zero_target = {k: 0.0 for k in SEMANTIC_RISKS}
        steps.append({
            "candidate_index": idx,
            "from": deduped[0].name,
            "to": None,
            "from_path": str(deduped[0]),
            "to_path": None,
            "failure_family": _dominant_family(observed),
            "observed_source": "official_feedback" if golden_feedback_enabled else "auxiliary_process_feedback",
            "observed_risk": observed,
            "revision_target": zero_target,
            "rtr": 0.0,
        })
    return steps


def _task_record(path: Path) -> dict[str, Any] | None:
    data = _load_json(path)
    if not data:
        return None
    if "per_spec" in data:
        raise ValueError("SEA needs per-task artifacts. Pass the artifact directory, not the run summary.")
    strategy = data.get("strategy_sketch")
    task_dir = path.parent
    manifest = _manifest_entries(task_dir)
    candidates = []
    revision_steps = []
    repair_drift_rates = []
    repair_drift_rates_n1 = []
    repair_step_count = 0
    for idx, raw in enumerate(data.get("candidates") or []):
        if not isinstance(raw, dict) or raw.get("candidate_shortfall"):
            continue
        cand_idx = raw.get("original_candidate_index")
        try:
            cand_idx = int(cand_idx)
        except Exception:
            cand_idx = idx
        cand = _candidate_with_inline_artifacts(
            raw,
            task_dir=task_dir,
            idx=cand_idx,
            manifest_entry=manifest.get(cand_idx),
        )
        sea = score_candidate(cand, strategy_sketch=strategy)
        revision_steps.extend(_revision_steps_for_candidate(
            task_dir=task_dir,
            idx=cand_idx,
            candidate=cand,
            sea=sea,
        ))
        deltas = cand.get("repair_deltas") if isinstance(cand.get("repair_deltas"), list) else []
        deltas = [d for d in deltas if isinstance(d, dict)]
        if deltas:
            repair_step_count += len(deltas)
            repair_drift_rates_n1.append(repair_drift_rate(deltas, n=1))
            if len(deltas) >= 2:
                repair_drift_rates.append(repair_drift_rate(deltas, n=2))
        candidates.append({
            "candidate_index": cand_idx,
            "selected": bool(raw.get("selected")),
            "passed": float((raw.get("reward") or {}).get("sim", 0.0) or 0.0) >= 1.0,
            **sea,
        })
    if not candidates:
        return None
    return {
        "task_id": data.get("task_id") or path.parent.name,
        "path": str(path),
        "passed": bool((data.get("pass_at_k") or {}).get("1")),
        "strategy_sketch": strategy,
        "candidates": candidates,
        "revision_steps": revision_steps,
        "rtr": _avg([step.get("rtr") for step in revision_steps]),
        "rtr_failure_count": len([
            step for step in revision_steps if step.get("rtr") is not None
        ]),
        "rdr": _avg(repair_drift_rates),
        "rdr_n2": _avg(repair_drift_rates),
        "rdr_n1": _avg(repair_drift_rates_n1),
        "rdr_repair_step_count": repair_step_count,
    }


def _avg(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and not isinstance(v, bool)]
    return round(mean(clean), 6) if clean else None


def _dominant_family(vec: dict[str, Any]) -> str:
    if not isinstance(vec, dict) or not vec:
        return "unknown"
    key, value = max(vec.items(), key=lambda kv: (float(kv[1] or 0.0), str(kv[0])))
    return str(key) if float(value or 0.0) > 0.0 else "unknown"


def _run_name(root: Path, result_path: str) -> str:
    path = Path(result_path)
    try:
        rel = path.relative_to(root)
    except Exception:
        rel = path
    if len(rel.parts) >= 3 and rel.parts[-1] == "result.json":
        return rel.parts[0]
    if len(rel.parts) >= 2 and rel.parts[-1] == "result.json":
        return rel.parts[-2]
    return path.parent.name or "unknown"


def _summary_from_steps(
    steps: list[dict[str, Any]],
    rdr_values: list[float | None] | None = None,
    repair_steps: int = 0,
    rtr_task_values: list[float | None] | None = None,
) -> dict[str, Any]:
    rtr_values = [s.get("rtr") for s in steps]
    clean_rtr = [v for v in rtr_values if v is not None]
    clean_rdr = [v for v in (rdr_values or []) if v is not None]
    return {
        "rtr_avg": _avg(rtr_task_values if rtr_task_values is not None else clean_rtr),
        "rtr_step_count": len(clean_rtr),
        "rtr_task_count": len([
            value for value in (rtr_task_values or []) if value is not None
        ]) if rtr_task_values is not None else None,
        "rdr_avg": _avg(clean_rdr),
        "rdr_n2_avg": _avg(clean_rdr),
        "rdr_task_count": len(clean_rdr),
        "rdr_repair_step_count": int(repair_steps),
    }


def _group_summaries(root: Path, tasks: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    by_run: dict[str, dict[str, Any]] = {}
    by_family: dict[str, dict[str, Any]] = {}
    for task in tasks:
        run = _run_name(root, str(task.get("path") or ""))
        bucket = by_run.setdefault(run, {"steps": [], "rtr": [], "rdr": [], "rdr_n1": [], "repair_steps": 0, "tasks": 0})
        bucket["tasks"] += 1
        bucket["steps"].extend(task.get("revision_steps") or [])
        if task.get("rtr") is not None:
            bucket["rtr"].append(task.get("rtr"))
        if task.get("rdr") is not None:
            bucket["rdr"].append(task.get("rdr"))
        if task.get("rdr_n1") is not None:
            bucket["rdr_n1"].append(task.get("rdr_n1"))
        bucket["repair_steps"] += int(task.get("rdr_repair_step_count") or 0)
        for step in task.get("revision_steps") or []:
            family = str(step.get("failure_family") or _dominant_family(step.get("observed_risk") or {}))
            fb = by_family.setdefault(family, {"steps": [], "rtr_by_task": defaultdict(list), "rdr": [], "repair_steps": 0, "tasks": set()})
            fb["steps"].append(step)
            task_id = task.get("task_id")
            fb["tasks"].add(task_id)
            if step.get("rtr") is not None:
                fb["rtr_by_task"][task_id].append(step.get("rtr"))
    run_out = {}
    for k, v in sorted(by_run.items()):
        item = {"tasks": v["tasks"], **_summary_from_steps(
            v["steps"], v["rdr"], v["repair_steps"], v["rtr"],
        )}
        item["rdr_n1_avg"] = _avg(v["rdr_n1"])
        item["rdr_n1_task_count"] = len([x for x in v["rdr_n1"] if x is not None])
        run_out[k] = item
    family_out = {
        k: {"tasks": len(v["tasks"]), **_summary_from_steps(
            v["steps"], v["rdr"], v["repair_steps"],
            [_avg(values) for values in v["rtr_by_task"].values()],
        )}
        for k, v in sorted(by_family.items())
    }
    return run_out, family_out


def compute_sea_report(root: str | Path) -> dict[str, Any]:
    root_path = Path(root)
    tasks = []
    for path in _iter_result_jsons(root_path):
        rec = _task_record(path)
        if rec is not None:
            tasks.append(rec)
    candidates = [c for t in tasks for c in t["candidates"]]
    revision_steps = [s for t in tasks for s in t.get("revision_steps", [])]
    by_task = defaultdict(list)
    for task in tasks:
        by_task[task["task_id"]].extend(
            step["rtr"] for step in task["revision_steps"] if step.get("rtr") is not None
        )
    task_rtr_values = [_avg(values) for values in by_task.values() if values]
    repair_step_count = sum(int(t.get("rdr_repair_step_count") or 0) for t in tasks)
    rdr_values = [t.get("rdr") for t in tasks if t.get("rdr") is not None]
    rdr_n1_values = [t.get("rdr_n1") for t in tasks if t.get("rdr_n1") is not None]
    drift_count = sum(1 for c in candidates if c.get("drift"))
    by_run, by_family = _group_summaries(root_path, tasks)
    return {
        "schema": "sea_offline_report_v1",
        "root": str(root),
        "summary": {
            "n_tasks": len(by_task),
            "n_task_runs": len(tasks),
            "n_candidates": len(candidates),
            "coverage_on_observed_avg": _avg([c.get("coverage_on_observed") for c in candidates]),
            "planned_observed_hit_rate_avg": _avg([c.get("planned_observed_hit_rate") for c in candidates]),
            "drift_rate": round(drift_count / len(candidates), 6) if candidates else 0.0,
            "stall_rate_avg": _avg([c.get("stall_rate") for c in candidates]),
            "rtr_avg": _avg(task_rtr_values),
            "rtr_step_count": len([s for s in revision_steps if s.get("rtr") is not None]),
            "rtr_task_count": len(task_rtr_values),
            "rdr_avg": _avg(rdr_values),
            "rdr_n2_avg": _avg(rdr_values),
            "rdr_task_count": len(rdr_values),
            "rdr_n1_avg": _avg(rdr_n1_values),
            "rdr_n1_task_count": len(rdr_n1_values),
            "rdr_repair_step_count": repair_step_count,
        },
        "summary_by_run": by_run,
        "summary_by_failure_family": by_family,
        "tasks": tasks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="artifact root or one per-task result.json")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    report = compute_sea_report(args.root)
    if not report["summary"]["n_tasks"]:
        ap.error("no eligible tasks found in artifacts")
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
