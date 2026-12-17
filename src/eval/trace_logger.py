"""TraceLogger: append workflow execution trajectories to JSONL for offline/online RL.

File layout:
  <output_dir>/episodes/<episode_id>.json     # Full snapshot for a single episode
  <output_dir>/trace.jsonl                     # One line per episode
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from src.types import RewardBreakdown, RTLSpec, ToolCall, WorkflowResult


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(v) for v in obj]
    return obj


class TraceLogger:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.episodes_dir = self.output_dir / "episodes"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.output_dir / "trace.jsonl"
        self._episodes: dict[str, dict[str, Any]] = {}
        self.run_id = os.getenv("RTLSTRATEGIST_RUN_ID") or uuid.uuid4().hex
        self._seq = 0

    def start_episode(self, spec: "RTLSpec", workflow_code: str) -> str:
        episode_id = uuid.uuid4().hex[:12]
        self._seq += 1
        self._episodes[episode_id] = {
            "schema": "rtlstrategist.trace_episode.v1",
            "run_id": self.run_id,
            "seq": self._seq,
            "episode_id": episode_id,
            "started_at": time.time(),
            "spec": dict(spec),
            "workflow_code": workflow_code,
            "tool_calls": [],
            "intermediate_rtls": [],
            "result": None,
            "reward": None,
        }
        return episode_id

    def log_tool_call(self, episode_id: str, call: "ToolCall") -> None:
        self._episodes[episode_id]["tool_calls"].append(_to_dict(call))

    def log_intermediate_rtl(self, episode_id: str, rtl: str, label: str) -> None:
        self._episodes[episode_id]["intermediate_rtls"].append(
            {"label": label, "rtl": rtl}
        )

    def end_episode(
        self,
        episode_id: str,
        result: "WorkflowResult",
        reward: "RewardBreakdown",
    ) -> None:
        ep = self._episodes[episode_id]
        ep["ended_at"] = time.time()
        ep["result"] = _to_dict(result)
        ep["reward"] = _to_dict(reward)

        episode_path = self.episodes_dir / f"{episode_id}.json"
        fd, temp_name = tempfile.mkstemp(prefix=f".{episode_id}.", dir=str(self.episodes_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(ep, fh, indent=2, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_name, episode_path)
            temp_name = None
        finally:
            if temp_name:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
        with self.trace_path.open("a", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(json.dumps(ep, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def export_grpo_jsonl(self, output_path: Path) -> None:
        """Export episodes as (prompt, response, reward) records for GRPO training."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f, self.trace_path.open() as src:
            for line in src:
                ep = json.loads(line)
                spec = ep.get("spec", {})
                reward = ep.get("reward") or {}
                prompt = (
                    f"Task: {spec.get('description', '')}\n"
                    f"Module: {spec.get('module_signature', '')}"
                )
                f.write(json.dumps({
                    "episode_id": ep["episode_id"],
                    "prompt": prompt,
                    "response": ep.get("workflow_code", ""),
                    "reward": float(reward.get("total", 0.0)),
                    "reward_breakdown": reward,
                }) + "\n")
