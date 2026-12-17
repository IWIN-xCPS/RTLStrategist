"""Shared RTLStrategist data contracts for specs, tool calls, workflows, and rewards."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, TypedDict


class RTLSpec(TypedDict):
    """Single RTL design task input."""
    task_id: str
    description: str
    module_signature: str
    testbench: Optional[str]
    reference_rtl: Optional[str]
    metadata: dict


@dataclass
class ToolCall:
    """Single invocation of an EDA tool by a worker."""
    tool: Literal["yosys", "verilator", "iverilog", "sby"]
    inputs: dict
    stdout: str
    stderr: str
    return_code: int
    duration_sec: float
    artifacts: dict = field(default_factory=dict)


@dataclass
class WorkflowResult:
    """Complete execution output returned by WorkflowRuntime."""
    rtl: str
    success: bool
    trace: list[ToolCall]
    intermediate_rtls: list[str]
    error: Optional[str]
    wall_time_sec: float
    token_usage: dict


class RewardBreakdown(TypedDict):
    """Per-component execution reward breakdown."""
    syntax: float
    sim: float
    synth: float
    formal: float
    cost_penalty: float
    complexity_bonus: float
    total: float
