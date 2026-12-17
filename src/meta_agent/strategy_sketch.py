"""Typed strategy fields for RTL generation.

The Planner selects values from a compact set of enums. The Workflow Realizer
uses the sketch to construct a workflow, and EvalRunner uses it to allocate resources.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


DifficultyTier = Literal["SIMPLE", "STANDARD", "COMPLEX"]
DesignType = Literal[
    "combinational", "sequential", "counter", "shift_register", "fsm",
    "protocol", "memory", "arithmetic", "pipeline", "unknown",
]
WorkflowFamily = Literal[
    "boolean_truth_table", "datapath_arithmetic", "cycle_timing_sequential",
    "fsm_state_table", "protocol_transaction", "storage_pointer",
]
Statefulness = Literal["none", "register", "fsm", "memory"]
InterfaceType = Literal["pure_logic", "clocked", "valid_ready", "bus_protocol"]
ComplexityDriver = Literal[
    "long_spec", "many_ports", "wide_signal", "stateful", "cycle_timing",
    "fsm_transitions", "protocol_handshake", "memory_access", "multi_module",
    "arithmetic_precision", "edge_sensitive", "ambiguous_spec",
]
RiskTag = Literal[
    "signature_mismatch", "width_mismatch", "reset_polarity", "reset_value",
    "off_by_one_cycle", "blocking_nonblocking", "incomplete_case",
    "latch_inference", "state_transition_error", "enable_condition_error",
    "handshake_violation", "counter_wraparound", "testbench_strictness",
]
WorkflowStyle = Literal[
    "direct", "direct_sim_refine", "sim_refine_synth",
    "decompose_integrate", "formal_guided", "debug_localize_refine",
]
CheckAction = Literal[
    "simulation", "synthesis", "formal", "localization", "decomposition",
    "width", "reset",
]
StopCondition = Literal[
    "syntax_clean", "simulation_pass", "simulation_pass_and_no_syntax_error",
    "all_required_checks_pass", "budget_exhausted",
]


DIFFICULTY_TIERS = ("SIMPLE", "STANDARD", "COMPLEX")
DESIGN_TYPES = (
    "combinational", "sequential", "counter", "shift_register", "fsm",
    "protocol", "memory", "arithmetic", "pipeline", "unknown",
)
WORKFLOW_FAMILIES = (
    "boolean_truth_table", "datapath_arithmetic", "cycle_timing_sequential",
    "fsm_state_table", "protocol_transaction", "storage_pointer",
)
STATEFULNESS = ("none", "register", "fsm", "memory")
INTERFACE_TYPES = ("pure_logic", "clocked", "valid_ready", "bus_protocol")
COMPLEXITY_DRIVERS = (
    "long_spec", "many_ports", "wide_signal", "stateful", "cycle_timing",
    "fsm_transitions", "protocol_handshake", "memory_access", "multi_module",
    "arithmetic_precision", "edge_sensitive", "ambiguous_spec",
)
RISK_TAGS = (
    "signature_mismatch", "width_mismatch", "reset_polarity", "reset_value",
    "off_by_one_cycle", "blocking_nonblocking", "incomplete_case",
    "latch_inference", "state_transition_error", "enable_condition_error",
    "handshake_violation", "counter_wraparound", "testbench_strictness",
)
WORKFLOW_STYLES = (
    "direct", "direct_sim_refine", "sim_refine_synth",
    "decompose_integrate", "formal_guided", "debug_localize_refine",
)
CHECK_ACTIONS = (
    "simulation", "synthesis", "formal", "localization", "decomposition",
    "width", "reset",
)
STOP_CONDITIONS = (
    "syntax_clean", "simulation_pass", "simulation_pass_and_no_syntax_error",
    "all_required_checks_pass", "budget_exhausted",
)


def strategy_sketch_json_schema() -> dict:
    def obj(properties: dict, required: list[str]) -> dict:
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    def enum(values: tuple[str, ...]) -> dict:
        return {"type": "string", "enum": list(values)}

    def enum_list(values: tuple[str, ...], maximum: int) -> dict:
        return {
            "type": "array",
            "items": enum(values),
            "minItems": 0,
            "maxItems": maximum,
            "uniqueItems": True,
        }

    def number(minimum: float, maximum: float) -> dict:
        return {"type": "number", "minimum": minimum, "maximum": maximum}

    def integer(minimum: int, maximum: int) -> dict:
        return {"type": "integer", "minimum": minimum, "maximum": maximum}

    utility = {
        key: number(0.0, 1.0)
        for key in ("simulation", "synthesis", "formal", "localization", "decomposition")
    }
    return obj({
        "schema_version": {"type": "string", "enum": ["1.0"]},
        "task_profile": obj({
            "design_type": enum(DESIGN_TYPES),
            "statefulness": enum(STATEFULNESS),
            "interface_type": enum(INTERFACE_TYPES),
            "complexity_drivers": enum_list(COMPLEXITY_DRIVERS, 6),
            "risk_tags": enum_list(RISK_TAGS, 8),
        }, ["design_type", "statefulness", "interface_type", "complexity_drivers", "risk_tags"]),
        "difficulty": obj({
            "tier": enum(DIFFICULTY_TIERS),
            "score": integer(1, 10),
            "confidence": number(0.0, 1.0),
        }, ["tier", "score", "confidence"]),
        "workflow_family": enum(WORKFLOW_FAMILIES),
        "verification_utility": obj(utility, list(utility)),
        "constraints": obj({
            "must_preserve_ports": {"type": "boolean"},
            "must_check_reset": {"type": "boolean"},
            "must_check_width": {"type": "boolean"},
            "avoid_extra_modules": {"type": "boolean"},
        }, ["must_preserve_ports", "must_check_reset", "must_check_width", "avoid_extra_modules"]),
        "strategy": obj({
            "workflow_style": enum(WORKFLOW_STYLES),
            "num_candidates": integer(1, 16),
            "max_refine_rounds": integer(0, 8),
            "required_checks": enum_list(CHECK_ACTIONS, 6),
            "optional_checks": enum_list(CHECK_ACTIONS, 6),
            "stop_condition": enum(STOP_CONDITIONS),
            "use_planner": {"type": "boolean"},
            "use_simulator": {"type": "boolean"},
            "use_synthesis": {"type": "boolean"},
            "use_formal": {"type": "boolean"},
            "use_localizer": {"type": "boolean"},
        }, [
            "workflow_style", "num_candidates", "max_refine_rounds",
            "required_checks", "optional_checks", "stop_condition",
            "use_planner", "use_simulator", "use_synthesis", "use_formal",
            "use_localizer",
        ]),
    }, [
        "schema_version", "task_profile", "difficulty", "workflow_family",
        "verification_utility", "constraints", "strategy",
    ])


@dataclass
class DifficultyInfo:
    tier: str = "STANDARD"
    score: int = 5
    confidence: float = 0.5


@dataclass
class TaskProfile:
    design_type: str = "unknown"
    statefulness: str = "none"
    interface_type: str = "pure_logic"
    complexity_drivers: list[str] = field(default_factory=list)
    risk_tags: list[str] = field(default_factory=list)


@dataclass
class StrategyPolicy:
    workflow_style: str = "direct_sim_refine"
    num_candidates: int = 2
    max_refine_rounds: int = 2
    required_checks: list[str] = field(default_factory=lambda: ["simulation"])
    optional_checks: list[str] = field(default_factory=list)
    stop_condition: str = "simulation_pass_and_no_syntax_error"
    use_planner: bool = False
    use_simulator: bool = True
    use_synthesis: bool = False
    use_formal: bool = False
    use_localizer: bool = False


@dataclass
class VerificationUtility:
    simulation: float = 0.8
    synthesis: float = 0.3
    formal: float = 0.1
    localization: float = 0.2
    decomposition: float = 0.1


@dataclass
class StrategyConstraints:
    must_preserve_ports: bool = True
    must_check_reset: bool = False
    must_check_width: bool = False
    avoid_extra_modules: bool = True


def validate_strategy_sketch(data: dict) -> None:
    """Strict validator used at learned-model and training-data boundaries."""
    if not isinstance(data, dict):
        raise ValueError("StrategySketch must be an object")
    schema = {
        (): {
            "schema_version", "workflow_family", "difficulty", "task_profile",
            "verification_utility", "strategy", "constraints",
        },
        ("difficulty",): {"tier", "score", "confidence"},
        ("task_profile",): {
            "design_type", "statefulness", "interface_type",
            "complexity_drivers", "risk_tags",
        },
        ("verification_utility",): {
            "simulation", "synthesis", "formal", "localization", "decomposition",
        },
        ("strategy",): {
            "workflow_style", "num_candidates", "max_refine_rounds",
            "required_checks", "optional_checks", "stop_condition",
            "use_planner", "use_simulator", "use_synthesis", "use_formal",
            "use_localizer",
        },
        ("constraints",): {
            "must_preserve_ports", "must_check_reset", "must_check_width",
            "avoid_extra_modules",
        },
    }
    for path, expected in schema.items():
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing StrategySketch field: {'.'.join(path)}")
            value = value[key]
        if not isinstance(value, dict):
            raise ValueError(f"StrategySketch field must be an object: {'.'.join(path)}")
        missing = sorted(expected - set(value))
        unknown = sorted(set(value) - expected)
        label = ".".join(path) or "top-level"
        if missing:
            raise ValueError(f"missing StrategySketch fields in {label}: {missing}")
        if unknown:
            raise ValueError(f"unknown StrategySketch fields in {label}: {unknown}")
    if data.get("schema_version") != "1.0":
        raise ValueError("StrategySketch schema_version must be '1.0'")
    enums = {
        ("workflow_family",): WORKFLOW_FAMILIES,
        ("difficulty", "tier"): DIFFICULTY_TIERS,
        ("task_profile", "design_type"): DESIGN_TYPES,
        ("task_profile", "statefulness"): STATEFULNESS,
        ("task_profile", "interface_type"): INTERFACE_TYPES,
        ("strategy", "workflow_style"): WORKFLOW_STYLES,
        ("strategy", "stop_condition"): STOP_CONDITIONS,
    }
    for path, allowed in enums.items():
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing StrategySketch field: {'.'.join(path)}")
            value = value[key]
        if value not in allowed:
            raise ValueError(
                f"invalid StrategySketch enum {'.'.join(path)}={value!r}; allowed={list(allowed)}"
            )
    list_enums = {
        ("task_profile", "complexity_drivers"): COMPLEXITY_DRIVERS,
        ("task_profile", "risk_tags"): RISK_TAGS,
        ("strategy", "required_checks"): CHECK_ACTIONS,
        ("strategy", "optional_checks"): CHECK_ACTIONS,
    }
    for path, allowed in list_enums.items():
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing StrategySketch field: {'.'.join(path)}")
            value = value[key]
        if not isinstance(value, list):
            raise ValueError(f"invalid StrategySketch list {'.'.join(path)}: expected list")
        invalid_items = [item for item in value if item not in allowed]
        if invalid_items:
            raise ValueError(
                f"invalid StrategySketch list {'.'.join(path)}: invalid items {invalid_items!r}; "
                f"allowed={list(allowed)}"
            )
        if len(value) != len(set(value)):
            raise ValueError(f"duplicate StrategySketch list values: {'.'.join(path)}")
    list_bounds = {
        ("task_profile", "complexity_drivers"): 6,
        ("task_profile", "risk_tags"): 8,
        ("strategy", "required_checks"): 6,
        ("strategy", "optional_checks"): 6,
    }
    for path, maximum in list_bounds.items():
        value = data[path[0]][path[1]]
        if len(value) > maximum:
            raise ValueError(f"StrategySketch list too long: {'.'.join(path)} (max {maximum})")
    numeric_bounds = {
        ("difficulty", "score"): (1, 10),
        ("difficulty", "confidence"): (0.0, 1.0),
        ("verification_utility", "simulation"): (0.0, 1.0),
        ("verification_utility", "synthesis"): (0.0, 1.0),
        ("verification_utility", "formal"): (0.0, 1.0),
        ("verification_utility", "localization"): (0.0, 1.0),
        ("verification_utility", "decomposition"): (0.0, 1.0),
        ("strategy", "num_candidates"): (1, 16),
        ("strategy", "max_refine_rounds"): (0, 8),
    }
    for path, (lower, upper) in numeric_bounds.items():
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing StrategySketch field: {'.'.join(path)}")
            value = value[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value <= upper:
            raise ValueError(f"StrategySketch field out of bounds: {'.'.join(path)}")
        if path in {
            ("difficulty", "score"),
            ("strategy", "num_candidates"),
            ("strategy", "max_refine_rounds"),
        } and not isinstance(value, int):
            raise ValueError(f"StrategySketch field must be an integer: {'.'.join(path)}")
    bool_paths = [
        ("strategy", name) for name in (
            "use_planner", "use_simulator", "use_synthesis", "use_formal", "use_localizer",
        )
    ] + [("constraints", name) for name in (
        "must_preserve_ports", "must_check_reset", "must_check_width", "avoid_extra_modules",
    )]
    for path in bool_paths:
        value: Any = data
        for key in path:
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing StrategySketch field: {'.'.join(path)}")
            value = value[key]
        if not isinstance(value, bool):
            raise ValueError(f"StrategySketch field must be boolean: {'.'.join(path)}")
    required = set(data["strategy"]["required_checks"])
    optional = set(data["strategy"]["optional_checks"])
    if not required and "simulation" in optional:
        raise ValueError("implicit required simulation cannot also be optional")
    for check, flag in (("formal", "use_formal"), ("synthesis", "use_synthesis"),
                        ("localization", "use_localizer"), ("decomposition", "use_planner")):
        if check in required and not data["strategy"][flag]:
            raise ValueError(f"required {check} needs {flag}")
    if required & optional:
        raise ValueError("StrategySketch required_checks and optional_checks must be disjoint")
    if not data["strategy"]["use_simulator"]:
        raise ValueError("StrategySketch must enable simulation for EDA-grounded execution")


@dataclass
class StrategySketch:
    schema_version: str = "1.0"
    task_profile: TaskProfile = field(default_factory=TaskProfile)
    difficulty: DifficultyInfo = field(default_factory=DifficultyInfo)
    workflow_family: str = "boolean_truth_table"
    verification_utility: VerificationUtility = field(default_factory=VerificationUtility)
    constraints: StrategyConstraints = field(default_factory=StrategyConstraints)
    strategy: StrategyPolicy = field(default_factory=StrategyPolicy)
    # Runtime fallback markers stay outside the serialized sketch.
    internal_markers: str = field(default="", repr=False)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("internal_markers", None)
        return data

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _clamp_int(v: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(v)
    except Exception:
        return default
    return max(lo, min(hi, n))


def _clamp_float(v: Any, lo: float, hi: float, default: float) -> float:
    try:
        n = float(v)
    except Exception:
        return default
    return max(lo, min(hi, n))


def _clean_enum(v: Any, allowed: tuple[str, ...], default: str) -> str:
    s = str(v or "").strip()
    return s if s in allowed else default


def _clean_list(v: Any, allowed: tuple[str, ...], max_len: int) -> list[str]:
    if not isinstance(v, list):
        return []
    out: list[str] = []
    for x in v:
        s = str(x or "").strip()
        if s in allowed and s not in out:
            out.append(s)
        if len(out) >= max_len:
            break
    return out


def infer_workflow_family(data: dict | None = None) -> str:
    """Infer the canonical RTL workflow family from StrategySketch fields."""
    data = data if isinstance(data, dict) else {}
    if data.get("workflow_family") == "recurrence_cellular":
        return "cycle_timing_sequential"
    family = _clean_enum(data.get("workflow_family"), WORKFLOW_FAMILIES, "")
    if family:
        return family
    prof = data.get("task_profile") if isinstance(data.get("task_profile"), dict) else {}
    design_type = str(prof.get("design_type") or "").strip()
    drivers = prof.get("complexity_drivers") if isinstance(prof.get("complexity_drivers"), list) else []
    risks = prof.get("risk_tags") if isinstance(prof.get("risk_tags"), list) else []
    marker_text = " ".join(str(x).lower() for x in [design_type, *drivers, *risks])
    if any(k in marker_text for k in ("recurrence", "cellular", "lfsr", "tap", "rule90", "rule110", "conway")):
        return "cycle_timing_sequential"
    if design_type == "protocol":
        return "protocol_transaction"
    if design_type == "memory":
        return "storage_pointer"
    if design_type == "fsm":
        return "fsm_state_table"
    if design_type == "arithmetic":
        return "datapath_arithmetic"
    if design_type in ("sequential", "counter", "shift_register", "pipeline"):
        return "cycle_timing_sequential"
    return "boolean_truth_table"


def normalize_strategy_sketch(data: dict | StrategySketch | None) -> StrategySketch:
    """Validate/coerce arbitrary data into a StrategySketch."""
    if isinstance(data, StrategySketch):
        return data
    data = data if isinstance(data, dict) else {}
    diff = data.get("difficulty") if isinstance(data.get("difficulty"), dict) else {}
    prof = data.get("task_profile") if isinstance(data.get("task_profile"), dict) else {}
    util = data.get("verification_utility") if isinstance(data.get("verification_utility"), dict) else {}
    strat = data.get("strategy") if isinstance(data.get("strategy"), dict) else {}
    cons = data.get("constraints") if isinstance(data.get("constraints"), dict) else {}

    tier = _clean_enum(diff.get("tier"), DIFFICULTY_TIERS, "STANDARD")
    score_default = {"SIMPLE": 2, "STANDARD": 5, "COMPLEX": 8}[tier]
    candidates_default = {"SIMPLE": 1, "STANDARD": 2, "COMPLEX": 4}[tier]
    sketch = StrategySketch(
        schema_version="1.0",
        workflow_family=infer_workflow_family(data),
        difficulty=DifficultyInfo(
            tier=tier,
            score=_clamp_int(diff.get("score"), 1, 10, score_default),
            confidence=round(_clamp_float(diff.get("confidence"), 0.0, 1.0, 0.5), 3),
        ),
        task_profile=TaskProfile(
            design_type=_clean_enum(prof.get("design_type"), DESIGN_TYPES, "unknown"),
            statefulness=_clean_enum(prof.get("statefulness"), STATEFULNESS, "none"),
            interface_type=_clean_enum(prof.get("interface_type"), INTERFACE_TYPES, "pure_logic"),
            complexity_drivers=_clean_list(prof.get("complexity_drivers"),
                                           COMPLEXITY_DRIVERS, 6),
            risk_tags=_clean_list(prof.get("risk_tags"), RISK_TAGS, 8),
        ),
        verification_utility=VerificationUtility(
            simulation=round(_clamp_float(util.get("simulation"), 0.0, 1.0, 0.8), 3),
            synthesis=round(_clamp_float(util.get("synthesis"), 0.0, 1.0, 0.3), 3),
            formal=round(_clamp_float(util.get("formal"), 0.0, 1.0, 0.1), 3),
            localization=round(_clamp_float(util.get("localization"), 0.0, 1.0, 0.2), 3),
            decomposition=round(_clamp_float(util.get("decomposition"), 0.0, 1.0, 0.1), 3),
        ),
        strategy=StrategyPolicy(
            workflow_style=_clean_enum(strat.get("workflow_style"),
                                       WORKFLOW_STYLES, "direct_sim_refine"),
            num_candidates=_clamp_int(strat.get("num_candidates"), 1, 16, candidates_default),
            max_refine_rounds=_clamp_int(strat.get("max_refine_rounds"), 0, 8, 2),
            required_checks=(
                _clean_list(strat.get("required_checks"), CHECK_ACTIONS, 6)
                or ["simulation"]
            ),
            optional_checks=_clean_list(strat.get("optional_checks"), CHECK_ACTIONS, 6),
            stop_condition=_clean_enum(
                strat.get("stop_condition"),
                STOP_CONDITIONS,
                "simulation_pass_and_no_syntax_error",
            ),
            use_planner=bool(strat.get("use_planner", False)),
            use_simulator=bool(strat.get("use_simulator", True)),
            use_synthesis=bool(strat.get("use_synthesis", False)),
            use_formal=bool(strat.get("use_formal", False)),
            use_localizer=bool(strat.get("use_localizer", False)),
        ),
        constraints=StrategyConstraints(
            must_preserve_ports=bool(cons.get("must_preserve_ports", True)),
            must_check_reset=bool(cons.get("must_check_reset", False)),
            must_check_width=bool(cons.get("must_check_width", False)),
            avoid_extra_modules=bool(cons.get("avoid_extra_modules", True)),
        ),
        internal_markers=str(data.get("_internal_markers") or "")[:240],
    )
    return sketch


def sketch_from_json(text: str) -> StrategySketch:
    try:
        data = json.loads(text)
    except Exception:
        data = {}
    return normalize_strategy_sketch(data)


def render_strategy_sketch_for_prompt(sketch: StrategySketch | dict | None) -> str:
    c = normalize_strategy_sketch(sketch)
    return (
        "StrategySketch JSON (follow this as binding high-level policy; do not "
        "invent tools outside the API contract):\n"
        "```json\n"
        f"{c.to_json(indent=2)}\n"
        "```"
    )
