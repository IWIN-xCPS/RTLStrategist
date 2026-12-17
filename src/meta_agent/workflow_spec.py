"""WorkflowSpec IR and deterministic renderer for StrategySketch workflows."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from src.meta_agent.strategy_sketch import StrategySketch, normalize_strategy_sketch
from src.meta_agent.workflow_prompting import compile_designer_plan, family_contract


_ALLOWED_ROLES = {
    "designer", "simulator", "reviewer", "decomposer", "waveform_localizer",
    "sva_writer", "formal_verifier", "synthesizer",
}
_ALLOWED_ACTIONS = {
    "interface_contract", "decomposition", "design", "simulation",
    "waveform_localize_refine", "formal_check", "synthesis_check",
}
_ALLOWED_STOPS = {
    "syntax_clean", "simulation_pass", "simulation_pass_and_no_syntax_error",
    "all_required_checks_pass", "budget_exhausted",
}
_WORKFLOW_FIELDS = {
    "family", "agent_roles", "tool_schedule", "evidence_schema",
    "repair_policy", "stop_condition", "fallback",
}
_REPAIR_FIELDS = {
    "max_refine_rounds", "target", "preserve_ports", "check_reset",
    "check_width", "task_rules",
}
_FALLBACK_FIELDS = {"online_replan", "do_not_repeat_family"}
_LIMIT_FIELDS = {"num_candidates", "max_refine_rounds"}


@dataclass
class WorkflowSpec:
    family: str
    agent_roles: list[str] = field(default_factory=list)
    tool_schedule: list[str] = field(default_factory=list)
    evidence_schema: list[str | dict] = field(default_factory=list)
    repair_policy: dict = field(default_factory=dict)
    stop_condition: str = "simulation_pass_and_no_syntax_error"
    fallback: dict = field(default_factory=dict)
    limits: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def validate_workflow_spec_input(
    data: dict,
    sketch: StrategySketch | dict | None,
    *,
    require_limits: bool = False,
    require_typed_evidence: bool = False,
) -> None:
    """Validate the Realizer's raw JSON before any defaults can hide errors."""
    if not isinstance(data, dict):
        raise ValueError("WorkflowSpec must be an object")
    missing = sorted(_WORKFLOW_FIELDS - set(data))
    if (require_limits or require_typed_evidence) and "limits" not in data:
        missing.append("limits")
    unknown = sorted(set(data) - (_WORKFLOW_FIELDS | {"limits"}))
    if missing:
        raise ValueError(f"missing WorkflowSpec fields: {missing}")
    if unknown:
        raise ValueError(f"unknown WorkflowSpec fields: {unknown}")
    for field_name in ("agent_roles", "tool_schedule"):
        value = data.get(field_name)
        if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value):
            raise ValueError(f"WorkflowSpec {field_name} must be a non-empty string list")
    evidence = data["evidence_schema"]
    if not isinstance(evidence, list):
        raise ValueError("WorkflowSpec evidence_schema must be an array")
    if require_typed_evidence or any(isinstance(item, dict) for item in evidence):
        _validate_evidence(evidence, data["tool_schedule"])
    elif any(not isinstance(item, str) or not item.strip() for item in evidence):
        raise ValueError("WorkflowSpec evidence_schema must be a string list")
    repair = data.get("repair_policy")
    fallback = data.get("fallback")
    if not isinstance(repair, dict):
        raise ValueError("WorkflowSpec repair_policy must be an object")
    if not isinstance(fallback, dict):
        raise ValueError("WorkflowSpec fallback must be an object")
    unknown_repair = sorted(set(repair) - _REPAIR_FIELDS)
    unknown_fallback = sorted(set(fallback) - _FALLBACK_FIELDS)
    if unknown_repair:
        raise ValueError(f"unknown WorkflowSpec repair_policy fields: {unknown_repair}")
    if unknown_fallback:
        raise ValueError(f"unknown WorkflowSpec fallback fields: {unknown_fallback}")
    if "max_refine_rounds" not in repair or "target" not in repair:
        raise ValueError("WorkflowSpec repair_policy requires max_refine_rounds and target")
    if not isinstance(repair["max_refine_rounds"], int) or isinstance(repair["max_refine_rounds"], bool):
        raise ValueError("WorkflowSpec max_refine_rounds must be an integer")
    if not isinstance(repair["target"], str) or not repair["target"].strip():
        raise ValueError("WorkflowSpec repair target must be a non-empty string")
    for key in ("preserve_ports", "check_reset", "check_width"):
        if key in repair and not isinstance(repair[key], bool):
            raise ValueError(f"WorkflowSpec repair_policy.{key} must be boolean")
    if "task_rules" in repair and (
        not isinstance(repair["task_rules"], list)
        or any(not isinstance(x, str) or not x.strip() for x in repair["task_rules"])
    ):
        raise ValueError("WorkflowSpec repair_policy.task_rules must be a string list")
    if "online_replan" in fallback and not isinstance(fallback["online_replan"], bool):
        raise ValueError("WorkflowSpec fallback.online_replan must be boolean")
    if "do_not_repeat_family" in fallback and not isinstance(fallback["do_not_repeat_family"], str):
        raise ValueError("WorkflowSpec fallback.do_not_repeat_family must be a string")
    if "limits" in data:
        limits = data["limits"]
        if not isinstance(limits, dict) or set(limits) != _LIMIT_FIELDS:
            raise ValueError("WorkflowSpec limits requires num_candidates and max_refine_rounds")
        if any(type(value) is not int for value in limits.values()):
            raise ValueError("WorkflowSpec limits values must be integers")

    # Reuse the canonical permission/dependency/resource checks without allowing
    # the normalizer to repair an invalid model output first.
    validate_workflow_spec(WorkflowSpec(
        family=data["family"],
        agent_roles=list(data["agent_roles"]),
        tool_schedule=list(data["tool_schedule"]),
        evidence_schema=list(data["evidence_schema"]),
        repair_policy=dict(repair),
        stop_condition=data["stop_condition"],
        fallback=dict(fallback),
        limits=data.get("limits", {}),
    ), sketch)


def normalize_workflow_spec(data: dict | WorkflowSpec | None,
                            sketch: StrategySketch | dict | None = None) -> WorkflowSpec:
    if isinstance(data, WorkflowSpec):
        return data
    base = workflow_spec_from_sketch(sketch)
    data = data if isinstance(data, dict) else {}
    family = data.get("family") if isinstance(data.get("family"), str) else base.family
    if family != base.family:
        # A suggested family switch belongs in replan_state; renderer keeps the
        # StrategySketch family as the binding policy for this candidate.
        family = base.family
    def _str_list(v, fallback):
        if not isinstance(v, list):
            return list(fallback)
        out = []
        for x in v:
            s = str(x or "").strip()
            if s and s not in out:
                out.append(s)
        return out or list(fallback)
    repair = data.get("repair_policy") if isinstance(data.get("repair_policy"), dict) else {}
    fallback = data.get("fallback") if isinstance(data.get("fallback"), dict) else {}
    roles = _str_list(data.get("agent_roles"), base.agent_roles)
    schedule = _str_list(data.get("tool_schedule"), base.tool_schedule)
    card = normalize_strategy_sketch(sketch)

    def _bind(items: list[str], item: str, enabled: bool) -> None:
        if enabled and item not in items:
            items.append(item)
        if not enabled:
            items[:] = [value for value in items if value != item]

    for item in ("interface_contract", "design", "simulation"):
        if item not in schedule:
            schedule.append(item)
    _bind(schedule, "decomposition", card.strategy.use_planner)
    _bind(schedule, "waveform_localize_refine", card.strategy.use_localizer)
    _bind(schedule, "formal_check", card.strategy.use_formal)
    _bind(schedule, "synthesis_check", card.strategy.use_synthesis)
    if "decomposition" in schedule:
        schedule.remove("decomposition")
        schedule.insert(schedule.index("design"), "decomposition")
    _bind(roles, "decomposer", card.strategy.use_planner)
    _bind(roles, "waveform_localizer", card.strategy.use_localizer)
    _bind(roles, "sva_writer", card.strategy.use_formal)
    _bind(roles, "formal_verifier", card.strategy.use_formal)
    _bind(roles, "synthesizer", card.strategy.use_synthesis)
    normalized_repair = {**base.repair_policy, **repair}
    limits = data.get("limits")
    if not isinstance(limits, dict) or set(limits) != _LIMIT_FIELDS:
        limits = base.limits
    normalized_repair["max_refine_rounds"] = limits["max_refine_rounds"]
    normalized = WorkflowSpec(
        family=family,
        agent_roles=roles,
        tool_schedule=schedule,
        evidence_schema=(
            list(data["evidence_schema"]) if isinstance(data.get("evidence_schema"), list)
            and any(isinstance(item, dict) for item in data["evidence_schema"])
            else _str_list(data.get("evidence_schema"), base.evidence_schema)
        ),
        repair_policy=normalized_repair,
        stop_condition=str(data.get("stop_condition") or base.stop_condition),
        fallback={**base.fallback, **fallback},
        limits=dict(limits),
    )
    validate_workflow_spec(normalized, card)
    return normalized


def validate_workflow_spec(
    spec: WorkflowSpec,
    sketch: StrategySketch | dict | None,
) -> None:
    """Deterministically enforce schema, permissions, dependencies and bounds."""
    card = normalize_strategy_sketch(sketch)
    errors: list[str] = []
    unknown_roles = sorted(set(spec.agent_roles) - _ALLOWED_ROLES)
    unknown_actions = sorted(set(spec.tool_schedule) - _ALLOWED_ACTIONS)
    if unknown_roles:
        errors.append(f"unknown agent roles: {unknown_roles}")
    if unknown_actions:
        errors.append(f"unknown tool actions: {unknown_actions}")
    if len(spec.agent_roles) != len(set(spec.agent_roles)):
        errors.append("agent_roles contains duplicates")
    if len(spec.tool_schedule) != len(set(spec.tool_schedule)):
        errors.append("tool_schedule contains duplicates")
    if not {"designer", "simulator", "reviewer"}.issubset(set(spec.agent_roles)):
        errors.append("designer, simulator and reviewer roles are mandatory")
    if spec.family != card.workflow_family:
        errors.append("workflow family is not bound to StrategySketch")
    mandatory = ("interface_contract", "design", "simulation")
    if any(action not in spec.tool_schedule for action in mandatory):
        errors.append("interface_contract, design and simulation are mandatory")
    elif not (
        spec.tool_schedule.index("interface_contract")
        < spec.tool_schedule.index("design")
        < spec.tool_schedule.index("simulation")
    ):
        errors.append("mandatory action dependencies are out of order")
    permissions = {
        "decomposition": card.strategy.use_planner,
        "waveform_localize_refine": card.strategy.use_localizer,
        "formal_check": card.strategy.use_formal,
        "synthesis_check": card.strategy.use_synthesis,
    }
    for action, enabled in permissions.items():
        if (action in spec.tool_schedule) != bool(enabled):
            errors.append(f"tool permission mismatch for {action}")
    role_dependencies = {
        "decomposition": {"decomposer"},
        "waveform_localize_refine": {"waveform_localizer"},
        "formal_check": {"sva_writer", "formal_verifier"},
        "synthesis_check": {"synthesizer"},
    }
    for action, roles in role_dependencies.items():
        if action in spec.tool_schedule and not roles.issubset(set(spec.agent_roles)):
            errors.append(f"missing role dependency for {action}")
    specialized_permissions = {
        "decomposer": card.strategy.use_planner,
        "waveform_localizer": card.strategy.use_localizer,
        "sva_writer": card.strategy.use_formal,
        "formal_verifier": card.strategy.use_formal,
        "synthesizer": card.strategy.use_synthesis,
    }
    for role, enabled in specialized_permissions.items():
        if (role in spec.agent_roles) != bool(enabled):
            errors.append(f"role permission mismatch for {role}")
    if "decomposition" in spec.tool_schedule and (
        spec.tool_schedule.index("decomposition") > spec.tool_schedule.index("design")
    ):
        errors.append("decomposition evidence must precede design")
    for action in ("waveform_localize_refine", "formal_check", "synthesis_check"):
        if action in spec.tool_schedule and (
            spec.tool_schedule.index(action) < spec.tool_schedule.index("simulation")
        ):
            errors.append(f"{action} requires preceding simulation evidence")
    if spec.stop_condition not in _ALLOWED_STOPS:
        errors.append(f"unsupported stop condition: {spec.stop_condition}")
    rounds = spec.repair_policy.get("max_refine_rounds")
    if not isinstance(rounds, int) or rounds < 0 or rounds > card.strategy.max_refine_rounds:
        errors.append("max_refine_rounds exceeds StrategySketch resource bound")
    if spec.limits:
        if (set(spec.limits) != _LIMIT_FIELDS
                or spec.limits.get("num_candidates") != card.strategy.num_candidates
                or spec.limits.get("max_refine_rounds") != rounds
                or any(type(value) is not int for value in spec.limits.values())):
            errors.append("WorkflowSpec limits must match the StrategySketch and repair policy")
    constraint_bindings = {
        "preserve_ports": card.constraints.must_preserve_ports,
        "check_reset": card.constraints.must_check_reset,
        "check_width": card.constraints.must_check_width,
    }
    for field_name, expected in constraint_bindings.items():
        if spec.repair_policy.get(field_name) is not bool(expected):
            errors.append(f"repair policy is not bound to StrategySketch constraint: {field_name}")
    target = spec.repair_policy.get("target")
    if not isinstance(target, str) or not target.strip():
        errors.append("repair policy requires a non-empty semantic target")
    if spec.fallback.get("do_not_repeat_family") != card.workflow_family:
        errors.append("fallback do_not_repeat_family must equal the current family")
    if not spec.evidence_schema or len(spec.evidence_schema) > 16:
        errors.append("evidence_schema must contain 1..16 declarations")
    if any(isinstance(item, dict) for item in spec.evidence_schema):
        _validate_evidence(spec.evidence_schema, spec.tool_schedule)
    if len(spec.agent_roles) > 12 or len(spec.tool_schedule) > 12:
        errors.append("workflow exceeds deterministic role/action bounds")
    if errors:
        raise ValueError("invalid WorkflowSpec: " + "; ".join(errors))


def _evidence_bindings(schedule: list[str]) -> dict[str, tuple[str, list[str]]]:
    checks = [action for action in ("formal_check", "synthesis_check") if action in schedule]
    bindings = {
        "interface": ("interface_contract", ["design", "repair"]),
        "candidate_rtl": ("design", ["simulation", *checks]),
        "simulation_verdict": ("simulation", ["repair", "stop"]),
    }
    if "decomposition" in schedule:
        bindings["module_plan"] = ("decomposition", ["design"])
    if "waveform_localize_refine" in schedule:
        bindings["simulation_verdict"][1].append("waveform_localize_refine")
        bindings["waveform_diagnostic"] = ("waveform_localize_refine", ["repair"])
    for action in checks:
        bindings[action + "_report"] = (action, ["repair", "stop"])
    return bindings


def _validate_evidence(evidence: list, schedule: list[str]) -> None:
    expected = _evidence_bindings(schedule)
    seen = set()
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"kind", "producer", "consumers", "detail"}:
            raise ValueError("typed evidence requires kind, producer, consumers and detail")
        kind = item["kind"]
        if not isinstance(kind, str) or kind not in expected or kind in seen:
            raise ValueError(f"unknown or repeated evidence kind: {kind!r}")
        producer, consumers = expected[kind]
        if item["producer"] != producer or producer not in schedule:
            raise ValueError(f"wrong or disabled evidence producer for {kind}")
        actual = item["consumers"]
        if (
            not isinstance(actual, list) or not all(isinstance(value, str) for value in actual)
            or len(actual) != len(consumers) or set(actual) != set(consumers)
        ):
            raise ValueError(f"incorrect evidence consumers for {kind}")
        for consumer in actual:
            if consumer in {"repair", "stop"}:
                continue
            if consumer not in schedule or schedule.index(consumer) <= schedule.index(producer):
                raise ValueError(f"{consumer} must follow the producer of {kind}")
        if not isinstance(item["detail"], str) or not item["detail"].strip():
            raise ValueError(f"evidence detail must describe {kind}")
        seen.add(kind)
    if seen != set(expected):
        raise ValueError(f"missing typed evidence declarations: {sorted(set(expected) - seen)}")


def workflow_spec_from_sketch(
    sketch: StrategySketch | dict | None, *, typed_evidence: bool = False,
) -> WorkflowSpec:
    c = normalize_strategy_sketch(sketch)
    contract = family_contract(c.workflow_family)
    roles = ["designer", "simulator", "reviewer"]
    schedule = ["interface_contract", "design", "simulation"]
    if c.strategy.use_planner:
        roles.insert(0, "decomposer")
        schedule.insert(1, "decomposition")
    if c.strategy.use_localizer:
        roles.append("waveform_localizer")
        schedule.append("waveform_localize_refine")
    if c.strategy.use_formal:
        roles.append("sva_writer")
        roles.append("formal_verifier")
        schedule.append("formal_check")
    if c.strategy.use_synthesis:
        roles.append("synthesizer")
        schedule.append("synthesis_check")
    roles = list(dict.fromkeys(roles))
    schedule = list(dict.fromkeys(schedule))
    evidence = [
        "interface_contract", contract["evidence"],
        "first failing cycle when waveform evidence is available",
    ]
    if typed_evidence:
        evidence = [
            {"kind": kind, "producer": producer, "consumers": consumers,
             "detail": contract["evidence"] if kind == "simulation_verdict" else kind.replace("_", " ")}
            for kind, (producer, consumers) in _evidence_bindings(schedule).items()
        ]
    spec = WorkflowSpec(
        family=c.workflow_family,
        agent_roles=roles,
        tool_schedule=schedule,
        evidence_schema=evidence,
        repair_policy={
            "max_refine_rounds": c.strategy.max_refine_rounds,
            "target": contract["repair"],
            "preserve_ports": c.constraints.must_preserve_ports,
            "check_reset": c.constraints.must_check_reset,
            "check_width": c.constraints.must_check_width,
        },
        stop_condition=c.strategy.stop_condition,
        fallback={
            "online_replan": c.difficulty.tier == "COMPLEX" or c.strategy.max_refine_rounds >= 3,
            "do_not_repeat_family": c.workflow_family,
        },
        limits={
            "num_candidates": c.strategy.num_candidates,
            "max_refine_rounds": c.strategy.max_refine_rounds,
        },
    )
    spec = apply_sea_preflight(spec, c, preserve_tool_toggles=True)
    validate_workflow_spec(spec, c)
    return spec


def apply_sea_preflight(
    spec: WorkflowSpec,
    sketch: StrategySketch | dict | None,
    *,
    preserve_tool_toggles: bool = False,
) -> WorkflowSpec:
    """Patch obvious planned risk/evidence gaps before workflow rendering."""
    from src.eval.sea import evidence_gap, planned_risk_vector

    c = normalize_strategy_sketch(sketch)
    fixed = WorkflowSpec(
        family=spec.family,
        agent_roles=list(spec.agent_roles),
        tool_schedule=list(spec.tool_schedule),
        evidence_schema=list(spec.evidence_schema),
        repair_policy=dict(spec.repair_policy),
        stop_condition=spec.stop_condition,
        fallback=dict(spec.fallback),
        limits=dict(spec.limits),
    )
    gaps = evidence_gap(planned_risk_vector(c, fixed), fixed)
    if not gaps:
        return fixed

    def _add(xs: list[str], item: str) -> None:
        if item not in xs:
            xs.append(item)

    if (
        any(k in gaps for k in ("protocol", "state", "timing", "storage"))
        and (not preserve_tool_toggles or c.strategy.use_formal)
    ):
        _add(fixed.agent_roles, "sva_writer")
        _add(fixed.agent_roles, "formal_verifier")
        _add(fixed.tool_schedule, "formal_check")
    if (
        any(k in gaps for k in ("state", "timing", "protocol", "storage", "special"))
        and (not preserve_tool_toggles or c.strategy.use_localizer)
    ):
        _add(fixed.agent_roles, "waveform_localizer")
        _add(fixed.tool_schedule, "waveform_localize_refine")
    if (
        any(k in gaps for k in ("width", "signedness", "overflow", "combinational"))
        and (not preserve_tool_toggles or c.strategy.use_synthesis)
    ):
        _add(fixed.agent_roles, "synthesizer")
        _add(fixed.tool_schedule, "synthesis_check")
    if all(isinstance(item, str) for item in fixed.evidence_schema):
        _add(
            fixed.evidence_schema,
            "SEA preflight: cover planned semantic residuals " + ", ".join(sorted(gaps)),
        )
        fixed.fallback["sea_preflight_gaps"] = gaps
    return fixed


def _disabled_tools_from_env() -> set[str]:
    raw = os.getenv("RTLSTRATEGIST_WORKFLOW_DISABLE_TOOLS", "")
    aliases = {
        "decomposer": "decomposition",
        "planner": "decomposition",
        "localizer": "waveform_localize_refine",
        "localization": "waveform_localize_refine",
        "formal": "formal_check",
        "sva": "formal_check",
        "synthesis": "synthesis_check",
        "synth": "synthesis_check",
    }
    out: set[str] = set()
    for item in raw.split(","):
        key = item.strip().lower()
        if key:
            out.add(aliases.get(key, key))
    return out


def render_workflow(spec: WorkflowSpec, sketch: StrategySketch | dict | None = None) -> str:
    """Render a conservative executable workflow for the current runtime API."""
    c = normalize_strategy_sketch(sketch)
    plan = compile_designer_plan(c).replace('"""', "'''")
    declared_contract = 'Declared WorkflowSpec contract: ' + repr({
        'evidence_to_collect': spec.evidence_schema,
        'repair_policy': spec.repair_policy,
        'stop_condition': spec.stop_condition,
        'complexity_drivers': c.task_profile.complexity_drivers,
        'verification_utility': asdict(c.verification_utility),
    })
    typed = any(isinstance(item, dict) for item in spec.evidence_schema)
    disabled = set() if typed else _disabled_tools_from_env()
    schedule = [x for x in spec.tool_schedule if x not in disabled]
    use_decomp = "decomposition" in schedule
    use_localizer = "waveform_localize_refine" in schedule
    cfa_execute_declared_actions = (
        os.getenv("RTLSTRATEGIST_CFA_EXECUTE_DECLARED_ACTIONS", "0") == "1"
    )
    repair_enabled = typed or os.getenv("RTLSTRATEGIST_WORKFLOW_REPAIR_MODE", "local").strip().lower() != "none"
    refine_rounds = (
        max(0, int(spec.repair_policy.get("max_refine_rounds", c.strategy.max_refine_rounds)))
        if repair_enabled
        else 0
    )
    task_rules = [
        str(x).strip()
        for x in (spec.repair_policy.get("task_rules") or [])
        if str(x).strip()
    ][:8]
    if task_rules:
        task_rules_text = (
            "Runtime task-specific rules inferred from this task's observable evidence. "
            "These are not hard-coded benchmark rules; preserve them unless later evidence contradicts them.\n"
            + "\n".join(f"- {rule}" for rule in task_rules)
        )
    else:
        task_rules_text = ""

    lines: list[str] = [
        "def run(spec, runtime):",
        "    desc = spec.get('description') or ''",
        "    sig = spec.get('module_signature') or ''",
        "    tb = spec.get('testbench')",
        "    interface_contract = (",
        "        'Official interface contract. Copy the TopModule/module header exactly when present; '",
        "        'never change port names, directions, widths, or reset sync/async/polarity. '",
        "        'Emit exactly one public top module with that interface. '",
        "        'Helper submodules may have custom ports, but they must be wrapped by the exact public top module.\\n' + sig",
        "    )",
        "    if sig.startswith('module ') and '(' not in sig:",
        "        interface_contract = 'Top name only: ' + sig + '. Infer all ports and parameters from the description.'",
        f"    task_rules_text = {task_rules_text!r}",
        f"    family_plan = {plan!r}",
        "    prompt = interface_contract + '\\n\\n' + desc + '\\n\\n' + family_plan",
        "    if task_rules_text:",
        "        prompt = prompt + '\\n\\n' + task_rules_text",
        f"    declared_contract = {declared_contract!r}",
        "    prompt = prompt + '\\n\\n' + declared_contract",
        "    feedback_prefix = interface_contract + '\\n\\nFunctional specification:\\n' + desc + '\\n\\nStrategy:\\n' + family_plan + '\\n\\n' + declared_contract + '\\n\\n'",
        "    if task_rules_text:",
        "        feedback_prefix = feedback_prefix + task_rules_text + '\\n\\n'",
    ]
    execution_start = len(lines)
    if use_decomp:
        max_subs = max(1, min(3, int(os.getenv("RTLSTRATEGIST_DECOMP_MAX_SUBMODULES", "3") or "3")))
        lines += [
            "    def parse_complete_modules(rtl_text):",
            "        mods = []",
            "        lines_sv = (rtl_text or '').splitlines()",
            "        in_mod = False",
            "        cur_name = ''",
            "        hdr_done = False",
            "        hdr_lines = []",
            "        in_nonansi_ports = False",
            "        for raw_ln in lines_sv:",
            "            cpos = raw_ln.find('//')",
            "            ln = raw_ln[:cpos] if cpos >= 0 else raw_ln",
            "            s = ln.strip()",
            "            if not s:",
            "                continue",
            "            if not in_mod:",
            "                if s.startswith('module ') or s.startswith('module\\t'):",
            "                    rest = s[6:].strip()",
            "                    tok = ''",
            "                    for ch in rest:",
            "                        if ch.isalnum() or ch == '_':",
            "                            tok += ch",
            "                        else:",
            "                            break",
            "                    if tok:",
            "                        in_mod = True",
            "                        cur_name = tok",
            "                        hdr_done = False",
            "                        hdr_lines = []",
            "                        in_nonansi_ports = False",
            "                        semi = s.find(';')",
            "                        if semi >= 0:",
            "                            hdr_lines.append(s[:semi + 1])",
            "                            hdr_done = True",
            "                            tail = s[semi + 1:].strip()",
            "                            if 'endmodule' in tail.replace(':', ' ').replace(';', ' ').split():",
            "                                mods.append((cur_name, '\\n'.join(hdr_lines)))",
            "                                in_mod = False",
            "                        else:",
            "                            hdr_lines.append(s)",
            "                continue",
            "            if not hdr_done:",
            "                semi = s.find(';')",
            "                if semi >= 0:",
            "                    hdr_lines.append(s[:semi + 1])",
            "                    hdr_done = True",
            "                    joined_hdr = ' '.join(hdr_lines)",
            "                    in_nonansi_ports = ('(' in joined_hdr) and ('input' not in joined_hdr) and ('output' not in joined_hdr) and ('inout' not in joined_hdr)",
            "                    tail = s[semi + 1:].strip()",
            "                    if 'endmodule' in tail.replace(':', ' ').replace(';', ' ').split():",
            "                        mods.append((cur_name, '\\n'.join(hdr_lines)))",
            "                        in_mod = False",
            "                else:",
            "                    hdr_lines.append(s)",
            "                continue",
            "            if in_nonansi_ports and (s.startswith('input ') or s.startswith('input\\t') or s.startswith('input[') or s.startswith('output ') or s.startswith('output\\t') or s.startswith('output[') or s.startswith('inout ') or s.startswith('inout\\t') or s.startswith('inout[')):",
            "                if len(hdr_lines) < 24:",
            "                    hdr_lines.append(s)",
            "            else:",
            "                in_nonansi_ports = False",
            "            if s == 'endmodule' or s.startswith('endmodule:') or s.startswith('endmodule;') or s.startswith('endmodule :') or (s.endswith('endmodule') and 'endmodule' in s.replace(':', ' ').replace(';', ' ').split()):",
            "                mods.append((cur_name, '\\n'.join(hdr_lines)))",
            "                in_mod = False",
            "        return mods",
            "    def extract_helper_headers(rtl_text):",
            "        out = []",
            "        seen = []",
            "        for mname, mhdr in parse_complete_modules(rtl_text):",
            "            if mname != 'TopModule' and mname != 'top_module' and mname not in seen:",
            "                seen.append(mname)",
            "                out.append(mhdr[:900])",
            "        return out",
            "    try:",
            f"        plan = runtime.decomposer.decompose(desc, max_submodules={max_subs})",
            "    except Exception:",
            "        plan = None",
            "    raw_subs = plan.submodules if (plan is not None and plan.submodules) else []",
            "    subs = []",
            "    seen_sub_names = []",
            "    for sm in raw_subs:",
            "        sm_name = (sm.name or '').strip()",
            "        if not sm_name or sm_name == 'TopModule' or sm_name == 'top_module' or sm_name in seen_sub_names:",
            "            continue",
            "        valid_id = (sm_name[0].isalpha() or sm_name[0] == '_')",
            "        for ch in sm_name:",
            "            if not (ch.isalnum() or ch == '_'):",
            "                valid_id = False",
            "        if not valid_id:",
            "            continue",
            "        seen_sub_names.append(sm_name)",
            "        subs.append(sm)",
            f"        if len(subs) >= {max_subs}:",
            "            break",
            "    parts = []",
            "    helper_headers = []",
            "    decomp_ok = len(subs) >= 2",
            "    if decomp_ok:",
            "        strat_ctx = str(plan.integration_strategy or '')[:400]",
            "        for sm in subs:",
            "            sm_name = (sm.name or '').strip()",
            "            sub_prompt = (",
            "                'Submodule-only contract (internal helper module; NOT the public TopModule).\\n'",
            "                + 'Keep the public top-level interface separate and Do NOT emit the public top module here.\\n'",
            "                + 'Design ONLY helper submodule ' + sm_name + ' as a concise, complete, synthesizable Verilog module `module ' + sm_name + ' (...) ... endmodule`.\\n'",
            "                + 'Submodule description: ' + str(sm.description or '') + '\\n'",
            "                + 'Inputs: ' + str(sm.inputs or []) + '\\n'",
            "                + 'Outputs: ' + str(sm.outputs or []) + '\\n'",
            "                + 'Integration context: ' + strat_ctx",
            "            )",
            "            try:",
            "                sub = runtime.designer.generate(sub_prompt)",
            "            except Exception:",
            "                decomp_ok = False",
            "                break",
            "            hdrs = extract_helper_headers(sub)",
            "            if not hdrs:",
            "                decomp_ok = False",
            "                break",
            "            runtime.record_rtl(sub)",
            "            parts.append(sub)",
            "            for h in hdrs:",
            "                if len(helper_headers) < 6:",
            "                    helper_headers.append(h)",
            "    rtl = ''",
            "    if decomp_ok and parts and helper_headers:",
            "        headers_block = '\\n'.join(helper_headers)[:2400]",
            "        top_prompt = (",
            "            prompt",
            "            + '\\n\\nAlready generated helper submodules (exact module headers and port declarations - instantiate using these EXACT module names, parameters, and port names/widths):\\n'",
            "            + '```verilog\\n' + headers_block + '\\n```\\n'",
            "            + 'Integrate helper submodules: ' + str(plan.integration_strategy or '') + '\\n'",
            "            + 'Output ONLY the exact public top module once, with the official interface contract (do not duplicate helper modules unless modifying them).'",
            "        )",
            "        try:",
            "            top = runtime.designer.generate(top_prompt)",
            "        except Exception:",
            "            top = ''",
            "        if parse_complete_modules(top):",
            "            runtime.record_rtl(top)",
            "            parts.append(top)",
            "            rtl = runtime.merge_rtl_parts(parts)",
            "    if not parse_complete_modules(rtl):",
            "        rtl = runtime.designer.generate(prompt)",
        ]
    else:
        lines += ["    rtl = runtime.designer.generate(prompt)"]
    if typed:
        initial_design = lines[execution_start:]
        lines[execution_start:] = [
            "    rtl = spec.get('_public_incumbent_rtl')",
            "    if not rtl:",
            *["    " + line for line in initial_design],
        ]
        if use_decomp:
            max_subs = max(1, min(3, int(os.getenv("RTLSTRATEGIST_DECOMP_MAX_SUBMODULES", "3") or "3")))
            lines.extend([
                "    else:",
                "        try:",
                f"            revision_plan = runtime.decomposer.decompose(desc, max_submodules={max_subs})",
                "            if revision_plan is not None and revision_plan.integration_strategy:",
                "                feedback_prefix = feedback_prefix + '\\nRevised module plan: ' + str(revision_plan.integration_strategy)[:600] + '\\n'",
                "        except Exception:",
                "            pass",
            ])
    lines += [
        "    runtime.record_rtl(rtl)",
        "    if tb is None:",
        "        return rtl",
        "    sim = runtime.simulator.run(rtl, tb, timeout_sec=60)",
    ]
    lines.append(f"    remaining_repairs = {refine_rounds}")
    if typed:
        lines.extend([
            "    inherited_repairs = spec.get('_remaining_repairs')",
            "    if inherited_repairs is not None:",
            "        remaining_repairs = min(remaining_repairs, inherited_repairs)",
        ])
    if spec.stop_condition == "budget_exhausted":
        stop_simulation = "False"
    elif spec.stop_condition == "syntax_clean":
        stop_simulation = "sim.error_msg is None"
    else:
        stop_simulation = "sim.error_msg is None and sim.pass_rate >= 1.0"

    def simulation_repairs():
        if refine_rounds <= 0:
            return
        lines.extend([
            "    rejected_history = []",
            "    rejected_notes = ''",
            "    unchanged_streak = 0",
            f"    for _ in range({refine_rounds}):",
            f"        if remaining_repairs <= 0 or ({stop_simulation}):",
            "            break",
        ])
        if use_localizer:
            lines.extend([
                "        hint = runtime.localizer.from_sim_failure(sim, rtl, tb)",
                "        feedback = (hint.natural_language_hint or '') + '\\n\\nSimulation log:\\n' + (sim.log or '')",
            ])
        else:
            lines.append("        feedback = sim.log")
        lines.extend([
            "        if rejected_notes:",
            "            feedback = feedback + rejected_notes",
            "        remaining_repairs -= 1",
            "        feedback = feedback_prefix + feedback",
            "        prev_rtl = rtl",
            "        local_candidate_rtl = runtime.designer.refine(rtl, feedback)",
            "        if not (local_candidate_rtl or '').strip():",
            "            unchanged_streak = 0",
            "            runtime.record_rtl(rtl)",
            "            rejected_history.append('\\nPrevious repair produced empty/truncated RTL (no complete module extracted); output ONLY a complete synthesizable Verilog module inside a single verilog code fence.')",
            "            rejected_history = rejected_history[-3:]",
            "            rejected_notes = ''.join(rejected_history)",
            "            continue",
            "        runtime.record_rtl(local_candidate_rtl)",
            "        local_candidate_sim = runtime.simulator.run(local_candidate_rtl, tb, timeout_sec=60)",
            "        sim_compile_err = bool(sim.error_msg and 'compile failed' in sim.error_msg)",
            "        cand_err_low = (local_candidate_sim.error_msg or '').lower()",
            "        cand_compile_err = bool(local_candidate_sim.error_msg and 'compile failed' in local_candidate_sim.error_msg)",
            "        cand_infra_err = ('timeout' in cand_err_low) or ('wrapper crash' in cand_err_low) or ('binary missing' in cand_err_low) or ('not on path' in cand_err_low)",
            "        improved_from_compile = sim_compile_err and (not cand_compile_err) and (not cand_infra_err)",
            "        if (local_candidate_sim.error_msg is None and (sim.error_msg is not None or local_candidate_sim.pass_rate >= sim.pass_rate)) or improved_from_compile:",
            "            rtl = local_candidate_rtl",
            "            sim = local_candidate_sim",
            "            rejected_history = []",
            "            rejected_notes = ''",
            "            if local_candidate_rtl.strip() == prev_rtl.strip():",
            "                unchanged_streak += 1",
            "                if unchanged_streak >= 2:",
            "                    break",
            "                rejected_notes = '\\nPrevious repair returned identical RTL unchanged; make a concrete code modification to fix the mismatch.'",
            "            else:",
            "                unchanged_streak = 0",
            "        else:",
            "            unchanged_streak = 0",
            "            runtime.record_rtl(rtl)  # rollback rejected local repair",
            "            rejected_history.append('\\nPrevious repair attempt was rejected (reverted to prior RTL). Rejected error/log:\\n' + ((local_candidate_sim.error_msg or '') + '\\n' + (local_candidate_sim.log or ''))[:600])",
            "            rejected_history = rejected_history[-3:]",
            "            rejected_notes = ''.join(rejected_history)",
        ])

    def tool_repair(indent, name, condition, feedback, recheck, accepted, *, feedback_expr="feedback"):
        if not repair_enabled or refine_rounds == 0:
            return
        body = indent + "    "
        check_name = "synthesis" if name == "synth" else name
        lines.extend([
            f"{indent}if remaining_repairs > 0 and {condition}:",
            f"{body}remaining_repairs -= 1",
            *[f"{body}{line}" for line in feedback],
            f"{body}{name}_candidate_rtl = runtime.designer.refine(rtl, feedback_prefix + {feedback_expr})",
            f"{body}runtime.record_rtl({name}_candidate_rtl)",
            f"{body}{name}_candidate_sim = runtime.simulator.run({name}_candidate_rtl, tb, timeout_sec=60)",
            f"{body}if {name}_candidate_sim.error_msg is None and (sim.error_msg is not None or {name}_candidate_sim.pass_rate >= sim.pass_rate):",
            f"{body}    {recheck}",
            f"{body}    if {accepted}:",
            f"{body}        rtl = {name}_candidate_rtl",
            f"{body}        sim = {name}_candidate_sim",
            f"{body}    else:",
            f"{body}        runtime.record_rtl(rtl)  # rollback rejected {check_name} repair",
            f"{body}else:",
            f"{body}    runtime.record_rtl(rtl)  # rollback rejected {check_name} repair",
        ])

    if not use_localizer:
        simulation_repairs()
    for action in schedule:
        if action == "waveform_localize_refine":
            simulation_repairs()
        elif action == "formal_check":
            if cfa_execute_declared_actions:
                lines.extend([
                    "    props = runtime.sva_writer.from_spec(desc, sig)",
                    "    bmc = runtime.formal.bmc(rtl, '\\n'.join(props), depth=20)",
                ])
                indent = "    "
            else:
                lines.extend([
                    "    if sim.error_msg is None and sim.pass_rate >= 1.0:",
                    "        props = runtime.sva_writer.from_spec(desc, sig)",
                    "        if len(props) > 0:",
                    "            bmc = runtime.formal.bmc(rtl, '\\n'.join(props), depth=20)",
                ])
                indent = "            "
            formal_feedback = (
                ["hint = runtime.localizer.from_cex(bmc.counterexamples[0], rtl)",
                 "feedback = hint.natural_language_hint"]
                if use_localizer else ["feedback = str(bmc.counterexamples[0])"]
            )
            tool_repair(indent, "formal", "(not bmc.proven) and len(bmc.counterexamples) > 0",
                        formal_feedback,
                        "recheck = runtime.formal.bmc(formal_candidate_rtl, '\\n'.join(props), depth=20)",
                        "recheck.proven")
        elif action == "synthesis_check":
            lines.append("    syn = runtime.synthesizer.synth(rtl)")
            tool_repair(
                "    ",
                "synth",
                "(not syn.success) and ('not on PATH' not in (syn.error_msg or '')) and ('timeout' not in (syn.error_msg or '').lower())",
                [],
                "recheck = runtime.synthesizer.synth(synth_candidate_rtl)",
                "recheck.success",
                feedback_expr="syn.log",
            )
    lines.append("    return rtl")
    return "\n".join(lines) + "\n"
