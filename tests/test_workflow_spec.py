from __future__ import annotations

import pytest

from src.meta_agent.sketch_planner import heuristic_strategy_sketch
from src.meta_agent.workflow_prompting import compile_family_prompt
from src.meta_agent.workflow_spec import (
    WorkflowSpec,
    apply_sea_preflight,
    normalize_workflow_spec,
    render_workflow,
    workflow_spec_from_sketch,
    validate_workflow_spec,
    validate_workflow_spec_input,
)
from src.workflow_runtime.sandbox import dry_run_with_mock, static_check


def _spec(desc: str, difficulty: str = "Hard") -> dict:
    return {
        "task_id": "x",
        "description": desc,
        "module_signature": "module top(input clk, input rst, output out);",
        "testbench": None,
        "reference_rtl": None,
        "metadata": {"difficulty": difficulty},
    }


def test_workflow_spec_protocol_uses_protocol_evidence_and_tools() -> None:
    sketch = heuristic_strategy_sketch(_spec("APB slave with valid ready handshake and hold rules"))
    spec = workflow_spec_from_sketch(sketch)
    assert spec.family == "protocol_transaction"
    assert "formal_check" in spec.tool_schedule
    assert "waveform_localize_refine" in spec.tool_schedule
    assert any("handshake" in x for x in spec.evidence_schema)


def test_workflow_validator_rejects_undeclared_role_and_resource_overrun() -> None:
    sketch = heuristic_strategy_sketch(_spec("clocked counter"))
    spec = workflow_spec_from_sketch(sketch)
    spec.agent_roles.append("oracle_reader")
    spec.repair_policy["max_refine_rounds"] = sketch.strategy.max_refine_rounds + 1
    with pytest.raises(ValueError, match="unknown agent roles"):
        validate_workflow_spec(spec, sketch)


def test_raw_workflow_validator_rejects_unknown_or_missing_fields() -> None:
    sketch = heuristic_strategy_sketch(_spec("clocked counter"))
    raw = workflow_spec_from_sketch(sketch).to_dict()
    raw["private_oracle"] = True
    with pytest.raises(ValueError, match="unknown WorkflowSpec fields"):
        validate_workflow_spec_input(raw, sketch)
    del raw["private_oracle"]
    del raw["evidence_schema"]
    with pytest.raises(ValueError, match="missing WorkflowSpec fields"):
        validate_workflow_spec_input(raw, sketch)


def test_paper_workflow_limits_must_match_sketch() -> None:
    sketch = heuristic_strategy_sketch(_spec("clocked counter"))
    raw = workflow_spec_from_sketch(sketch).to_dict()
    validate_workflow_spec_input(raw, sketch, require_limits=True)
    raw["limits"]["num_candidates"] += 1
    with pytest.raises(ValueError, match="WorkflowSpec limits"):
        validate_workflow_spec_input(raw, sketch, require_limits=True)
    del raw["limits"]
    validate_workflow_spec_input(raw, sketch)
    with pytest.raises(ValueError, match="missing WorkflowSpec fields"):
        validate_workflow_spec_input(raw, sketch, require_limits=True)


def test_family_prompt_is_specific_to_storage() -> None:
    sketch = heuristic_strategy_sketch(_spec("FIFO memory with read write pointers and full empty flags"))
    text = compile_family_prompt(sketch)
    assert "storage_pointer" in text
    assert "read/write latency" in text
    assert "pointer" in text
    assert "Interface contract" in text


def test_family_prompt_includes_runtime_task_rules_from_evidence_state() -> None:
    sketch = heuristic_strategy_sketch(_spec("clocked arithmetic block with start done timing"))
    evidence = {
        "task_rules": [
            "Latch public inputs when an operation starts.",
            "Keep done as a one-cycle completion pulse.",
        ],
        "task_rule_sources": ["official_tb", "reference_rtl"],
    }

    text = compile_family_prompt(sketch, evidence_state=evidence)

    assert "Runtime task-specific rules" in text
    assert "Latch public inputs when an operation starts." in text
    assert "Keep done as a one-cycle completion pulse." in text
    assert "official_tb" in text


def test_family_prompt_adds_fp_scaffold_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", "1")
    sketch = heuristic_strategy_sketch(_spec("FP16 floating point multiplier with exponent mantissa overflow underflow NaN Inf"))

    text = compile_family_prompt(sketch)

    assert "Constrained family scaffold" in text
    assert "unpack" in text
    assert "special-case guard" in text
    assert "pack" in text
    assert "Do not add unrequested IEEE-754 behavior" in text


def test_family_prompt_adds_open_drain_protocol_scaffold_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", "1")
    sketch = heuristic_strategy_sketch(_spec("I2C open-drain master transaction with start ack data stop sda_oe scl_oe"))

    text = compile_family_prompt(sketch)

    assert "Constrained family scaffold" in text
    assert "IDLE -> START -> SEND_ADDR -> ADDR_ACK -> SEND_DATA -> DATA_ACK -> STOP -> DONE" in text
    assert "open-drain" in text
    assert "ack sampling" in text


def test_family_prompt_adds_reset_safe_mealy_fsm_scaffold_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", "1")
    sketch = heuristic_strategy_sketch(_spec("one-hot Mealy finite-state machine with asynchronous active-high reset"))

    text = compile_family_prompt(sketch)

    assert "Constrained family scaffold: reset-safe Mealy FSM" in text
    assert "initialize the state register to the reset state" in text
    assert "default invalid-state recovery" in text


def test_family_scaffold_can_be_disabled(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", raising=False)
    sketch = heuristic_strategy_sketch(_spec("FP16 floating point multiplier with exponent mantissa overflow underflow"))

    text = compile_family_prompt(sketch)

    assert "Constrained family scaffold" not in text


def test_renderer_designer_prompt_includes_enabled_scaffold(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", "1")
    sketch = heuristic_strategy_sketch(_spec("FP16 floating point multiplier with exponent mantissa overflow underflow NaN Inf"))
    spec = workflow_spec_from_sketch(sketch)

    code = render_workflow(spec, sketch)

    static_check(code)
    assert "Constrained family scaffold" in code
    assert "special-case guard" in code


def test_renderer_always_binds_semantic_risk_tags_into_designer_plan(monkeypatch) -> None:
    monkeypatch.delenv("RTLSTRATEGIST_CONSTRAINED_FAMILY_SCAFFOLD", raising=False)
    sketch = heuristic_strategy_sketch(_spec("finite state machine with reset and transitions"))
    data = sketch.to_dict()
    data["task_profile"]["risk_tags"] = [
        "state_transition_error",
        "reset_polarity",
    ]

    code = render_workflow(workflow_spec_from_sketch(data), data)

    assert "Semantic risk focus: state_transition_error, reset_polarity." in code


def test_renderer_outputs_static_safe_workflow_for_fsm() -> None:
    sketch = heuristic_strategy_sketch(_spec("finite state machine with reset and transitions"))
    spec = workflow_spec_from_sketch(sketch)
    code = render_workflow(spec, sketch)
    static_check(code)
    assert dry_run_with_mock(code) is None
    assert "runtime.decomposer.decompose" in code
    assert "runtime.planner.decompose" not in code
    assert "runtime.sva_writer.from_spec" in code
    assert "runtime.localizer.from_sim_failure" in code


def test_renderer_outputs_minimal_workflow_for_boolean() -> None:
    sketch = heuristic_strategy_sketch(_spec("2 to 1 mux truth table", difficulty="Easy"))
    spec = workflow_spec_from_sketch(sketch)
    code = render_workflow(spec, sketch)
    static_check(code)
    assert dry_run_with_mock(code) is None
    assert "runtime.planner.decompose" not in code
    assert "runtime.formal.bmc" not in code


def test_sea_preflight_adds_missing_protocol_evidence() -> None:
    sketch = heuristic_strategy_sketch(_spec("valid ready protocol with request ack timing"))
    spec = WorkflowSpec(
        family="protocol_transaction",
        agent_roles=["designer", "simulator"],
        tool_schedule=["interface_contract", "design", "simulation"],
        evidence_schema=["interface contract"],
        repair_policy={"max_refine_rounds": 1},
    )

    fixed = apply_sea_preflight(spec, sketch)

    assert "formal_check" in fixed.tool_schedule
    assert "sva_writer" in fixed.agent_roles
    assert any("SEA preflight" in item for item in fixed.evidence_schema)


def test_tool_toggles_bind_rendered_actions_even_when_utility_is_high() -> None:
    sketch = heuristic_strategy_sketch(_spec("valid ready protocol with state and timing risks"))
    base = sketch.to_dict()
    base["verification_utility"].update({
        "synthesis": 1.0,
        "formal": 1.0,
        "localization": 1.0,
        "decomposition": 1.0,
    })
    for field in ("use_synthesis", "use_formal", "use_localizer", "use_planner"):
        base["strategy"][field] = False

    disabled = render_workflow(workflow_spec_from_sketch(base), base)

    assert "runtime.synthesizer.synth" not in disabled
    assert "runtime.formal.bmc" not in disabled
    assert "runtime.localizer.from_sim_failure" not in disabled
    assert "runtime.decomposer.decompose" not in disabled

    markers = {
        "use_synthesis": "runtime.synthesizer.synth",
        "use_formal": "runtime.formal.bmc",
        "use_localizer": "runtime.localizer.from_sim_failure",
        "use_planner": "runtime.decomposer.decompose",
    }
    for field, marker in markers.items():
        candidate = {**base, "strategy": {**base["strategy"], field: True}}
        code = render_workflow(workflow_spec_from_sketch(candidate), candidate)
        assert marker in code


def test_normalizer_prevents_realizer_from_overriding_strategy_actions_and_refine_budget() -> None:
    sketch = heuristic_strategy_sketch(_spec("protocol state machine"))
    data = sketch.to_dict()
    data["strategy"].update({
        "use_planner": True,
        "use_formal": False,
        "use_synthesis": False,
        "max_refine_rounds": 1,
    })

    normalized = normalize_workflow_spec({
        "family": data["workflow_family"],
        "tool_schedule": [
            "interface_contract",
            "design",
            "simulation",
            "formal_check",
            "synthesis_check",
        ],
        "repair_policy": {"max_refine_rounds": 6},
    }, data)

    assert "decomposition" in normalized.tool_schedule
    assert "formal_check" not in normalized.tool_schedule
    assert "synthesis_check" not in normalized.tool_schedule
    assert normalized.repair_policy["max_refine_rounds"] == 1


def test_renderer_can_disable_high_cost_tools(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_DISABLE_TOOLS", "decomposition,localizer,formal,synth")
    sketch = heuristic_strategy_sketch(_spec("valid ready protocol with request ack timing"))
    spec = workflow_spec_from_sketch(sketch)

    code = render_workflow(spec, sketch)

    assert "runtime.decomposer.decompose" not in code
    assert "runtime.localizer.from_sim_failure" not in code
    assert "runtime.formal.bmc" not in code
    assert "runtime.synthesizer.synth" not in code


def test_renderer_no_repair_keeps_checks_but_removes_all_refine_calls(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_WORKFLOW_REPAIR_MODE", "none")
    sketch = heuristic_strategy_sketch(_spec(
        "valid ready protocol FSM with request ack timing and synthesis checks"
    ))
    spec = workflow_spec_from_sketch(sketch)

    code = render_workflow(spec, sketch)

    static_check(code)
    assert "runtime.simulator.run" in code
    assert "runtime.formal.bmc" in code
    assert "runtime.synthesizer.synth" in code
    assert "runtime.designer.refine" not in code


def test_cfa_renderer_always_executes_declared_formal_action(monkeypatch) -> None:
    monkeypatch.setenv("RTLSTRATEGIST_CFA_EXECUTE_DECLARED_ACTIONS", "1")
    sketch = heuristic_strategy_sketch(_spec(
        "valid ready protocol FSM with request ack timing"
    )).to_dict()
    sketch["strategy"]["use_formal"] = True

    code = render_workflow(workflow_spec_from_sketch(sketch), sketch)

    static_check(code)
    assert "    props = runtime.sva_writer.from_spec(desc, sig)" in code
    assert "    bmc = runtime.formal.bmc(rtl, '\\n'.join(props), depth=20)" in code
    assert "    if sim.error_msg is None and sim.pass_rate >= 1.0:\n        props" not in code
    assert "if len(props) > 0" not in code


def test_renderer_threads_exact_interface_contract_through_generation_and_refine() -> None:
    sketch = heuristic_strategy_sketch(_spec("finite state machine with reset and transitions"))
    spec = workflow_spec_from_sketch(sketch)

    code = render_workflow(spec, sketch)

    static_check(code)
    assert "interface_contract = (" in code
    assert "Copy the TopModule/module header exactly" in code
    assert "Do NOT emit the public top module here" in code
    assert "feedback_prefix = interface_contract + " in code
    assert "Functional specification:" in code
    assert "Declared WorkflowSpec contract:" in code
    assert "feedback = feedback_prefix + feedback" in code
    assert "feedback_prefix + syn.log" in code


def test_renderer_threads_runtime_task_rules_through_generation_and_refine() -> None:
    sketch = heuristic_strategy_sketch(_spec("finite state machine with reset and transitions"))
    spec = workflow_spec_from_sketch(sketch)
    spec.repair_policy["task_rules"] = [
        "During active transactions, hold sampled inputs stable internally.",
        "Pulse completion outputs for exactly one cycle.",
    ]

    code = render_workflow(spec, sketch)

    static_check(code)
    assert "task_rules_text =" in code
    assert "During active transactions" in code
    assert "prompt = interface_contract" in code
    assert "feedback_prefix = feedback_prefix + task_rules_text + '\\n\\n'" in code
    assert "feedback = feedback_prefix + feedback" in code


def test_renderer_rechecks_and_rolls_back_every_feedback_guided_edit() -> None:
    sketch = heuristic_strategy_sketch(_spec(
        "valid ready protocol FSM with request ack timing and synthesis checks"
    )).to_dict()
    sketch["strategy"].update({
        "use_formal": True,
        "use_synthesis": True,
        "use_localizer": True,
        "max_refine_rounds": 2,
    })

    code = render_workflow(workflow_spec_from_sketch(sketch), sketch)

    static_check(code)
    assert "local_candidate_rtl = runtime.designer.refine" in code
    assert "local_candidate_sim = runtime.simulator.run" in code
    assert "local_candidate_sim.pass_rate >= sim.pass_rate" in code
    assert "runtime.record_rtl(rtl)  # rollback rejected local repair" in code
    assert "formal_candidate_rtl = runtime.designer.refine" in code
    assert "formal_candidate_sim = runtime.simulator.run" in code
    assert "runtime.record_rtl(rtl)  # rollback rejected formal repair" in code
    assert "synth_candidate_rtl = runtime.designer.refine" in code
    assert "synth_candidate_sim = runtime.simulator.run" in code
    assert "runtime.record_rtl(rtl)  # rollback rejected synthesis repair" in code


def test_rendered_repair_loop_uses_all_rounds_keeps_localizer_log_and_compilable_rtl() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    sketch = heuristic_strategy_sketch(_spec("clocked state machine with reset")).to_dict()
    sketch["strategy"].update({
        "use_planner": False,
        "use_localizer": True,
        "use_formal": False,
        "use_synthesis": False,
        "max_refine_rounds": 2,
    })
    spec = workflow_spec_from_sketch(sketch, typed_evidence=True)
    code = render_workflow(spec, sketch)
    static_check(code)
    assert dry_run_with_mock(code) is None

    ns = {}
    exec(code, ns)
    refine_calls = []

    def fake_refine(rtl, fb):
        refine_calls.append(fb)
        if len(refine_calls) == 1:
            return "module rtl_bad_edit; endmodule"
        return "module rtl_fixed; endmodule"

    runtime = SimpleNamespace(
        record_rtl=Mock(),
        localizer=SimpleNamespace(from_sim_failure=Mock(return_value=SimpleNamespace(natural_language_hint="check edge"))),
        designer=SimpleNamespace(generate=Mock(return_value="module rtl_init; endmodule"), refine=fake_refine),
        simulator=SimpleNamespace(run=Mock(side_effect=[
            SimpleNamespace(error_msg=None, pass_rate=0.5, log="PublicTB public sample=1 expected=1 actual=0"),
            SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="syntax error"),
            SimpleNamespace(error_msg=None, pass_rate=1.0, log="Mismatches: 0 in 10 samples"),
        ])),
    )
    out = ns["run"]({"description": "d", "module_signature": "s", "testbench": "tb"}, runtime)
    assert out == "module rtl_fixed; endmodule"
    assert len(refine_calls) == 2
    assert "PublicTB public sample=1" in refine_calls[0]
    assert "Previous repair attempt was rejected" in refine_calls[1]


def test_rendered_repair_loop_does_not_rollback_compiling_rtl_to_uncompilable_prose() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    sketch = heuristic_strategy_sketch(_spec("counter with enable")).to_dict()
    sketch["strategy"].update({"use_planner": False, "use_localizer": False, "use_formal": False, "use_synthesis": False, "max_refine_rounds": 1})
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    ns = {}
    exec(code, ns)
    runtime = SimpleNamespace(
        record_rtl=Mock(),
        designer=SimpleNamespace(generate=Mock(return_value="unfinished prose"), refine=Mock(return_value="module TopModule; endmodule")),
        simulator=SimpleNamespace(run=Mock(side_effect=[
            SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="%Error"),
            SimpleNamespace(error_msg="verilator sim returncode=-11", pass_rate=0.0, log="segfault"),
        ])),
    )
    out = ns["run"]({"description": "d", "module_signature": "s", "testbench": "tb"}, runtime)
    assert out == "module TopModule; endmodule"


def test_decomposition_uses_merge_rtl_parts() -> None:
    sketch = heuristic_strategy_sketch(_spec("multi module uart transmitter")).to_dict()
    sketch["strategy"]["use_planner"] = True
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    static_check(code)
    assert dry_run_with_mock(code) is None
    assert "runtime.merge_rtl_parts(parts)" in code


def test_decomposition_separates_contracts_passes_real_headers_and_caps_submodules() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.workflow_runtime.sandbox import load_workflow

    sketch = heuristic_strategy_sketch(_spec("multi module uart transmitter")).to_dict()
    sketch["strategy"]["use_planner"] = True
    sketch["strategy"]["use_localizer"] = False
    sketch["strategy"]["use_formal"] = False
    sketch["strategy"]["use_synthesis"] = False
    sketch["strategy"]["max_refine_rounds"] = 0
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    static_check(code)
    assert dry_run_with_mock(code) is None

    fn = load_workflow(code)
    submodules = [
        SimpleNamespace(name=f"sub_{i}", description=f"desc {i}", inputs=["clk", "a"], outputs=["y"])
        for i in range(5)
    ]
    decomp_mock = Mock(return_value=SimpleNamespace(submodules=submodules, integration_strategy="wire sub_0 -> sub_1 -> sub_2"))
    gen_prompts = []

    def fake_generate(prompt_text):
        gen_prompts.append(prompt_text)
        idx = len(gen_prompts)
        if idx == 1:
            return (
                "module sub_0 #(\n  parameter W = 8\n) (\n"
                "  input clk,\n  input [W-1:0] din,\n  output [W-1:0] dout\n);\n"
                "  assign dout = din;\nendmodule"
            )
        if idx == 2:
            return "module sub_1(input a, output b); assign b = a; endmodule"
        if idx == 3:
            return "module sub_2(input x, output z); assign z = ~x; endmodule"
        return "module top(input clk, input rst, output out); assign out = 1'b0; endmodule"

    merged_calls = []

    def fake_merge(parts):
        merged_calls.append(list(parts))
        return "\n\n".join(parts)

    sim_mock = Mock(return_value=SimpleNamespace(error_msg=None, pass_rate=1.0, log="Mismatches: 0 in 1 samples"))
    rt = SimpleNamespace(
        decomposer=SimpleNamespace(decompose=decomp_mock),
        designer=SimpleNamespace(generate=fake_generate, refine=Mock()),
        simulator=SimpleNamespace(run=sim_mock),
        record_rtl=Mock(),
        merge_rtl_parts=fake_merge,
    )
    out = fn(_spec("uart"), rt)
    # _spec has testbench=None, run with testbench too
    assert decomp_mock.call_args.kwargs.get("max_submodules") == 3
    assert len(gen_prompts) == 4  # 3 capped submodules + 1 top
    for sp in gen_prompts[:3]:
        assert "Do NOT emit the public top module here" in sp
        assert "Official interface contract." not in sp
        assert "module top(" not in sp
    top_p = gen_prompts[3]
    assert "Official interface contract." in top_p
    assert "module sub_0 #(" in top_p
    assert "input [W-1:0] din" in top_p
    assert "module sub_1(input a, output b);" in top_p
    assert "module sub_2(input x, output z);" in top_p
    assert "sub_3" not in top_p
    assert len(merged_calls) == 1 and len(merged_calls[0]) == 4
    assert "module top(" in out


def test_decomposition_falls_back_gracefully_on_missing_submodule_or_decomposer_error() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.workflow_runtime.sandbox import load_workflow

    sketch = heuristic_strategy_sketch(_spec("multi module fp16 adder")).to_dict()
    sketch["strategy"].update({
        "use_planner": True,
        "use_localizer": False,
        "use_formal": False,
        "use_synthesis": False,
        "max_refine_rounds": 0,
    })
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    fn = load_workflow(code)
    spec_with_tb = {**_spec("fp16"), "testbench": "module tb; endmodule"}

    # Case 1: second submodule returns prose/truncated RTL without endmodule -> fallback to single module + sim
    submodules = [
        SimpleNamespace(name="sub_0", description="d0", inputs=["a"], outputs=["x"]),
        SimpleNamespace(name="sub_1", description="d1", inputs=["x"], outputs=["y"]),
    ]
    prompts_a = []

    def gen_missing_sub(p):
        prompts_a.append(p)
        if len(prompts_a) == 1:
            return "module sub_0(input a, output x); assign x = a; endmodule"
        if len(prompts_a) == 2:
            return "Let us think about sub_1...\nmodule sub_1(input x"  # truncated without endmodule
        return "module top(input clk, input rst, output out); assign out = 1'b1; endmodule"

    sim_a = Mock(return_value=SimpleNamespace(error_msg=None, pass_rate=1.0, log="Mismatches: 0 in 1 samples"))
    rt_a = SimpleNamespace(
        decomposer=SimpleNamespace(decompose=Mock(return_value=SimpleNamespace(submodules=submodules, integration_strategy="chain"))),
        designer=SimpleNamespace(generate=gen_missing_sub, refine=Mock()),
        simulator=SimpleNamespace(run=sim_a),
        record_rtl=Mock(),
        merge_rtl_parts=Mock(),
    )
    out_a = fn(spec_with_tb, rt_a)
    assert "module top(" in out_a
    assert sim_a.call_count == 1
    assert rt_a.merge_rtl_parts.call_count == 0
    assert "Official interface contract." in prompts_a[-1]

    # Case 2: decomposer raises -> fallback to single module + sim
    sim_b = Mock(return_value=SimpleNamespace(error_msg=None, pass_rate=1.0, log="Mismatches: 0 in 1 samples"))
    gen_b = Mock(return_value="module top(input clk, input rst, output out); assign out = 1'b0; endmodule")
    rt_b = SimpleNamespace(
        decomposer=SimpleNamespace(decompose=Mock(side_effect=RuntimeError("decomposer timeout"))),
        designer=SimpleNamespace(generate=gen_b, refine=Mock()),
        simulator=SimpleNamespace(run=sim_b),
        record_rtl=Mock(),
        merge_rtl_parts=Mock(),
    )
    out_b = fn(spec_with_tb, rt_b)
    assert "module top(" in out_b
    assert gen_b.call_count == 1
    assert sim_b.call_count == 1


def test_rendered_prompt_avoids_duplicate_signature_and_m2_m7_repair_guards() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    from src.workflow_runtime.sandbox import load_workflow

    sketch = heuristic_strategy_sketch(_spec("counter with reset and wrap")).to_dict()
    sketch["strategy"].update({
        "use_planner": False,
        "use_localizer": False,
        "use_formal": False,
        "use_synthesis": False,
        "max_refine_rounds": 6,
    })
    code = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    static_check(code)

    # M2(a): module_signature appears in interface_contract without trailing "+ sig +" duplication
    assert "prompt = interface_contract + '\\n\\n' + desc + '\\n\\n' + family_plan" in code

    fn = load_workflow(code)
    spec = {**_spec("counter"), "testbench": "module tb; endmodule"}

    # M7 + M2(b) + M2(c): empty RTL skips simulator, rejected history keeps last 3, unchanged breaks on 2nd
    refine_feedbacks = []
    refine_seq = [
        "   ",  # M7: empty/truncated -> skip sim
        "module bad1; endmodule",  # rejected #1
        "module bad2; endmodule",  # rejected #2
        "module bad3; endmodule",  # rejected #3
        "module bad4; endmodule",  # rejected #4 -> trims bad1 from history (keeps last 3)
        "module bad5; endmodule",  # rejected #5 -> sees bad2, bad3, bad4
    ]

    def fake_refine(_rtl, fb):
        refine_feedbacks.append(fb)
        return refine_seq.pop(0)

    sim_mock = Mock(side_effect=[
        SimpleNamespace(error_msg=None, pass_rate=0.5, log="PublicTB public sample=1"),
        SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="err_bad1"),
        SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="err_bad2"),
        SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="err_bad3"),
        SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="err_bad4"),
        SimpleNamespace(error_msg="verilator compile failed", pass_rate=0.0, log="err_bad5"),
    ])
    rt = SimpleNamespace(
        record_rtl=Mock(),
        designer=SimpleNamespace(generate=Mock(return_value="module top; endmodule"), refine=fake_refine),
        simulator=SimpleNamespace(run=sim_mock),
    )
    out = fn(spec, rt)
    assert out == "module top; endmodule"
    # Initial sim (1) + 5 non-empty refine sims = 6 total (empty refine skipped sim)
    assert sim_mock.call_count == 6
    assert "empty/truncated RTL" in refine_feedbacks[1]
    assert "err_bad1" in refine_feedbacks[2]
    assert "empty/truncated RTL" not in refine_feedbacks[5]
    assert "err_bad1" not in refine_feedbacks[5]
    assert "err_bad2" in refine_feedbacks[5] and "err_bad4" in refine_feedbacks[5]
    # Test unchanged_streak: 1st unchanged warns and continues, 2nd unchanged breaks early
    sketch["strategy"]["max_refine_rounds"] = 4
    code2 = render_workflow(workflow_spec_from_sketch(sketch, typed_evidence=True), sketch)
    fn2 = load_workflow(code2)
    fb_unchanged = []

    def refine_unchanged(_rtl, fb):
        fb_unchanged.append(fb)
        return "module top; endmodule"

    sim2 = Mock(return_value=SimpleNamespace(error_msg=None, pass_rate=0.4, log="mismatch"))
    rt2 = SimpleNamespace(
        record_rtl=Mock(),
        designer=SimpleNamespace(generate=Mock(return_value="module top; endmodule"), refine=refine_unchanged),
        simulator=SimpleNamespace(run=sim2),
    )
    fn2(spec, rt2)
    assert len(fb_unchanged) == 2
    assert "returned identical RTL unchanged" in fb_unchanged[1]
