def run(spec, runtime):
    desc = spec.get("description") or ""
    sig = spec.get("module_signature") or ""
    tb = spec.get("testbench")
    contract = (
        "Implement the public top module matching this interface. "
        "Preserve every port name, direction, width, and reset convention.\n"
        + sig
    )
    rtl = runtime.designer.generate(contract + "\n\n" + desc)
    runtime.record_rtl(rtl)
    if tb is not None:
        sim = runtime.simulator.run(rtl, tb, timeout_sec=60)
        if sim.error_msg is not None or sim.pass_rate < 1.0:
            hint = runtime.localizer.from_sim_failure(sim, rtl, tb)
            rtl = runtime.designer.refine(
                rtl,
                contract + "\n\n" + hint.natural_language_hint,
            )
            runtime.record_rtl(rtl)
            runtime.simulator.run(rtl, tb, timeout_sec=60)
    runtime.synthesizer.synth(rtl)
    return rtl
