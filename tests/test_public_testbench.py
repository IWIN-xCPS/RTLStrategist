from pathlib import Path
import shutil
import tempfile
import unittest

from src.eval.public_testbench import PublishedTestbench


REFERENCE = "module RefModule(input [7:0] a, output [7:0] y); assign y = a + 1; endmodule\n"
CANDIDATE = REFERENCE.replace("RefModule", "TopModule")
TESTBENCH = """module tb;
  reg [7:0] a;
  wire [7:0] y_ref, y_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.a(a), .y(y_ref));
  TopModule dut1(.a(a), .y(y_dut));
  wire tb_match = y_ref === y_dut;
  initial begin
    stats1.clocks = 1;
    a = 0;
    #1;
    if (!tb_match) begin
      n_errors += 1;
    end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""


class PublicTestbenchTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.spec = {
            "task_id": "public_incrementer",
            "description": "Implement an 8-bit combinational incrementer.",
            "testbench": TESTBENCH,
            "reference_rtl": REFERENCE,
        }
        # The release has some CRLF sources. The imported dataset normalizes line endings.
        (self.root / "public_incrementer_test.sv").write_bytes(TESTBENCH.replace("\n", "\r\n").encode())
        (self.root / "public_incrementer_ref.sv").write_bytes(REFERENCE.replace("\n", "\r\n").encode())

    def test_published_pair_and_augmented_contract(self):
        public = PublishedTestbench(self.spec, self.root)
        self.assertEqual([(p.name, p.direction, p.width) for p in public.contract.ports],
                         [("a", "input", 8), ("y", "output", 8)])
        self.assertIn('Mismatches: %0d in %0d samples', public.augmented)
        self.assertIn("rtlstrategist_pubtb_first(stats1.clocks);", public.augmented)
        self.assertNotIn("module RefModule", public.augmented)
        with self.assertRaisesRegex(ValueError, "differs from the published"):
            PublishedTestbench({**self.spec, "testbench": TESTBENCH + "\n"}, self.root)

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_directed_probe_disabled_and_only_runs_native_public_tb(self):
        public = PublishedTestbench(self.spec, self.root)
        self.assertFalse(public._probe_allowed)
        receipt = public.receipt()
        self.assertEqual(receipt["schema"], "rtlstrategist.public_testbench")
        self.assertIsNone(receipt["directed_probe_sha256"])
        # On CRLF source files, raw byte hash preserves on-disk CRLF while normalized hash matches LF spec.
        self.assertNotEqual(receipt["published_testbench_raw_sha256"], receipt["published_testbench_sha256"])
        self.assertNotEqual(receipt["published_reference_raw_sha256"], receipt["published_reference_sha256"])

        mutant = CANDIDATE.replace("a + 1", "a == 8'h04 ? 8'h00 : a + 1")
        before, details = public.simulate(mutant, simulator="iverilog", timeout_sec=20)
        self.assertEqual(details["native"], {"samples": 1, "mismatches": 0})
        self.assertIsNone(details["directed_probe"])
        self.assertIsNone(details["directed_probe_sha256"])
        self.assertEqual(before.pass_rate, 1.0)
        after, rerun = public.simulate(CANDIDATE, simulator="iverilog", timeout_sec=20)
        self.assertEqual(after.pass_rate, 1.0)
        self.assertIsNone(rerun["directed_probe_sha256"])

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_native_feedback_points_to_value_at_the_sample(self):
        public = PublishedTestbench(self.spec, self.root)
        result, details = public.simulate(CANDIDATE.replace("a + 1", "a"), simulator="iverilog", timeout_sec=20)
        self.assertEqual(details["native"], {"samples": 1, "mismatches": 1})
        self.assertIn("port=y expected=1 actual=0 a=0", result.failed_tests[0])

    def test_first_mismatch_task_caps_at_three_samples_and_surfaces_per_output_hints(self):
        from src.eval.public_testbench import _compile_feedback, _summarize
        from src.workers.simulator import SimResult

        public = PublishedTestbench(self.spec, self.root)
        self.assertIn("rtlstrategist_pubtb_count < 3", public.augmented)
        sim = SimResult(
            0.5,
            log=(
                "PublicTB public sample=1 time=5 port=y expected=1 actual=0 a=0\n"
                "PublicTB public sample=2 time=15 port=y expected=2 actual=1 a=1\n"
                "Hint: Output 'y' has 2 mismatches. First mismatch occurred at time 5.\n"
                "Mismatches: 2 in 4 samples\n"
            ),
        )
        summarized, counts = _summarize(sim, prefix_lines=10)
        self.assertEqual(counts, {"samples": 4, "mismatches": 2})
        self.assertIn("Hint: Output 'y' has 2 mismatches.", summarized.log)
        self.assertEqual(sum("PublicTB public sample=" in s for s in summarized.failed_tests), 2)

        moddup = SimResult(0.0, error_msg="verilator compile failed", log="%Error-MODDUP: Duplicate declaration of module 'sub'\n")
        self.assertTrue(any("MODDUP" in line for line in _compile_feedback(moddup, prefix_lines=5)))

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_native_testbench_records_rolling_pubtb_trace_window(self):
        seq_ref = "module RefModule(input clk, input d, output reg q); always @(posedge clk) q <= d; endmodule\n"
        seq_bug = "module TopModule(input clk, input d, output reg q); always @(posedge clk) q <= ~d; endmodule\n"
        seq_tb = """module tb;
  reg clk = 0;
  reg d = 0;
  wire q_ref, q_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.clk(clk), .d(d), .q(q_ref));
  TopModule dut1(.clk(clk), .d(d), .q(q_dut));
  wire tb_match = q_ref === q_dut;
  always #5 clk = ~clk;
  initial begin
    stats1.clocks = 0;
    d = 1'b1; @(posedge clk); #1; stats1.clocks++; if (!tb_match) begin n_errors++; end
    d = 1'b0; @(posedge clk); #1; stats1.clocks++; if (!tb_match) begin n_errors++; end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "seq_test.sv").write_text(seq_tb)
            (root / "seq_ref.sv").write_text(seq_ref)
            public = PublishedTestbench({
                "task_id": "seq",
                "description": "Sequential DFF",
                "testbench": seq_tb,
                "reference_rtl": seq_ref,
            }, root)
            res, _ = public.simulate(seq_bug, simulator="iverilog", timeout_sec=20)
            self.assertIn("PublicTB public sample=", res.failed_tests[0])
            self.assertTrue(any(line.startswith("PublicTB trace sample=") for line in res.failed_tests))

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_zero_input_native_testbench_compiles_with_pubtb_trace(self):
        ref = "module RefModule(output zero); assign zero = 1'b0; endmodule\n"
        cand = "module TopModule(output zero); assign zero = 1'b0; endmodule\n"
        tb = """module tb;
  wire zero_ref, zero_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.zero(zero_ref));
  TopModule dut1(.zero(zero_dut));
  wire tb_match = zero_ref === zero_dut;
  initial begin
    stats1.clocks = 1;
    #1;
    if (!tb_match) begin n_errors++; end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "zero_test.sv").write_text(tb)
            (root / "zero_ref.sv").write_text(ref)
            public = PublishedTestbench({
                "task_id": "zero",
                "description": "Output zero",
                "testbench": tb,
                "reference_rtl": ref,
            }, root)
            res, _ = public.simulate(cand, simulator="iverilog", timeout_sec=20)
            self.assertEqual(res.pass_rate, 1.0)
            self.assertIsNone(res.error_msg)

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_small_comb_kmap_stays_capped_at_three_samples_without_dedupe(self):
        kmap_ref = """module RefModule(input [3:0] x, output reg f);
  always @(*) begin
    if (x == 4'h0) f = 1'bx;
    else f = 1'b1;
  end
endmodule
"""
        kmap_bug = "module TopModule(input [3:0] x, output f); assign f = 1'b0; endmodule\n"
        kmap_tb = """module tb;
  reg clk = 0;
  reg [3:0] x = 0;
  wire f_ref, f_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.x(x), .f(f_ref));
  TopModule dut1(.x(x), .f(f_dut));
  wire tb_match = ( { f_ref } === ( { f_ref } ^ { f_dut } ^ { f_ref } ) );
  always #5 clk = ~clk;
  integer idx;
  initial begin
    stats1.clocks = 0;
    for (idx = 0; idx < 32; idx = idx + 1) begin
      x = idx % 16;
      @(posedge clk);
      #1;
      stats1.clocks++;
      if (!tb_match) begin
        n_errors++;
      end
    end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "kmap_test.sv").write_text(kmap_tb)
            (root / "kmap_ref.sv").write_text(kmap_ref)
            public = PublishedTestbench({
                "task_id": "kmap",
                "description": "4-input Karnaugh map; d is don't-care.",
                "testbench": kmap_tb,
                "reference_rtl": kmap_ref,
            }, root)
            self.assertFalse(public._probe_allowed)
            self.assertFalse(public._small_comb_diag)
            self.assertIn("rtlstrategist_pubtb_count < 3", public.augmented)
            self.assertNotIn("rtlstrategist_pubtb_seen", public.augmented)
            res, _ = public.simulate(kmap_bug, simulator="iverilog", timeout_sec=20)
            pubtb_rows = [s for s in res.failed_tests if s.startswith("PublicTB public ")]
            # Enforce a uniform 3-mismatch diagnostic window without 16-input dedupe expansion.
            self.assertEqual(len(pubtb_rows), 3)
            xs = {row.split("x=")[-1] for row in pubtb_rows}
            self.assertEqual(xs, {"1", "2", "3"})
            self.assertFalse(any(s.startswith("PublicTB initial sample=1 mismatch") for s in res.failed_tests))

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_small_comb_summarize_caps_at_16_unique_inputs(self):
        from src.eval.public_testbench import _summarize
        from src.workers.simulator import SimResult

        lines = []
        for i in range(20):
            # Repeat input=0 twice, then 19 distinct inputs
            val = 0 if i < 2 else i - 1
            lines.append(f"PublicTB public sample={i + 1} time={(i + 1) * 5} port=f expected=1 actual=0 x={val:x}")
        lines.append("Mismatches: 20 in 32 samples")
        sim = SimResult(0.375, log="\n".join(lines))
        summarized, counts = _summarize(sim, prefix_lines=10, max_public_inputs=16)
        self.assertEqual(counts, {"samples": 32, "mismatches": 20})
        pubtb_rows = [s for s in summarized.failed_tests if s.startswith("PublicTB public ")]
        self.assertEqual(len(pubtb_rows), 16)
        self.assertEqual(len({r.split("x=")[-1] for r in pubtb_rows}), 16)

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_sample1_reset_mismatch_emits_neighboring_trace_and_initial_hint(self):
        rst_ref = """module RefModule(input clk, input arst, output reg srst);
  always @(posedge clk or posedge arst) begin
    if (arst) srst <= 1'b1;
    else srst <= 1'b0;
  end
endmodule
"""
        rst_bug = """module TopModule(input clk, input arst, output reg srst = 1'b0);
  always @(posedge clk) begin
    if (arst) srst <= 1'b1;
    else srst <= 1'b0;
  end
endmodule
"""
        rst_tb = """module tb;
  reg clk = 0;
  reg arst = 0;
  wire srst_ref, srst_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.clk(clk), .arst(arst), .srst(srst_ref));
  TopModule dut1(.clk(clk), .arst(arst), .srst(srst_dut));
  wire tb_match = srst_ref === srst_dut;
  always #5 clk = ~clk;
  always @(posedge clk, negedge clk) begin
    stats1.clocks++;
    if (!tb_match) begin
      n_errors++;
    end
  end
  initial begin
    arst = 1'b1;
    repeat (6) @(posedge clk, negedge clk);
    #1;
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "rst_test.sv").write_text(rst_tb)
            (root / "rst_ref.sv").write_text(rst_ref)
            public = PublishedTestbench({
                "task_id": "rst",
                "description": "Async reset sync release.",
                "testbench": rst_tb,
                "reference_rtl": rst_ref,
            }, root)
            res, _ = public.simulate(rst_bug, simulator="iverilog", timeout_sec=20)
            self.assertIn("PublicTB public sample=1 ", res.failed_tests[0])
            traces = [s for s in res.failed_tests if s.startswith("PublicTB trace sample=")]
            self.assertGreaterEqual(len(traces), 5)
            self.assertTrue(traces[0].startswith("PublicTB trace sample=1 "))
            self.assertTrue(any(s.startswith("PublicTB trace sample=2 ") for s in traces))
            self.assertTrue(any(s.startswith("PublicTB initial sample=1 mismatch") for s in res.failed_tests))

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_custom_check_testbench_records_rolling_pubtb_trace_window(self):
        ref = "module RefModule(input [7:0] a, output [7:0] y); assign y = a + 8'd1; endmodule\n"
        bug = "module TopModule(input [7:0] a, output [7:0] y); assign y = (a == 8'd19) ? 8'hff : (a + 8'd1); endmodule\n"
        tb = """`timescale 1ns/1ps
module tb;
  reg [7:0] a;
  wire [7:0] y_ref, y_dut;
  integer errors = 0;
  integer samples = 0;
  RefModule ref_inst(.a(a), .y(y_ref));
  TopModule dut_inst(.a(a), .y(y_dut));
  task check(input [7:0] v);
  begin
    a = v;
    #1;
    samples = samples + 1;
    if (y_ref !== y_dut) begin
      errors = errors + 1;
      $display("Mismatch @%0t: a=%h ref=%h dut=%h", $time, a, y_ref, y_dut);
    end
  end
  endtask
  initial begin
    check(8'd0);
    check(8'd1);
    check(8'd2);
    check(8'd3);
    check(8'd4);
    check(8'd5);
    check(8'd6);
    check(8'd7);
    check(8'd8);
    check(8'd9);
    check(8'd10);
    check(8'd11);
    check(8'd12);
    check(8'd13);
    check(8'd14);
    check(8'd15);
    check(8'd16);
    check(8'd17);
    check(8'd18);
    check(8'd19);
    $finish;
  end
  final begin
    $display("Mismatches: %0d in %0d samples", errors, samples);
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "custom_inc_test.sv").write_text(tb)
            (root / "custom_inc_ref.sv").write_text(ref)
            public = PublishedTestbench({
                "task_id": "custom_inc",
                "description": "Sequential custom comparator incrementer",
                "testbench": tb,
                "reference_rtl": ref,
            }, root)
            self.assertIn("rtlstrategist_pubtb_record(samples);", public.augmented)
            self.assertIn("rtlstrategist_pubtb_first(samples);", public.augmented)
            res_ok, _ = public.simulate(ref.replace("RefModule", "TopModule"), simulator="iverilog", timeout_sec=20)
            self.assertEqual(res_ok.pass_rate, 1.0)
            self.assertIsNone(res_ok.error_msg)
            res_bug, _ = public.simulate(bug, simulator="iverilog", timeout_sec=20)
            self.assertLess(res_bug.pass_rate, 1.0)
            self.assertIn("PublicTB public sample=20", res_bug.failed_tests[0])
            trace_lines = [line for line in res_bug.failed_tests if line.startswith("PublicTB trace sample=")]
            self.assertEqual(len(trace_lines), 16)
            self.assertTrue(trace_lines[0].startswith("PublicTB trace sample=5 "))
            self.assertTrue(trace_lines[-1].startswith("PublicTB trace sample=20 "))

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_custom_check_testbench_falls_back_safely_for_wide_or_else_if(self):
        # Case A: oversized >512-bit port safely disables rolling trace without breaking compilation
        wide_ref = "module RefModule(input [1023:0] a, output y); assign y = a[0]; endmodule\n"
        wide_tb = """`timescale 1ns/1ps
module tb;
  reg [1023:0] a;
  wire y_ref, y_dut;
  integer errors = 0;
  integer samples = 0;
  RefModule ref_inst(.a(a), .y(y_ref));
  TopModule dut_inst(.a(a), .y(y_dut));
  initial begin
    a = 1024'd1;
    #1;
    samples = samples + 1;
    if (y_ref !== y_dut) begin
      errors = errors + 1;
      $display("Mismatch @%0t: ref=%h dut=%h", $time, y_ref, y_dut);
    end
    $display("Mismatches: %0d in %0d samples", errors, samples);
    $finish;
  end
endmodule
"""
        # Case B: `else if (...) begin` cannot accept record() right before `if`; must fall back cleanly
        else_ref = "module RefModule(input a, output y); assign y = ~a; endmodule\n"
        else_tb = """`timescale 1ns/1ps
module tb;
  reg a;
  wire y_ref, y_dut;
  integer errors = 0;
  integer samples = 0;
  RefModule ref_inst(.a(a), .y(y_ref));
  TopModule dut_inst(.a(a), .y(y_dut));
  initial begin
    a = 1'b0;
    #1;
    samples = samples + 1;
    if (y_ref === y_dut) begin
    end else if (y_ref !== y_dut) begin
      errors = errors + 1;
      $display("Mismatch @%0t: ref=%h dut=%h", $time, y_ref, y_dut);
    end
    $display("Mismatches: %0d in %0d samples", errors, samples);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "wide_custom_test.sv").write_text(wide_tb)
            (root / "wide_custom_ref.sv").write_text(wide_ref)
            wide_pub = PublishedTestbench({
                "task_id": "wide_custom",
                "description": "Wide bus custom check",
                "testbench": wide_tb,
                "reference_rtl": wide_ref,
            }, root)
            self.assertNotIn("rtlstrategist_pubtb_record", wide_pub.augmented)
            res_w, _ = wide_pub.simulate(wide_ref.replace("RefModule", "TopModule"), simulator="iverilog", timeout_sec=20)
            self.assertEqual(res_w.pass_rate, 1.0)
            self.assertIsNone(res_w.error_msg)

            (root / "elseif_custom_test.sv").write_text(else_tb)
            (root / "elseif_custom_ref.sv").write_text(else_ref)
            else_pub = PublishedTestbench({
                "task_id": "elseif_custom",
                "description": "Else-if custom check",
                "testbench": else_tb,
                "reference_rtl": else_ref,
            }, root)
            self.assertNotIn("rtlstrategist_pubtb_record", else_pub.augmented)
            res_e, _ = else_pub.simulate(else_ref.replace("RefModule", "TopModule"), simulator="iverilog", timeout_sec=20)
            self.assertEqual(res_e.pass_rate, 1.0)
            self.assertIsNone(res_e.error_msg)

    def test_builder_port_directions_override_unshared_wire_heuristic(self):
        ref = "module RefModule(input clk, input en, output q); assign q = en; endmodule\n"
        tb = """module tb;
  reg clk_r = 0, clk_d = 0;
  reg en = 0;
  wire q_ref, q_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.clk(clk_r), .en(en), .q(q_ref));
  TopModule dut1(.clk(clk_d), .en(en), .q(q_dut));
  wire tb_match = q_ref === q_dut;
  initial begin
    stats1.clocks = 1;
    #1;
    if (!tb_match) begin n_errors++; end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "m5_dir_test.sv").write_text(tb)
            (root / "m5_dir_ref.sv").write_text(ref)
            public = PublishedTestbench({
                "task_id": "m5_dir",
                "description": "Sequential module",
                "module_signature": "module TopModule(input clk, input en, output q);",
                "testbench": tb,
                "reference_rtl": ref,
            }, root)
            dirs = {p.name: p.direction for p in public.contract.ports}
            self.assertEqual(dirs, {"clk": "input", "en": "input", "q": "output"})
            self.assertEqual(set(public._outputs.keys()), {"q"})

    def test_prob031_typo_prompt_still_marks_q_as_output_in_contract(self):
        ref = "module RefModule(input clk, input d, output reg q); always @(posedge clk) q <= d; endmodule\n"
        tb = """module tb;
  reg clk = 0;
  reg d = 0;
  wire q_ref, q_dut;
  typedef struct packed { int clocks; } stats;
  stats stats1;
  int n_errors = 0;
  RefModule ref1(.clk(clk), .d(d), .q(q_ref));
  TopModule dut1(.clk(clk), .d(d), .q(q_dut));
  wire tb_match = q_ref === q_dut;
  initial begin
    stats1.clocks = 1;
    #1;
    if (!tb_match) begin n_errors++; end
    $display("Mismatches: %0d in %0d samples", n_errors, stats1.clocks);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "Prob031_dff_test.sv").write_text(tb)
            (root / "Prob031_dff_ref.sv").write_text(ref)
            public = PublishedTestbench({
                "task_id": "Prob031_dff",
                "description": "Implement a D flip-flop.",
                "module_signature": "module TopModule(input clk, input d, input q);",
                "testbench": tb,
                "reference_rtl": ref,
            }, root)
            dirs = {p.name: p.direction for p in public.contract.ports}
            self.assertEqual(dirs, {"clk": "input", "d": "input", "q": "output"})
            self.assertEqual(set(public._outputs.keys()), {"q"})


class SelfCheckingAndCVDPTestbenchTest(unittest.TestCase):
    def test_public_verilog_testbench_rejects_refmodule(self):
        from src.eval.public_testbench import PublicVerilogTestbench

        with self.assertRaisesRegex(ValueError, "RefModule"):
            PublicVerilogTestbench({
                "task_id": "ve_like",
                "description": "adder",
                "testbench": TESTBENCH,
            })

    @unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "needs Icarus")
    def test_public_verilog_testbench_pass_fail_and_compile_error(self):
        from src.eval.public_testbench import PublicVerilogTestbench

        tb = """module testbench;
  reg [3:0] a, b;
  wire [3:0] y;
  my_add dut(.a(a), .b(b), .y(y));
  initial begin
    a = 4'd2; b = 4'd3; #1;
    if (y !== 4'd5) begin
      $display("Failed: expected=5 got=%0d", y);
      $display("FAIL: rtllm");
    end else begin
      $display("PASS: rtllm");
    end
    $finish;
  end
endmodule
"""
        pub = PublicVerilogTestbench({
            "task_id": "my_add",
            "description": "4-bit adder",
            "module_signature": "module my_add(input [3:0] a, b, output [3:0] y);",
            "testbench": tb,
        })
        self.assertEqual([(p.name, p.direction, p.width) for p in pub.contract.ports],
                         [("a", "input", 4), ("b", "input", 4), ("y", "output", 4)])

        ok_res, ok_details = pub.simulate(
            "module my_add(input [3:0] a, b, output [3:0] y); assign y = a + b; endmodule\n",
            simulator="iverilog",
            timeout_sec=20,
        )
        self.assertEqual(ok_res.pass_rate, 1.0)
        self.assertIsNone(ok_res.error_msg)
        self.assertEqual(ok_details["kind"], "verilog_self_checking")
        self.assertIsNone(ok_details["published_reference_sha256"])

        fail_res, _ = pub.simulate(
            "module my_add(input [3:0] a, b, output [3:0] y); assign y = a; endmodule\n",
            simulator="iverilog",
            timeout_sec=20,
        )
        self.assertLess(fail_res.pass_rate, 1.0)
        self.assertIsNone(fail_res.error_msg)
        self.assertIn("Failed: expected=5 got=2", fail_res.log)

        comp_res, _ = pub.simulate("module my_add(", simulator="iverilog", timeout_sec=20)
        self.assertEqual(comp_res.pass_rate, 0.0)
        self.assertIsNotNone(comp_res.error_msg)
        self.assertIn("compile failed", comp_res.error_msg)

    def test_public_cvdp_testbench_parses_functional_and_compile_failures(self):
        from src.eval.public_testbench import PublicCVDPTestbench

        pub = PublicCVDPTestbench({
            "task_id": "cvdp_probe",
            "description": "Design a GPIO block.",
            "module_signature": "module cvdp_gpio();",
            "metadata": {
                "benchmark": "cvdp",
                "cvdp_top_module": "cvdp_gpio",
                "cvdp_target_files": ["rtl/cvdp_gpio.sv"],
                "cvdp_harness": {"files": {"src/test_runner.py": "def test_gpio(): pass\n"}},
            },
        })
        self.assertEqual(pub.receipt()["kind"], "cvdp_cocotb_harness")

        pass_sim, _ = pub._from_harness_result({"passed": True, "pass_rate": 1.0, "log": "1 passed"}, rtl="module cvdp_gpio; endmodule")
        self.assertEqual(pass_sim.pass_rate, 1.0)
        self.assertIsNone(pass_sim.error_msg)

        fail_log = (
            "AssertionError: Some test cases failed. Check the log for details:\n"
            "  FAIL: Interrupt State Register not reset. Expected: 0x00000000, Got: 0x3FFFFF00\n"
            "** TESTS=10 PASS=4 FAIL=6 SKIP=0 **\n"
            "FAILED ../src/test_runner.py::test_gpio - SystemExit: 1\n"
        )
        fail_sim, _ = pub._from_harness_result(
            {"passed": False, "pass_rate": 0.0, "log": fail_log, "pytest_summary": {"passed": 0, "failed": 1, "errors": 0, "total": 1, "pass_rate": 0.0}},
            rtl="module cvdp_gpio; endmodule",
        )
        self.assertAlmostEqual(fail_sim.pass_rate, 0.4)
        self.assertIsNone(fail_sim.error_msg)
        self.assertIn("Expected: 0x00000000, Got: 0x3FFFFF00", fail_sim.log)

        comp_log = "/tmp/work/rtl/cvdp_gpio.sv:12: syntax error\nI give up.\n"
        comp_sim, _ = pub._from_harness_result(
            {"passed": False, "pass_rate": 0.0, "log": comp_log},
            rtl="module cvdp_gpio; bad endmodule",
            tmp_root="/tmp/work",
        )
        self.assertEqual(comp_sim.pass_rate, 0.0)
        self.assertEqual(comp_sim.error_msg, "cvdp compile failed")
        self.assertIn("rtl/cvdp_gpio.sv:12: syntax error", comp_sim.log)


if __name__ == "__main__":
    unittest.main()
