<div align="center">

<h1>[AAAI 2027] RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation</h1>

<p>
  <strong>Shukai Liu</strong><sup>1,2,3</sup>,
  <strong>Yu Zhou</strong><sup>4</sup>,
  <strong>Qimin Xu</strong><sup>1,2,3*</sup>,
  <strong>Siyu Wang</strong><sup>1,2,3</sup>,
  <strong>Cailian Chen</strong><sup>1,2,3</sup>,
  <strong>Xinping Guan</strong><sup>1,2,3</sup>
</p>

<p>
  <sup>1</sup>School of Automation and Intelligent Sensing, Shanghai Jiao Tong University<br>
  <sup>2</sup>Key Laboratory of System Control and Information Processing, Ministry of Education of China<br>
  <sup>3</sup>Shanghai Key Laboratory for Perception and Control in Industrial Network Systems<br>
  <sup>4</sup>School of Electrical Engineering, Shanghai Jiao Tong University
</p>

<p>
  <a href="https://aaai.org/"><img src="https://img.shields.io/badge/AAAI-2027-5B4FE9" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2612.28436"><img src="https://img.shields.io/badge/arXiv-2612.28436-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/Frostyyume/RTLStrategist-Planner"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Weights"></a>
  <img src="https://img.shields.io/badge/Benchmarks-VerilogEval--v2--ext%20%7C%20RTLLM--v2%20%7C%20CVDP-0A7EC2" alt="Benchmarks">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4CAF50" alt="License: Apache-2.0"></a>
</p>

<p>
  <a href="https://github.com/IWIN-xCPS/RTLStrategist"><img src="https://img.shields.io/github/stars/IWIN-xCPS/RTLStrategist?style=social" alt="GitHub Stars"></a>
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&middot;&nbsp;
  <a href="#method">Method</a> &nbsp;&middot;&nbsp;
  <a href="#main-results">Main Results</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br />

<img src="assets/fig1_overview.png" width="100%" alt="Overview of RTLStrategist" />

<p><em>
  <strong>Figure 1.</strong> Overview of RTLStrategist. A trained Strategy Planner produces and revises an RTL Strategy Sketch, which the Workflow Realizer instantiates as a task-specific <code>WorkflowSpec</code> for agent and EDA-tool orchestration. Execution feedback supports inner-loop repair or outer-loop replanning. The depicted workflow is illustrative and varies across tasks.
</em></p>

</div>

---

<a id="highlights"></a>

## ✨ Highlights

**RTLStrategist** adapts multi-agent RTL generation to each design. A counter and a handshake controller can require different checks and repair strategies. The Strategy Planner encodes the design’s semantic risks, verification needs, execution choices, and resource budget in a typed **RTL Strategy Sketch**.

<table>
  <tr>
    <td align="center" width="25%">
      <strong>84.11%</strong><br />
      <sub>Macro-Avg Pass@1<br />(<strong>+10.16 pp</strong> vs. best external MAS)</sub>
    </td>
    <td align="center" width="25%">
      <strong>94.58%</strong><br />
      <sub>VerilogEval-v2-ext Pass@1<br />(<strong>60.4%</strong> fewer tokens vs. Veri-Sure)</sub>
    </td>
    <td align="center" width="25%">
      <strong>33.43</strong><br />
      <sub>RASE@1M Efficiency<br />(<strong>2.75&times;</strong> best baseline score)</sub>
    </td>
    <td align="center" width="25%">
      <strong>3B Planner</strong><br />
      <sub>Only Trained Component<br />(<code>Qwen2.5-Coder-3B-Instruct</code>)</sub>
    </td>
  </tr>
</table>

- 🎯 **Strategy learning.** Supervised fine-tuning (SFT) teaches the Planner to produce and revise sketches. GRPO-CFA uses paired executions that differ in one field to assign credit to that field’s tokens.
- 🧩 **Workflow synthesis.** The Workflow Realizer uses the workflow family as a starting point and translates the full sketch into a `WorkflowSpec`. A validator checks agent roles, data flow, tool schedules, repair policies, and resource limits.
- 🔁 **Two-level adaptation.** The inner loop repairs RTL within the current workflow. If diagnostics give little guidance or repairs stall, the outer loop can revise the sketch and generate a new workflow.
- 📐 **Strategy–Evidence Alignment (SEA).** RASE@1M measures risk-aligned successes per million raw model tokens. Risk-Targeted Revision (RTR) measures how closely edits address the risks identified after a failure.

---

<a id="method"></a>

## 🧠 Method

### 1. Typed RTL Strategy Sketch

The Strategy Planner maps each RTL specification to a JSON sketch. The schema defines six groups of decisions.

<table>
  <thead>
    <tr>
      <th align="left">Strategy Field</th>
      <th align="left">Encoded Decisions</th>
      <th align="left">Workflow Role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Task profile</strong></td>
      <td>Design abstraction, interface, statefulness, complexity</td>
      <td>Anchors strategy selection</td>
    </tr>
    <tr>
      <td><strong>Semantic risks</strong></td>
      <td>Width/signedness, state/timing, protocol, storage, reset</td>
      <td>Prioritizes evidence and repair</td>
    </tr>
    <tr>
      <td><strong>Workflow family</strong></td>
      <td>Boolean, arithmetic, sequential, FSM, protocol, storage</td>
      <td>Sets a coarse orchestration prior</td>
    </tr>
    <tr>
      <td><strong>Verification utility</strong></td>
      <td>Simulation, synthesis, formal, localization, decomposition</td>
      <td>Schedules tools and evidence</td>
    </tr>
    <tr>
      <td><strong>Resource policy</strong></td>
      <td>Candidate, repair-round, execution, and model/EDA budgets</td>
      <td>Allocates bounded execution effort</td>
    </tr>
    <tr>
      <td><strong>Constraints</strong></td>
      <td>Interface invariants, tool permissions, required checks/evidence</td>
      <td>Restricts admissible <code>WorkflowSpec</code>s</td>
    </tr>
  </tbody>
</table>

### 2. Two-Stage Strategy Planner Training (SFT + GRPO-CFA)

Training updates the **Strategy Planner** (`Qwen2.5-Coder-3B-Instruct`) in two stages. The training and evaluation sets use disjoint RTL tasks.

1. **Schema-constrained SFT** teaches the Planner to predict an initial sketch and revise individual fields using execution feedback.
2. **GRPO with Controlled Field Attribution (GRPO-CFA)** compares matched executions that vary one field at a time. It assigns the resulting advantage to the tokens for that field and applies a global reward to the full sketch.

### 3. Two-Level Adaptation & Reference-Isolated Sealed Judge

<div align="center">
  <img src="assets/fig2_two_level_adaptation.png" width="64%" alt="EDA-grounded two-level adaptation" />
  <p><em>
    <strong>Figure 2.</strong> EDA-grounded two-level adaptation. Inner-loop repair updates RTL under the incumbent <code>WorkflowSpec</code>. Outer-loop replanning revises the strategy and realizes a replacement <code>WorkflowSpec</code> for re-execution.
  </em></p>
</div>

- **Inner-loop repair** keeps the strategy and `WorkflowSpec` fixed. The workers use simulation mismatches, waveform traces, synthesis reports, and bounded formal counterexamples to guide RTL edits.
- **Outer-loop replanning** allows one strategy revision between workflow executions when diagnostics are inconclusive or repairs stall and the remaining budget permits another run. Candidate selection retains the best RTL across runs.
- **Reference-isolated evaluation** uses public simulation diagnostics to guide repairs. The reference RTL stays outside model inputs. After selection, the runner freezes the chosen RTL, records its SHA-256 digest, and sends it to a separate judge process for a pass/fail verdict. RTLLM v2.0 and CVDP cid003 use the same public test assets for feedback and final evaluation.

### 4. Strategy–Evidence Alignment (SEA) Diagnostics

- **RASE@1M** weights functional success by the coverage and precision of evidence for each task’s semantic risks. It reports risk-aligned successes per million raw model tokens, averaged across workflow families.
- **Risk-Targeted Revision (RTR)** measures how closely post-failure RTL edits target the diagnosed hardware risks.

---

<a id="main-results"></a>

## 🏆 Main Results

The tables report results over three runs on **VerilogEval-v2-ext**, **RTLLM-v2**, and **CVDP cid003**. **Bold** marks the best score and <u>underlining</u> marks the runner-up.

### Pass@1 Across RTL Benchmarks (Table 2)

**Table 2.** Pass@1 (%) across three RTL benchmarks and their macro average. Results are reported as mean &plusmn; std over 3 runs.

<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">VerilogEval-v2-ext</th>
      <th align="center">RTLLM-v2</th>
      <th align="center">CVDP cid003</th>
      <th align="center">Macro Avg.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5"><strong><em>Direct RTL generation</em></strong></td>
    </tr>
    <tr>
      <td>GPT-4o mini</td>
      <td align="center">47.85 (&plusmn;0.48)</td>
      <td align="center">42.00 (&plusmn;2.00)</td>
      <td align="center">19.23 (&plusmn;1.28)</td>
      <td align="center">36.36 (&plusmn;0.81)</td>
    </tr>
    <tr>
      <td>Gemini 3 Pro</td>
      <td align="center">79.90 (&plusmn;0.48)</td>
      <td align="center">62.67 (&plusmn;3.06)</td>
      <td align="center">33.33 (&plusmn;1.28)</td>
      <td align="center">58.63 (&plusmn;1.19)</td>
    </tr>
    <tr>
      <td colspan="5"><strong><em>Single-agent systems</em></strong></td>
    </tr>
    <tr>
      <td>AutoChip (w. GPT-4o mini)</td>
      <td align="center">48.80 (&plusmn;0.48)</td>
      <td align="center">48.00 (&plusmn;2.00)</td>
      <td align="center">24.36 (&plusmn;2.56)</td>
      <td align="center">40.39 (&plusmn;1.18)</td>
    </tr>
    <tr>
      <td>AutoChip (w. Gemini 3 Pro)</td>
      <td align="center">80.38 (&plusmn;1.44)</td>
      <td align="center">64.00 (&plusmn;4.00)</td>
      <td align="center">46.58 (&plusmn;3.23)</td>
      <td align="center">63.65 (&plusmn;0.75)</td>
    </tr>
    <tr>
      <td colspan="5"><strong><em>Multi-agent systems</em></strong></td>
    </tr>
    <tr>
      <td>ChipMATE-Agents-9B</td>
      <td align="center">67.94 (&plusmn;0.96)</td>
      <td align="center">72.00 (&plusmn;2.00)</td>
      <td align="center">41.03 (&plusmn;3.85)</td>
      <td align="center">60.32 (&plusmn;1.49)</td>
    </tr>
    <tr>
      <td>VerilogCoder (w. Gemini 3 Pro)</td>
      <td align="center">82.62 (&plusmn;1.68)</td>
      <td align="center">70.67 (&plusmn;3.06)</td>
      <td align="center">39.74 (&plusmn;1.28)</td>
      <td align="center">64.34 (&plusmn;1.79)</td>
    </tr>
    <tr>
      <td>MAGE (w. Gemini 3 Pro)</td>
      <td align="center">86.12 (&plusmn;0.48)</td>
      <td align="center">80.00 (&plusmn;2.00)</td>
      <td align="center"><u>51.28 (&plusmn;2.56)</u></td>
      <td align="center">72.47 (&plusmn;0.62)</td>
    </tr>
    <tr>
      <td>Veri-Sure (w. Gemini 3 Pro)</td>
      <td align="center"><u>90.91 (&plusmn;0.96)</u></td>
      <td align="center"><u>82.67 (&plusmn;2.31)</u></td>
      <td align="center">48.29 (&plusmn;1.48)</td>
      <td align="center"><u>73.96 (&plusmn;1.42)</u></td>
    </tr>
    <tr>
      <td>RTLStrategist (w. GPT-4o mini)</td>
      <td align="center">62.68 (&plusmn;0.96)</td>
      <td align="center">58.00 (&plusmn;4.00)</td>
      <td align="center">32.05 (&plusmn;1.28)</td>
      <td align="center">50.91 (&plusmn;1.43)</td>
    </tr>
    <tr>
      <td><strong>RTLStrategist (w. Gemini 3 Pro)</strong></td>
      <td align="center"><strong>94.58 (&plusmn;1.00)</strong></td>
      <td align="center"><strong>90.67 (&plusmn;1.15)</strong></td>
      <td align="center"><strong>67.09 (&plusmn;3.23)</strong></td>
      <td align="center"><strong>84.11 (&plusmn;1.15)</strong></td>
    </tr>
  </tbody>
</table>

### Token & Alignment Efficiency on VerilogEval-v2-ext (Table 3)

**Table 3.** Correctness and model-side token efficiency on VerilogEval-v2-ext (3 runs). Token counts average raw per-task model tokens (all stages, rounded independently). RASE@1M gives risk-aligned successes per 1M tokens.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th rowspan="2" align="center">P@1 &uarr;</th>
      <th colspan="3" align="center">Model Tokens (k/task) &darr;</th>
      <th rowspan="2" align="center">RASE@1M &uarr;</th>
    </tr>
    <tr>
      <th align="center">In</th>
      <th align="center">Out</th>
      <th align="center">Total</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>AutoChip</td>
      <td align="center">80.38</td>
      <td align="center"><u>16.3</u></td>
      <td align="center"><strong>6.9</strong></td>
      <td align="center"><u>23.1</u></td>
      <td align="center">7.80</td>
    </tr>
    <tr>
      <td>VerilogCoder</td>
      <td align="center">82.62</td>
      <td align="center">168.8</td>
      <td align="center">85.8</td>
      <td align="center">254.6</td>
      <td align="center">2.37</td>
    </tr>
    <tr>
      <td>MAGE</td>
      <td align="center">86.12</td>
      <td align="center">16.8</td>
      <td align="center">19.7</td>
      <td align="center">36.5</td>
      <td align="center"><u>12.15</u></td>
    </tr>
    <tr>
      <td>Veri-Sure</td>
      <td align="center"><u>90.91</u></td>
      <td align="center">34.4</td>
      <td align="center">19.1</td>
      <td align="center">53.5</td>
      <td align="center">7.79</td>
    </tr>
    <tr>
      <td><strong>RTLStrategist</strong></td>
      <td align="center"><strong>94.58</strong></td>
      <td align="center"><strong>5.7</strong></td>
      <td align="center"><u>15.5</u></td>
      <td align="center"><strong>21.2</strong></td>
      <td align="center"><strong>33.43</strong></td>
    </tr>
  </tbody>
</table>

<sub><em>Token counts average all raw per-task model tokens across 3 runs, including Planner and Realizer invocations.</em></sub>

### Open-Weight & Lightweight Backbones

We further evaluate RTLStrategist with open-weight local models (<code>iCoder-27B</code>, <code>Qwen4-35B-A3B</code>) alongside <code>DeepSeek-V4.1-Flash</code>. Across all three benchmarks, RTLStrategist lifts local open-weight models by +17.2 to +23.5 percentage points over direct generation, enabling fully local workers to match or surpass strong closed-source LLMs.

<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">VerilogEval-v2-ext</th>
      <th align="center">RTLLM-v2</th>
      <th align="center">CVDP cid003</th>
      <th align="center">Macro Avg.</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5"><strong><em>Direct RTL generation</em></strong></td>
    </tr>
    <tr>
      <td>DeepSeek-V4.1-Flash</td>
      <td align="center">85.17</td>
      <td align="center">70.00</td>
      <td align="center">62.82</td>
      <td align="center">72.66</td>
    </tr>
    <tr>
      <td>iCoder-27B (Q6_K)</td>
      <td align="center">74.16</td>
      <td align="center">64.00</td>
      <td align="center">44.87</td>
      <td align="center">61.01</td>
    </tr>
    <tr>
      <td>iCoder-27B (BF16)</td>
      <td align="center">77.51</td>
      <td align="center">66.00</td>
      <td align="center">41.03</td>
      <td align="center">61.51</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td>
      <td align="center">75.12</td>
      <td align="center">62.00</td>
      <td align="center">39.74</td>
      <td align="center">58.95</td>
    </tr>
    <tr>
      <td colspan="5"><strong><em>RTLStrategist</em></strong></td>
    </tr>
    <tr>
      <td><strong>RTLStrategist (w. DeepSeek-V4.1-Flash)</strong></td>
      <td align="center"><strong>95.22</strong></td>
      <td align="center">72.00</td>
      <td align="center"><strong>82.05</strong></td>
      <td align="center"><strong>83.09</strong></td>
    </tr>
    <tr>
      <td>RTLStrategist (w. iCoder-27B Q6_K)</td>
      <td align="center">90.91</td>
      <td align="center">72.00</td>
      <td align="center">71.79</td>
      <td align="center">78.23</td>
    </tr>
    <tr>
      <td>RTLStrategist (w. iCoder-27B BF16)</td>
      <td align="center">88.52</td>
      <td align="center"><strong>80.00</strong></td>
      <td align="center">71.79</td>
      <td align="center">80.10</td>
    </tr>
    <tr>
      <td>RTLStrategist (w. Qwen4-35B-A3B)</td>
      <td align="center"><u>92.34</u></td>
      <td align="center"><u>78.00</u></td>
      <td align="center"><u>76.92</u></td>
      <td align="center"><u>82.42</u></td>
    </tr>
  </tbody>
</table>

<sub><em>Evaluated under the open-source release toolchain (Icarus Verilog 11.0, Verilator 5.049, cocotb 2.1.0); intended for within-table comparison.</em></sub>

<table>
  <thead>
    <tr>
      <th align="left">Method</th>
      <th align="center">Easy (51)</th>
      <th align="center">Medium (91)</th>
      <th align="center">Hard (67)</th>
      <th align="center">Overall (209)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5"><strong><em>Direct RTL generation</em></strong></td>
    </tr>
    <tr>
      <td>DeepSeek-V4.1-Flash</td>
      <td align="center">96.08</td>
      <td align="center">87.91</td>
      <td align="center">73.13</td>
      <td align="center">85.17</td>
    </tr>
    <tr>
      <td>iCoder-27B (Q6_K)</td>
      <td align="center">86.27</td>
      <td align="center">78.02</td>
      <td align="center">59.70</td>
      <td align="center">74.16</td>
    </tr>
    <tr>
      <td>iCoder-27B (BF16)</td>
      <td align="center">94.12</td>
      <td align="center">81.32</td>
      <td align="center">59.70</td>
      <td align="center">77.51</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td>
      <td align="center">92.16</td>
      <td align="center">75.82</td>
      <td align="center">61.19</td>
      <td align="center">75.12</td>
    </tr>
    <tr>
      <td colspan="5"><strong><em>RTLStrategist</em></strong></td>
    </tr>
    <tr>
      <td><strong>RTLStrategist (w. DeepSeek-V4.1-Flash)</strong></td>
      <td align="center"><strong>100.00</strong></td>
      <td align="center"><strong>95.60</strong></td>
      <td align="center"><strong>91.04</strong></td>
      <td align="center"><strong>95.22</strong></td>
    </tr>
    <tr>
      <td>RTLStrategist (w. iCoder-27B Q6_K)</td>
      <td align="center">98.04</td>
      <td align="center">89.01</td>
      <td align="center"><u>88.06</u></td>
      <td align="center">90.91</td>
    </tr>
    <tr>
      <td>RTLStrategist (w. iCoder-27B BF16)</td>
      <td align="center"><strong>100.00</strong></td>
      <td align="center">87.91</td>
      <td align="center">80.60</td>
      <td align="center">88.52</td>
    </tr>
    <tr>
      <td>RTLStrategist (w. Qwen4-35B-A3B)</td>
      <td align="center"><strong>100.00</strong></td>
      <td align="center"><u>92.31</u></td>
      <td align="center">86.57</td>
      <td align="center"><u>92.34</u></td>
    </tr>
  </tbody>
</table>

---

<a id="quick-start"></a>

## 🚀 Quick Start & Reproduction

### 🗂️ Codebase Layout & Guides

- **Strategy Planner** (`src/meta_agent/`). The Planner emits a `StrategySketch` and revises it through an `AdaptationDecision`. The [Planner server](scripts/serve_planner.py) exposes an OpenAI-compatible endpoint.
- **Workflow Realizer and runtime** (`src/meta_agent/workflow_realizer.py`, `src/workflow_runtime/`). The Realizer produces a typed `WorkflowSpec`. A deterministic renderer converts the validated specification to Python. The runtime executes it with `RestrictedPython` and records tool calls.
- **EDA workers** (`src/workers/`). The workers design RTL, run simulation (`verilator` or `iverilog`) and synthesis (`yosys`), write assertions, perform formal checks (`sby` and `z3`), and localize failures in waveforms (`vcdvcd`).
- **Evaluation and training** (`src/eval/`, `src/train/`, `scripts/`, `configs/`). These directories contain the public testbench runner, sealed judge, SEA metrics, and SFT and GRPO-CFA trainers.

[Reproduction guide](docs/reproduction.md) &middot; [Model weights and serving](models/README.md) &middot; [Third-party notices](THIRD_PARTY_NOTICES.md)

### ⚡ Zero-Model CPU Smoke Check

Run the CPU smoke test on Linux/POSIX with Python 3.11+ and either `iverilog`/`vvp` or `verilator` on `PATH`. It uses a local fixture and makes no model calls.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[test]'

rtlstrategist-smoke --output runs/release-smoke
pytest -q
```

Use a fresh `--output` directory for each run. The smoke test simulates a fixed design, saves `final_selected_rtl.sv`, and verifies the SHA-256 digest in `sealed_official_receipt.json`. It also checks that the judge rejects a control design that passes public simulation.

<details>
<summary><strong>📦 Benchmark Suite &amp; Ingestion</strong></summary>

| Benchmark | Split / Subset | Role in Paper |
| :--- | :--- | :--- |
| **VerilogEval-v2-ext** | Specification-to-RTL panel (209 tasks) | Primary correctness, token efficiency, &amp; anytime profiling |
| **RTLLM-v2** | Module-level RTL design suite (50 tasks) | Cross-benchmark generalization &amp; ablations |
| **CVDP cid003** | Specification-to-RTL subset (`no_commercial`) | Complex control &amp; timing generalization |

Use both Icarus and Verilator for default evaluation. See [docs/reproduction.md](docs/reproduction.md) for pinned releases and full ingestion commands (`scripts.import_verilogeval`, `scripts.build_rtllm_v2`, `scripts.import_cvdp_cid03`, and `scripts.validate_imported_benchmarks`).

</details>

<details>
<summary><strong>📊 Model-Backed Evaluation &amp; Ablation Commands</strong></summary>

1. Start the OpenAI-compatible Planner endpoint from [`Frostyyume/RTLStrategist-Planner`](https://huggingface.co/Frostyyume/RTLStrategist-Planner) (`4B/` recommended, or pass `--subfolder 3B`):

```sh
python -m pip install '.[serve]'
python -m scripts.serve_planner \
  --model-path Frostyyume/RTLStrategist-Planner \
  --subfolder 4B \
  --model-id rtlstrategist-planner \
  --port 18080
```

2. Run one seed for VerilogEval-v2-ext. For an ablation, set `--paper-ablation` to `without-strategy-sketch`, `without-adaptive-workflow`, or `without-replanning`. The [reproduction guide](docs/reproduction.md#repeated-runs) covers all three seeds and benchmarks.

```sh
RTLSTRATEGIST_EVAL_SEED=42 python -m scripts.eval_run \
  --paper-protocol --full-panel --paper-model-profile same-backbone \
  --public-testbench-dir <verilog-eval-v2-ext-dir>/dataset_spec-to-rtl \
  --strategy-mode learned \
  --strategy-model rtlstrategist-planner \
  --strategy-base-url http://127.0.0.1:18080/v1 \
  --policy <backbone> \
  --vllm-base-url <openai-compatible-base-url> \
  --workflow-realizer-api-key-env OPENAI_API_KEY \
  --worker-model <backbone> \
  --worker-base-url <worker-base-url> \
  --benchmark verilogeval-v2-ext \
  --dataset-jsonl data/verilogeval_v2_ext/test.jsonl \
  --artifacts-dir runs/main/verilogeval-v2-ext/42 \
  --output runs/eval-v2ext-report.json
```

For RTLLM v2.0 and CVDP cid003, change both `--benchmark` and `--dataset-jsonl` as shown in the [evaluation guide](docs/reproduction.md#3-model-backed-evaluation). Their JSONL files include the public harness, so omit `--public-testbench-dir`.

3. Use the validation and reporting tools for the full benchmark panels, SEA, RTR and repeated-run RASE@1M.

```sh
python -m scripts.validate_imported_benchmarks --help
python -m scripts.compute_sea --help
python -m scripts.summarize_repeats --help
```

</details>

<details>
<summary><strong>🏋️ Two-Stage Strategy Planner Training (SFT + GRPO-CFA)</strong></summary>

```sh
python -m pip install '.[train]'

# Stage 1: Schema-constrained SFT
python -m scripts.train_strategy_sft \
  --config configs/planner_sft.yaml \
  --data data/strategy_sft_train.jsonl \
  --eval-data data/strategy_sft_valid.jsonl \
  --output models/planner-sft

# Stage 2: GRPO-CFA with the online execution harness
RTLSTRATEGIST_CFA_ONLINE_ARTIFACTS=runs/cfa-rollouts python -m scripts.train_strategy_grpo \
  --config configs/planner_grpo_cfa.yaml \
  --sft-lora-path models/planner-sft \
  --data data/strategy_grpo_cfa_train.jsonl \
  --output models/planner-grpo-cfa
```

For the matched global-credit GRPO ablation, pass `--config configs/planner_grpo_global.yaml --output models/planner-grpo-global`. See [docs/reproduction.md](docs/reproduction.md) for the complete counterfactual rollout (`scripts.build_strategy_counterfactual_rollouts`) and `RTLSTRATEGIST_CFA_*` environment configuration.

</details>

<details>
<summary><strong>🛠️ Core Dependencies &amp; EDA Toolchain</strong></summary>

- **Runtime &amp; Training.** Linux/POSIX, Python 3.11+, PyTorch, Transformers (`4.46–4.x`), TRL (`0.15.2`), PEFT, Accelerate, `RestrictedPython`, and `cocotb` (for CVDP via `.[cvdp]`).
- **EDA Verification.** Icarus Verilog (`iverilog` / `vvp`), Verilator, Yosys, SymbiYosys, and Z3.

> [!WARNING]
> **Execution environment.** Run generated RTL and benchmark harnesses in a low-privilege container with [restricted file and credential access](docs/reproduction.md#1-environment-setup).

</details>

---

<a id="citation"></a>

## 📝 Citation

Cite the AAAI 2027 paper ([arXiv:2612.28436](https://arxiv.org/abs/2612.28436)) using the following BibTeX entry.

```bibtex
@inproceedings{liu2027rtlstrategist,
  title     = {RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation},
  author    = {Liu, Shukai and Zhou, Yu and Xu, Qimin and Wang, Siyu and Chen, Cailian and Guan, Xinping},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

<a id="acknowledgments"></a>

## 🙏 Acknowledgments

RTLStrategist builds on public RTL benchmarks and prior agentic verification efforts, including [VerilogEval](https://github.com/NVlabs/verilog-eval), [Veri-Sure](https://github.com/xyjoey/Veri-Sure) (`VerilogEval-v2-ext`), [RTLLM](https://github.com/hkust-zhiyao/RTLLM), and [CVDP](https://huggingface.co/datasets/nvidia/cvdp-benchmark-dataset). Our Planner training and workflow execution stack relies on [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct), [Transformers](https://github.com/huggingface/transformers), [TRL](https://github.com/huggingface/trl), [PEFT](https://github.com/huggingface/peft), [RestrictedPython](https://github.com/zopefoundation/RestrictedPython), [cocotb](https://github.com/cocotb/cocotb), and the open-source EDA toolchain—[Verilator](https://www.veripool.org/verilator/), [Icarus Verilog](https://github.com/steveicarus/iverilog), [Yosys](https://github.com/YosysHQ/yosys), [SymbiYosys](https://github.com/YosysHQ/sby), and [Z3](https://github.com/Z3Prover/z3).

---

<a id="license"></a>

## 📄 License

This project is released under the [Apache License 2.0](LICENSE). External model weights, benchmark datasets, and EDA tools retain their respective upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
