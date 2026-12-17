import pytest

from src.eval.sea import (
    repair_drift_rate,
    risk_targeted_revision,
    revision_target_vector,
)


def test_revision_target_vector_detects_width_and_reset_edits() -> None:
    before = """
module top(input clk, input rst, input [3:0] a, output reg [3:0] y);
always @(posedge clk) begin
  y <= a[2:0];
end
endmodule
"""
    after = """
module top(input clk, input rst, input [7:0] a, output reg [7:0] y);
always @(posedge clk) begin
  if (rst) y <= 8'd0;
  else y <= {1'b0, a[6:0]};
end
endmodule
"""

    target = revision_target_vector(before, after)

    assert target["width"] > 0.0
    assert target["reset"] > 0.0
    assert target["timing"] > 0.0


def test_risk_targeted_revision_rewards_overlap_and_penalizes_shotgun_edits() -> None:
    observed = {"width": 1.0, "timing": 0.0, "state": 0.0}
    targeted = {"width": 1.0}
    shotgun = {"width": 1.0, "timing": 1.0, "state": 1.0, "protocol": 1.0}

    targeted_score = risk_targeted_revision(observed, targeted)
    shotgun_score = risk_targeted_revision(observed, shotgun)

    assert targeted_score == 2 / (2 + 1e-8)
    assert 0.0 < shotgun_score < targeted_score


def test_repair_drift_rate_requires_nonreference_streak_and_no_gain() -> None:
    deltas = [
        {
            "reference_delta_diagnosis": {"candidate_only_semantics": ["extra rounding"]},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
        {
            "reference_delta_diagnosis": {"candidate_only_semantics": ["extra denormal path"]},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
        {
            "reference_delta_diagnosis": {"candidate_only_semantics": []},
            "accepted": False,
            "acceptance_reason": "no_official_improvement",
        },
    ]

    assert repair_drift_rate(deltas, n=2) == pytest.approx(1 / 3)
    assert repair_drift_rate(deltas, n=3) == 0.0
