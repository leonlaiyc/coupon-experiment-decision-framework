"""Focused behavioral tests for the reusable stakeholder metric API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stakeholder_metrics import (
    bootstrap_incremental_net_revenue,
    summarize_category_readouts,
    summarize_early_risk,
    summarize_effectiveness,
    summarize_mature_economics,
)


def _assigned_frame() -> pd.DataFrame:
    """Small deterministic assigned-user fixture with complete mature outcomes."""
    return pd.DataFrame(
        {
            "group": ["control"] * 6 + ["treatment"] * 6,
            "made_first_purchase_30d": [0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1],
            "gross_revenue_180d": [0, 0, 0, 20, 0, 0, 25, 30, 20, 35, 0, 25],
            "discount_cost_180d": [0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 0, 5],
            "primary_category": ["a", "a", "a", "b", "b", "b"] * 2,
        }
    ).assign(
        net_revenue_180d=lambda frame: frame["gross_revenue_180d"] - frame["discount_cost_180d"]
    )


def _early_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "group": ["control", "control", "treatment", "treatment"],
            "quality_read": ["low", "high", "high", "medium"],
            "borrowed_risk_read": ["low", np.nan, "high", "low"],
            "discount_dependency_read": ["medium", "high", "high", "low"],
        }
    )


def test_effectiveness_uses_all_assigned_users_and_stage4_style_ci() -> None:
    metrics = summarize_effectiveness(_assigned_frame())

    assert metrics["n_control"] == 6
    assert metrics["n_treatment"] == 6
    assert metrics["control_rate"] == pytest.approx(1 / 6)
    assert metrics["treatment_rate"] == pytest.approx(5 / 6)
    assert metrics["lift_pp"] == pytest.approx(66.6666667)
    assert metrics["ci95_lower_pp"] < metrics["lift_pp"] < metrics["ci95_upper_pp"]
    assert metrics["p_value"] < 0.05


def test_mature_economics_uses_assigned_denominators_and_reconciles_net() -> None:
    result = summarize_mature_economics(_assigned_frame(), iterations=100, seed=7)
    by_arm = result["by_arm"].set_index("arm")

    assert by_arm.loc["control", "n_assigned"] == 6
    assert by_arm.loc["treatment", "n_assigned"] == 6
    assert (by_arm["net_revenue_per_user"] == by_arm["gross_revenue_per_user"] - by_arm["discount_cost_per_user"]).all()
    assert result["incremental"]["incremental_net_revenue_per_user"] == pytest.approx(
        by_arm.loc["treatment", "net_revenue_per_user"] - by_arm.loc["control", "net_revenue_per_user"]
    )


def test_mature_economics_rejects_nonreconciling_net_revenue() -> None:
    bad = _assigned_frame()
    bad.loc[0, "net_revenue_180d"] = 99

    with pytest.raises(ValueError, match="net revenue must equal"):
        summarize_mature_economics(bad, iterations=20)


def test_bootstrap_is_fixed_seed_reproducible() -> None:
    frame = _assigned_frame()
    first = bootstrap_incremental_net_revenue(frame, iterations=200, seed=42)
    second = bootstrap_incremental_net_revenue(frame, iterations=200, seed=42)

    assert first == second
    assert first["ci95_lower"] <= first["incremental_net_revenue_per_user"] <= first["ci95_upper"]


def test_early_risk_is_descriptive_and_rejects_mature_or_latent_columns() -> None:
    summary = summarize_early_risk(_early_frame())
    reads = summary["by_arm"]

    assert reads.loc[(reads["read"] == "borrowed_risk_read") & (reads["arm"] == "control"), "n_read"].item() == 1
    assert "Descriptive early-risk" in summary["recommendation"]
    for forbidden in ("net_revenue_180d", "latent_response_type"):
        leaky = _early_frame().assign(**{forbidden: 0})
        with pytest.raises(ValueError, match="exclude long-term or latent"):
            summarize_early_risk(leaky)


def test_category_readouts_require_both_arms_per_category() -> None:
    frame = _assigned_frame()
    frame.loc[(frame["primary_category"] == "a") & (frame["group"] == "treatment"), "primary_category"] = "b"

    with pytest.raises(ValueError, match="must contain both experiment arms"):
        summarize_category_readouts(frame, iterations=20)


def test_category_readouts_have_sane_intervals_and_separate_evidence_from_action() -> None:
    result = summarize_category_readouts(_assigned_frame(), iterations=100, seed=13)

    assert set(result["primary_category"]) == {"a", "b"}
    assert (result["n_control"] > 0).all() and (result["n_treatment"] > 0).all()
    assert (result["conversion_ci95_lower_pp"] <= result["conversion_lift_pp"]).all()
    assert (result["conversion_lift_pp"] <= result["conversion_ci95_upper_pp"]).all()
    assert set(result["stakeholder_action"]).issubset(
        {
            "Scale candidate",
            "Continue measurement / investigate offer economics",
            "Continue measurement / investigate conversion",
            "Continue measurement",
            "Stop / redesign candidate",
        }
    )
    assert result["evidence_status"].str.len().gt(0).all()


@pytest.mark.parametrize(
    ("conversion_lower", "conversion_upper", "economics_lower", "economics_upper", "expected"),
    [
        (1, 3, 2, 5, ("Conversion-positive; economics-positive", "Scale candidate")),
        (1, 3, -2, 1, ("Conversion-positive; economics uncertain", "Continue measurement / investigate offer economics")),
        (1, 3, -5, 0, ("Conversion-positive; economics non-positive", "Continue measurement / investigate offer economics")),
        (-1, 3, 2, 5, ("Conversion uncertain; economics-positive", "Continue measurement / investigate conversion")),
        (-1, 3, -2, 1, ("Conversion uncertain; economics uncertain", "Continue measurement")),
        (-1, 3, -5, 0, ("Conversion uncertain; economics non-positive", "Continue measurement / investigate offer economics")),
        (-4, 0, 2, 5, ("Conversion non-positive; economics-positive", "Continue measurement / investigate conversion")),
        (-4, 0, -2, 1, ("Conversion non-positive; economics uncertain", "Continue measurement / investigate conversion")),
        (-4, 0, -5, 0, ("Conversion non-positive; economics non-positive", "Stop / redesign candidate")),
    ],
)
def test_category_evidence_action_mapping(
    conversion_lower: float,
    conversion_upper: float,
    economics_lower: float,
    economics_upper: float,
    expected: tuple[str, str],
) -> None:
    from src.stakeholder_metrics import _category_evidence_action

    assert _category_evidence_action(conversion_lower, conversion_upper, economics_lower, economics_upper) == expected
