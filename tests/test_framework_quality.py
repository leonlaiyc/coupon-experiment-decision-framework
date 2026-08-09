"""Regression tests for experiment-readiness and temporal-boundary fixes."""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest import derive_post_period_orders
from src.decision_tree import _check_sample_ratio, gate0_data_quality, gate4_borrowed_risk_read
from src.monitoring import validate_monitoring_schema
from src.signals import add_derived_signals


def test_discount_dependency_is_comparable_across_randomized_arms() -> None:
    frame = pd.DataFrame(
        {
            "repeat_visits_14d": [1, 2, 3],
            "browse_sessions_14d": [1, 2, 3],
            "product_views_14d": [2, 4, 6],
            "cart_adds_14d": [0, 1, 2],
            "discount_page_views_14d": [0, 1, 3],
            "coupon_used": [0, 0, 0],
            "coupon_received": [0, 0, 0],
            "made_first_purchase_30d": [0, 1, 1],
            "days_to_first_purchase": [pd.NA, 10, 5],
        }
    )
    redeemed = frame.copy()
    redeemed["coupon_used"] = [0, 1, 1]
    redeemed["coupon_received"] = [1, 1, 1]

    base = add_derived_signals(frame)["discount_dependency"]
    changed = add_derived_signals(redeemed)["discount_dependency"]
    pd.testing.assert_series_equal(base, changed)

    # The same observed discount behavior receives the same score regardless
    # of randomized arm or coupon receipt/use fields.
    mirrored = pd.concat(
        [
            frame.assign(group="control"),
            frame.assign(group="treatment", coupon_received=1, coupon_used=[0, 1, 1]),
        ],
        ignore_index=True,
    )
    scored = add_derived_signals(mirrored)
    pd.testing.assert_series_equal(
        scored.loc[:2, "discount_dependency"].reset_index(drop=True),
        scored.loc[3:, "discount_dependency"].reset_index(drop=True),
    )


def test_gate4_is_a_descriptive_purchaser_conditioned_diagnostic() -> None:
    frame = pd.DataFrame(
        {
            "group": ["control"] * 4 + ["treatment"] * 4,
            "made_first_purchase_30d": [1, 0, 1, 0, 1, 1, 0, 0],
            "borrowed_risk_read": ["high", "high", "low", "high", "high", "high", "low", "low"],
        }
    )

    result = gate4_borrowed_risk_read(frame)

    assert result.passed is True
    assert result.metrics["treat_high_share"] == 1.0
    assert result.metrics["control_high_share"] == 0.5
    assert result.metrics["delta_pp"] == 50.0
    assert "purchaser-conditioned descriptive diagnostic" in result.summary
    assert "not a causal treatment effect" in result.summary


def test_sample_ratio_requires_statistical_balance() -> None:
    frame = pd.DataFrame({"group": ["control"] * 5_100 + ["treatment"] * 4_900})
    result = _check_sample_ratio(frame)
    assert result.passed is False
    assert "balanced=False" in result.detail


def test_gate_zero_reports_missing_columns_instead_of_crashing() -> None:
    result = gate0_data_quality(
        pd.DataFrame({"user_id": [1, 2], "group": ["control", "treatment"]})
    )
    assert result.passed is False
    assert any("missing" in check.detail for check in result.checks)


def test_post_period_orders_must_be_explicit() -> None:
    with pytest.raises(ValueError, match="orders_31_180d"):
        derive_post_period_orders(
            pd.DataFrame({"orders_180d": [2], "made_first_purchase_30d": [1]})
        )

    result = derive_post_period_orders(pd.DataFrame({"orders_31_180d": [3]}))
    assert result.loc[0, "post_period_orders_31_180d"] == 3


def _monitoring_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "period": [1, 1],
            "strategy_version": ["v1", "v1"],
            "group": ["treatment", "holdout"],
            "first_purchase_rate": [0.24, 0.18],
            "quality_read": [0.40, 0.45],
            "borrowed_risk_read": [0.20, 0.18],
            "discount_dependency_read": [0.35, 0.20],
            "realized_ltv": [45.0, 42.0],
            "repeat_purchase_rate": [0.30, 0.28],
        }
    )


def test_monitoring_readiness_validates_values_and_both_arms() -> None:
    valid = _monitoring_frame()
    assert validate_monitoring_schema(valid).monitoring_ready is True

    categorical = valid.copy()
    categorical["quality_read"] = ["high", "medium"]
    check = validate_monitoring_schema(categorical)
    assert check.monitoring_ready is False
    assert any("quality_read" in item for item in check.invalid_fields)

    treatment_only = valid.iloc[[0]].copy()
    check = validate_monitoring_schema(treatment_only)
    assert check.monitoring_ready is False
    assert any("treatment and holdout" in item for item in check.invalid_fields)
