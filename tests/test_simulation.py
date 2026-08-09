"""Tests for the seeded canonical coupon experiment simulation."""

from __future__ import annotations

import pandas as pd

from src.simulate import CATEGORY_SCENARIOS, simulate


def test_simulation_is_deterministic_and_preserves_ltv_definition() -> None:
    first = simulate()
    second = simulate()

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 10_000
    assert (first["realized_ltv_180d"] == first["net_revenue_180d"]).all()


def test_categories_are_pre_treatment_and_randomized_across_arms() -> None:
    df = simulate()
    expected_categories = set(CATEGORY_SCENARIOS)
    arm_counts = df.groupby(["primary_category", "group"]).size().unstack(fill_value=0)

    assert set(df["primary_category"]) == expected_categories
    assert set(arm_counts.columns) == {"control", "treatment"}
    assert (arm_counts >= 100).all().all()

    treatment_share_by_category = arm_counts["treatment"] / arm_counts.sum(axis=1)
    assert treatment_share_by_category.between(0.45, 0.55).all()
    assert (df["coupon_received"] == (df["group"] == "treatment").astype(int)).all()


def test_category_scenarios_change_outcomes_without_clean_separation() -> None:
    df = simulate()
    category_summary = df.groupby("primary_category").agg(
        purchase_rate=("made_first_purchase_30d", "mean"),
        mean_aov=("gross_revenue_180d", lambda values: values[values.gt(0)].mean()),
        discount_rate=("discount_page_views_14d", "mean"),
    )

    assert category_summary["purchase_rate"].nunique() > 1
    assert category_summary["mean_aov"].nunique() > 1
    assert category_summary["discount_rate"].nunique() > 1
    assert df.groupby("primary_category")["made_first_purchase_30d"].mean().between(0.10, 0.32).all()


def test_post_period_orders_are_explicit_and_reconcile() -> None:
    df = simulate()
    assert (df["orders_31_180d"] >= 0).all()
    assert (
        df["orders_180d"]
        == df["made_first_purchase_30d"] + df["orders_31_180d"]
    ).all()
