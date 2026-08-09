"""Parity tests for the executable DuckDB experiment analysis layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.run_sql import ANALYSIS_COLUMNS, CANONICAL_PATH, run_pipeline


def _outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return run_pipeline()


def test_analysis_output_has_one_row_per_assigned_user_and_required_columns() -> None:
    analysis, _, _ = _outputs()
    canonical = pd.read_csv(CANONICAL_PATH)

    assert tuple(analysis.columns) == ANALYSIS_COLUMNS
    assert analysis["user_id"].is_unique
    assert len(analysis) == len(canonical)
    assert analysis["user_id"].tolist() == sorted(canonical["user_id"].tolist())


def test_sql_analysis_matches_python_canonical_overall_metrics() -> None:
    analysis, _, reconciliation = _outputs()
    canonical = pd.read_csv(CANONICAL_PATH)

    assert set(reconciliation["status"]) == {"PASS"}
    for column in (
        "made_first_purchase_30d",
        "coupon_used",
        "orders_180d",
        "gross_revenue_180d",
        "discount_cost_180d",
        "net_revenue_180d",
    ):
        assert np.isclose(analysis[column].sum(), canonical[column].sum())
    sql_rates = analysis.groupby("group")["made_first_purchase_30d"].mean()
    python_rates = canonical.groupby("group")["made_first_purchase_30d"].mean()
    assert np.isclose(sql_rates["treatment"] - sql_rates["control"], python_rates["treatment"] - python_rates["control"])


def test_category_readout_matches_python_category_parity() -> None:
    analysis, category_readout, _ = _outputs()

    expected_sizes = analysis.groupby("primary_category").size().sort_index()
    actual_sizes = (category_readout.set_index("primary_category")["n_control"] + category_readout.set_index("primary_category")["n_treatment"]).sort_index()
    pd.testing.assert_series_equal(actual_sizes, expected_sizes, check_names=False, check_dtype=False)
    for category, frame in analysis.groupby("primary_category"):
        result = category_readout.loc[category_readout["primary_category"] == category].iloc[0]
        for arm in ("control", "treatment"):
            assigned = frame.loc[frame["group"] == arm]
            assert result[f"n_{arm}"] == len(assigned)
            assert np.isclose(result[f"{arm}_purchase_rate_30d"], assigned["made_first_purchase_30d"].mean())
            assert np.isclose(
                result[f"{arm}_net_revenue_per_assigned_user_180d"],
                assigned["net_revenue_180d"].mean(),
            )


def test_category_economics_uses_all_assigned_users_as_denominator() -> None:
    analysis, category_readout, _ = _outputs()

    for category, frame in analysis.groupby("primary_category"):
        result = category_readout.loc[category_readout["primary_category"] == category].iloc[0]
        for arm in ("control", "treatment"):
            assigned = frame.loc[frame["group"] == arm]
            expected = assigned["gross_revenue_180d"].sum() / len(assigned)
            assert np.isclose(result[f"{arm}_gross_revenue_per_assigned_user_180d"], expected)
            if (assigned["gross_revenue_180d"] == 0).any():
                purchaser_only = assigned.loc[assigned["gross_revenue_180d"] > 0, "gross_revenue_180d"].mean()
                assert not np.isclose(result[f"{arm}_gross_revenue_per_assigned_user_180d"], purchaser_only)
