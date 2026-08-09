"""Parity tests for the experiment-aware DuckDB analytical layer."""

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
    assert set(analysis["experiment_id"]) == {"EXP-001", "EXP-002", "EXP-003"}


def test_sql_python_parity_covers_conversion_and_rolling_economics() -> None:
    _, _, reconciliation = _outputs()
    assert set(reconciliation["status"]) == {"PASS"}
    assert reconciliation.groupby("experiment_id").size().eq(22).all()
    required = {
        "purchases_d7",
        "purchases_d14",
        "purchases_d21",
        "purchases_d30",
        "gross_revenue_d30",
        "gross_revenue_d60",
        "gross_revenue_d90",
        "gross_revenue_d180",
        "net_revenue_d180",
    }
    assert required.issubset(set(reconciliation["check"]))


def test_category_readout_matches_experiment_category_sizes_and_assigned_denominator() -> None:
    analysis, category, _ = _outputs()
    expected = analysis.groupby(["experiment_id", "primary_category"]).size().sort_index()
    actual = (
        category.set_index(["experiment_id", "primary_category"])["n_control"]
        + category.set_index(["experiment_id", "primary_category"])["n_treatment"]
    ).sort_index()
    pd.testing.assert_series_equal(actual, expected, check_names=False, check_dtype=False)
    for row in category.itertuples(index=False):
        cohort = analysis.loc[
            (analysis["experiment_id"] == row.experiment_id)
            & (analysis["primary_category"] == row.primary_category)
        ]
        for arm in ("control", "treatment"):
            assigned = cohort.loc[cohort["group"] == arm]
            assert np.isclose(
                getattr(row, f"{arm}_net_revenue_per_assigned_user_d180"),
                assigned["net_revenue_d180"].mean(),
            )
