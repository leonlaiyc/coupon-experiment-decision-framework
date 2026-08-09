"""Tests for sequential cadence, risk availability, economics, and ledger."""

from __future__ import annotations

import pandas as pd

from src.bayesian_experiment import DecisionPolicy
from src.experiment_program import experiment_registry
from src.program_analysis import (
    build_learning_ledger,
    build_stage3_by_experiment,
    observed_cumulative_conversion,
    rolling_bayesian_economics,
    sequential_conversion_snapshots,
    summarize_early_diagnostics,
)
from src.run_sql import run_pipeline


def _program_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    analysis, _, _ = run_pipeline()
    stage3 = build_stage3_by_experiment(analysis)
    early = summarize_early_diagnostics(stage3)
    policy = DecisionPolicy.from_json()
    snapshots = sequential_conversion_snapshots(analysis, policy=policy, early_diagnostics=early)
    return analysis, stage3, early, snapshots


def test_early_path_excludes_mature_and_latent_fields() -> None:
    _, stage3, _, _ = _program_outputs()
    assert not any("180" in column.lower() for column in stage3.columns)
    assert not any(column.lower().startswith("latent_") for column in stage3.columns)


def test_day14_borrowed_risk_excludes_later_day30_purchasers() -> None:
    _, stage3, _, _ = _program_outputs()
    later_purchasers = stage3.loc[
        stage3["purchased_d14"].eq(0) & stage3["days_to_first_purchase"].notna()
    ]
    assert len(later_purchasers) > 0
    assert later_purchasers["early_timing"].isna().all()
    assert later_purchasers["borrowed_risk_score"].isna().all()


def test_day7_does_not_claim_day14_risk_availability() -> None:
    _, _, _, snapshots = _program_outputs()
    day7 = snapshots.loc[snapshots["snapshot_day"] == 7]
    later = snapshots.loc[snapshots["snapshot_day"] >= 14]
    assert not day7["early_risk_available"].any()
    assert day7["early_risk_status"].eq("NOT YET AVAILABLE").all()
    assert later["early_risk_available"].all()


def test_learning_ledger_records_only_time_available_evidence() -> None:
    _, _, early, snapshots = _program_outputs()
    ledger = build_learning_ledger(experiment_registry(), snapshots, early)
    assert ledger.loc[ledger["snapshot_day"] == 7, "quality_flag"].eq("not available").all()
    assert ledger.loc[ledger["snapshot_day"] >= 14, "quality_flag"].ne("not available").all()
    assert ledger.groupby("experiment_id").size().eq(4).all()
    assert ledger.groupby("experiment_id")["next_experiment_hypothesis"].apply(
        lambda values: values.ne("").sum()
    ).eq(1).all()


def test_rolling_economics_uses_all_assigned_users_at_every_horizon() -> None:
    analysis, _, _, _ = _program_outputs()
    economics = rolling_bayesian_economics(analysis, policy=DecisionPolicy.from_json())
    for row in economics.itertuples(index=False):
        cohort = analysis.loc[analysis["experiment_id"] == row.experiment_id]
        control = cohort.loc[cohort["group"] == "control"]
        treatment = cohort.loc[cohort["group"] == "treatment"]
        assert row.n_control == len(control)
        assert row.n_treatment == len(treatment)
        expected = treatment[f"net_revenue_d{row.horizon_day}"].mean() - control[
            f"net_revenue_d{row.horizon_day}"
        ].mean()
        assert abs(row.delta_net_revenue_per_user - expected) < 0.10


def test_observed_cumulative_conversion_reconciles_sql_horizon_columns() -> None:
    analysis, _, _, _ = _program_outputs()
    cumulative = observed_cumulative_conversion(analysis)
    assert set(cumulative["horizon_day"]) == {7, 14, 21, 30, 60, 90, 180}
    for row in cumulative.itertuples(index=False):
        cohort = analysis.loc[analysis["experiment_id"] == row.experiment_id]
        rates = cohort.groupby("group")[f"purchased_d{row.horizon_day}"].mean()
        assert row.control_rate == rates["control"]
        assert row.treatment_rate == rates["treatment"]
