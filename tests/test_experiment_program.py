"""DGP, registry, multi-experiment, and temporal-integrity tests."""

from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from src.experiment_program import (
    dgp_validation_summary,
    experiment_registry,
    load_program_config,
    simulate_program,
    validate_temporal_dependencies,
)


def test_program_is_deterministic_with_distinct_independent_cohorts() -> None:
    first = simulate_program(n_users_per_experiment=800)
    second = simulate_program(n_users_per_experiment=800)
    pd.testing.assert_frame_equal(first, second)
    assert first["user_id"].is_unique
    assert first.groupby("experiment_id").size().to_dict() == {
        "EXP-001": 800,
        "EXP-002": 800,
        "EXP-003": 800,
    }


def test_potential_timing_is_coherent_and_mechanisms_are_distinct() -> None:
    program = simulate_program(n_users_per_experiment=1_500)
    control = program["latent_control_first_purchase_day_180d"]
    treatment = program["latent_treatment_first_purchase_day_180d"]
    assert not (control.notna() & treatment.isna()).any()

    validation = dgp_validation_summary(program)
    assert (validation["genuine_incremental_cases"] > 0).all()
    assert (validation["pulled_forward_cases"] > 0).all()
    for horizon in (7, 14, 21, 30, 60, 90, 180):
        assert (
            validation[f"potential_treatment_rate_d{horizon}"]
            >= validation[f"potential_control_rate_d{horizon}"]
        ).all()

    pulled = program.loc[program["latent_timing_type"] == "pulled_forward"]
    assert set(pulled["latent_value_type"]) == {"high_value", "medium_value", "lower_value"}
    assert pulled["latent_control_first_purchase_day_180d"].gt(30).all()
    assert pulled["latent_treatment_first_purchase_day_180d"].le(30).all()


def test_analysis_safe_registry_excludes_dgp_parameters() -> None:
    registry = experiment_registry()
    assert len(registry) == 3
    assert "dgp_parameters" not in registry.columns
    assert registry["decision_policy_version"].eq("bayes-v1").all()


def test_temporal_dependencies_reject_future_evidence() -> None:
    config = load_program_config()
    validate_temporal_dependencies(config)
    leaked = deepcopy(config)
    leaked["experiments"][1]["source_snapshot_day"] = 30
    with pytest.raises(ValueError, match="before .* available|after .* decision point"):
        validate_temporal_dependencies(leaked)

    leaked = deepcopy(config)
    leaked["experiments"][2]["source_snapshot_day"] = 60
    with pytest.raises(ValueError, match="before .* available|after .* decision point"):
        validate_temporal_dependencies(leaked)
