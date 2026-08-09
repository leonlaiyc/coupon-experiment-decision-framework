"""Tests for the primary Beta-Binomial decision engine."""

from __future__ import annotations

import pytest

from src.bayesian_experiment import (
    DecisionPolicy,
    conversion_posterior,
    decide_from_probabilities,
    posterior_parameters,
)


def _policy(**overrides: object) -> DecisionPolicy:
    values = {
        "minimum_users_per_arm": 100,
        "posterior_draws": 50_000,
        "random_seed": 17,
    }
    values.update(overrides)
    return DecisionPolicy(**values)


def test_beta_posterior_parameters_are_successes_and_failures_plus_prior() -> None:
    assert posterior_parameters(30, 100) == (31.0, 71.0)
    assert posterior_parameters(0, 10, prior_alpha=2, prior_beta=3) == (2, 13)
    with pytest.raises(ValueError):
        posterior_parameters(11, 10)


def test_conversion_posterior_is_fixed_seed_reproducible_and_ordered() -> None:
    policy = _policy()
    first = conversion_posterior(
        control_successes=20,
        control_assigned=200,
        treatment_successes=50,
        treatment_assigned=200,
        policy=policy,
        seed=9,
    )
    second = conversion_posterior(
        control_successes=20,
        control_assigned=200,
        treatment_successes=50,
        treatment_assigned=200,
        policy=policy,
        seed=9,
    )
    assert first == second
    assert first["credible_interval_low_pp"] < first["posterior_mean_lift_pp"] < first["credible_interval_high_pp"]
    assert 0 <= first["prob_lift_gt_zero"] <= 1
    assert 0 <= first["prob_lift_gt_practical"] <= 1
    assert first["decision_state"] == "PROCEED CANDIDATE"


def test_strong_null_and_negative_cases_follow_explicit_policy() -> None:
    policy = _policy()
    positive = conversion_posterior(
        control_successes=20,
        control_assigned=200,
        treatment_successes=60,
        treatment_assigned=200,
        policy=policy,
        seed=1,
    )
    null = conversion_posterior(
        control_successes=40,
        control_assigned=200,
        treatment_successes=41,
        treatment_assigned=200,
        policy=policy,
        seed=2,
    )
    negative = conversion_posterior(
        control_successes=70,
        control_assigned=200,
        treatment_successes=30,
        treatment_assigned=200,
        policy=policy,
        seed=3,
    )
    assert positive["decision_state"] == "PROCEED CANDIDATE"
    assert null["decision_state"] == "CONTINUE COLLECTING"
    assert negative["decision_state"] == "FUTILITY / STOP CANDIDATE"


def test_minimum_sample_and_configurable_practical_threshold_logic() -> None:
    policy = _policy(minimum_users_per_arm=500, minimum_practical_lift_pp=2.0)
    assert decide_from_probabilities(
        n_control=499,
        n_treatment=700,
        prob_lift_gt_zero=1.0,
        prob_lift_gt_practical=1.0,
        policy=policy,
    ) == "CONTINUE COLLECTING"
    assert decide_from_probabilities(
        n_control=500,
        n_treatment=500,
        prob_lift_gt_zero=0.99,
        prob_lift_gt_practical=0.96,
        policy=policy,
    ) == "PROCEED CANDIDATE"


def test_treatment_control_label_swap_reverses_posterior_direction() -> None:
    policy = _policy(posterior_draws=100_000)
    original = conversion_posterior(
        control_successes=25,
        control_assigned=200,
        treatment_successes=55,
        treatment_assigned=200,
        policy=policy,
        seed=44,
    )
    swapped = conversion_posterior(
        control_successes=55,
        control_assigned=200,
        treatment_successes=25,
        treatment_assigned=200,
        policy=policy,
        seed=44,
    )
    assert original["posterior_mean_lift_pp"] == pytest.approx(
        -swapped["posterior_mean_lift_pp"], abs=0.08
    )
    assert original["prob_lift_gt_zero"] > 0.99
    assert swapped["prob_lift_gt_zero"] < 0.01
