"""Tests for assigned-user Bayesian bootstrap economics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.bayesian_economics import bayesian_bootstrap_difference, dirichlet_weights


def test_dirichlet_weights_are_deterministic_and_sum_to_one() -> None:
    first = dirichlet_weights(4, 10, seed=3)
    second = dirichlet_weights(4, 10, seed=3)
    assert np.array_equal(first, second)
    assert np.allclose(first.sum(axis=1), 1.0)


def test_bayesian_bootstrap_uses_all_assigned_users_and_correct_direction() -> None:
    frame = pd.DataFrame(
        {
            "group": ["control"] * 4 + ["treatment"] * 4,
            "net_revenue": [0.0, 0.0, 0.0, 4.0, 0.0, 8.0, 8.0, 8.0],
        }
    )
    result = bayesian_bootstrap_difference(
        frame,
        value_columns=("net_revenue",),
        draws=4_000,
        seed=12,
    )
    metric = result["metrics"]["net_revenue"]
    assert metric["control_mean"] == 1.0
    assert metric["treatment_mean"] == 6.0
    assert metric["posterior_mean_delta"] == pytest.approx(5.0, abs=0.15)
    assert metric["prob_delta_gt_zero"] > 0.95


def test_zero_difference_is_uncertain_and_reproducible() -> None:
    frame = pd.DataFrame(
        {"group": ["control"] * 3 + ["treatment"] * 3, "net_revenue": [0, 2, 4, 0, 2, 4]}
    )
    first = bayesian_bootstrap_difference(frame, value_columns=("net_revenue",), draws=2_000, seed=5)
    second = bayesian_bootstrap_difference(frame, value_columns=("net_revenue",), draws=2_000, seed=5)
    assert first == second
    probability = first["metrics"]["net_revenue"]["prob_delta_gt_zero"]
    assert 0.40 < probability < 0.60
