"""Deterministic Bayesian bootstrap for skewed assigned-user economics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def dirichlet_weights(n_users: int, draws: int, *, seed: int) -> np.ndarray:
    """Return explicit Dirichlet(1,...,1) weights for small tests/examples."""
    if n_users <= 0 or draws <= 0:
        raise ValueError("n_users and draws must be positive")
    return np.random.default_rng(seed).dirichlet(np.ones(n_users), size=draws)


def bayesian_bootstrap_difference(
    assigned: pd.DataFrame,
    *,
    value_columns: tuple[str, ...] = ("gross_revenue", "discount_cost", "net_revenue"),
    group_col: str = "group",
    draws: int = 5_000,
    seed: int = 20_260_809,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Estimate treatment-control mean differences with Dirichlet weights.

    Every assigned user remains in the arm distribution, including zero-value
    users. Gamma(1,1) weights normalized by row are equivalent to draws from
    Dirichlet(1,...,1), while batching avoids a large in-memory weight matrix.
    """
    missing = [column for column in (group_col, *value_columns) if column not in assigned]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if assigned[list(value_columns)].isna().any().any():
        raise ValueError("Economics values must be populated for every assigned user")
    arms = {}
    for arm in ("control", "treatment"):
        matrix = assigned.loc[assigned[group_col] == arm, list(value_columns)].to_numpy(float)
        if len(matrix) == 0:
            raise ValueError("Both control and treatment arms are required")
        arms[arm] = matrix

    rng = np.random.default_rng(seed)
    posterior = {
        arm: np.empty((draws, len(value_columns)), dtype=float)
        for arm in ("control", "treatment")
    }
    for start in range(0, draws, batch_size):
        stop = min(start + batch_size, draws)
        size = stop - start
        for arm in ("control", "treatment"):
            values = arms[arm]
            weights = rng.exponential(1.0, size=(size, len(values)))
            weights /= weights.sum(axis=1, keepdims=True)
            posterior[arm][start:stop] = weights @ values

    differences = posterior["treatment"] - posterior["control"]
    metrics: dict[str, Any] = {}
    for index, column in enumerate(value_columns):
        samples = differences[:, index]
        lower, upper = np.quantile(samples, [0.025, 0.975])
        metrics[column] = {
            "control_mean": float(arms["control"][:, index].mean()),
            "treatment_mean": float(arms["treatment"][:, index].mean()),
            "posterior_mean_delta": float(samples.mean()),
            "credible_interval_low": float(lower),
            "credible_interval_high": float(upper),
            "prob_delta_gt_zero": float(np.mean(samples > 0.0)),
        }
    return {
        "n_control": len(arms["control"]),
        "n_treatment": len(arms["treatment"]),
        "draws": draws,
        "seed": seed,
        "method": "Bayesian bootstrap with Dirichlet(1,...,1) assigned-user weights",
        "metrics": metrics,
    }
