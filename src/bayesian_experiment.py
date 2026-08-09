"""Transparent Beta-Binomial inference for sequential conversion decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = PROJECT_ROOT / "config" / "decision_policy.json"


@dataclass(frozen=True)
class DecisionPolicy:
    """Editable business decision policy for the simulated program."""

    policy_version: str = "bayes-v1"
    minimum_users_per_arm: int = 500
    minimum_practical_lift_pp: float = 1.0
    probability_proceed: float = 0.95
    probability_futility: float = 0.10
    conversion_prior_alpha: float = 1.0
    conversion_prior_beta: float = 1.0
    posterior_draws: int = 100_000
    economics_draws: int = 5_000
    random_seed: int = 20_260_809

    @classmethod
    def from_json(cls, path: Path = DEFAULT_POLICY_PATH) -> "DecisionPolicy":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def posterior_parameters(
    successes: int,
    assigned: int,
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> tuple[float, float]:
    """Return Beta posterior alpha/beta after binary assigned-user outcomes."""
    if assigned < 0 or successes < 0 or successes > assigned:
        raise ValueError("successes must be between zero and assigned")
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("Beta prior parameters must be positive")
    return prior_alpha + successes, prior_beta + assigned - successes


def decide_from_probabilities(
    *,
    n_control: int,
    n_treatment: int,
    prob_lift_gt_zero: float,
    prob_lift_gt_practical: float,
    policy: DecisionPolicy,
) -> str:
    """Apply the explicit policy; this is evidence state, not rollout automation."""
    if min(n_control, n_treatment) < policy.minimum_users_per_arm:
        return "CONTINUE COLLECTING"
    if prob_lift_gt_practical >= policy.probability_proceed:
        return "PROCEED CANDIDATE"
    if prob_lift_gt_zero <= policy.probability_futility:
        return "FUTILITY / STOP CANDIDATE"
    return "CONTINUE COLLECTING"


def conversion_posterior(
    *,
    control_successes: int,
    control_assigned: int,
    treatment_successes: int,
    treatment_assigned: int,
    policy: DecisionPolicy,
    seed: int,
) -> dict[str, Any]:
    """Draw deterministic conversion posteriors and return decision quantities."""
    c_alpha, c_beta = posterior_parameters(
        control_successes,
        control_assigned,
        prior_alpha=policy.conversion_prior_alpha,
        prior_beta=policy.conversion_prior_beta,
    )
    t_alpha, t_beta = posterior_parameters(
        treatment_successes,
        treatment_assigned,
        prior_alpha=policy.conversion_prior_alpha,
        prior_beta=policy.conversion_prior_beta,
    )
    rng = np.random.default_rng(seed)
    control_draws = rng.beta(c_alpha, c_beta, size=policy.posterior_draws)
    treatment_draws = rng.beta(t_alpha, t_beta, size=policy.posterior_draws)
    lift_draws = (treatment_draws - control_draws) * 100.0
    lower, upper = np.quantile(lift_draws, [0.025, 0.975])
    practical = policy.minimum_practical_lift_pp
    prob_positive = float(np.mean(lift_draws > 0.0))
    prob_practical = float(np.mean(lift_draws > practical))
    state = decide_from_probabilities(
        n_control=control_assigned,
        n_treatment=treatment_assigned,
        prob_lift_gt_zero=prob_positive,
        prob_lift_gt_practical=prob_practical,
        policy=policy,
    )
    return {
        "n_control": control_assigned,
        "n_treatment": treatment_assigned,
        "successes_control": control_successes,
        "successes_treatment": treatment_successes,
        "posterior_alpha_control": c_alpha,
        "posterior_beta_control": c_beta,
        "posterior_alpha_treatment": t_alpha,
        "posterior_beta_treatment": t_beta,
        "posterior_mean_control": float(c_alpha / (c_alpha + c_beta)),
        "posterior_mean_treatment": float(t_alpha / (t_alpha + t_beta)),
        "posterior_mean_lift_pp": float(lift_draws.mean()),
        "credible_interval_low_pp": float(lower),
        "credible_interval_high_pp": float(upper),
        "prob_lift_gt_zero": prob_positive,
        "prob_lift_gt_practical": prob_practical,
        "prob_lift_le_zero": float(1.0 - prob_positive),
        "minimum_practical_lift_pp": practical,
        "decision_state": state,
        "posterior_draws": policy.posterior_draws,
        "seed": seed,
    }
