"""Coherent deterministic DGP and registry for a three-wave experiment program.

Potential first-purchase timing is generated before randomized assignment.
Only the assigned-arm outcome enters raw analytical tables; potential outcomes
and mechanism labels remain simulation-validation fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIO_PATH = PROJECT_ROOT / "config" / "experiment_scenarios.json"
CANONICAL_PATH = PROJECT_ROOT / "data" / "simulated_coupon_experiment.csv"
N_USERS_PER_EXPERIMENT = 6_000
PROGRAM_SEED = 42

CATEGORY_SCENARIOS = {
    "apparel": {"share": 0.22, "aov_multiplier": 0.90, "discount_multiplier": 1.15, "incremental_multiplier": 1.12},
    "beauty": {"share": 0.20, "aov_multiplier": 0.85, "discount_multiplier": 1.05, "incremental_multiplier": 0.92},
    "home": {"share": 0.20, "aov_multiplier": 1.10, "discount_multiplier": 0.85, "incremental_multiplier": 0.95},
    "electronics": {"share": 0.18, "aov_multiplier": 1.35, "discount_multiplier": 0.75, "incremental_multiplier": 0.82},
    "grocery": {"share": 0.20, "aov_multiplier": 0.70, "discount_multiplier": 1.25, "incremental_multiplier": 1.18},
}


def load_program_config(path: Path = SCENARIO_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def experiment_registry(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return the analysis-safe registry with simulation parameters removed."""
    config = config or load_program_config()
    rows = []
    for scenario in config["experiments"]:
        rows.append({key: value for key, value in scenario.items() if key != "dgp_parameters"})
    return pd.DataFrame(rows)


def validate_temporal_dependencies(config: dict[str, Any] | None = None) -> None:
    """Reject experiment designs that cite evidence unavailable at launch."""
    config = config or load_program_config()
    by_id = {row["experiment_id"]: row for row in config["experiments"]}
    for scenario in config["experiments"]:
        source_id = scenario["source_experiment_id"]
        snapshot_day = scenario["source_snapshot_day"]
        if source_id is None:
            if snapshot_day is not None:
                raise ValueError("A source snapshot requires a source experiment")
            continue
        if source_id not in by_id:
            raise ValueError(f"Unknown source experiment: {source_id}")
        source = by_id[source_id]
        available_calendar_day = int(source["start_day"]) + int(snapshot_day)
        if available_calendar_day > int(scenario["start_day"]):
            raise ValueError(
                f"{scenario['experiment_id']} launches before {source_id} D{snapshot_day} is available"
            )
        if int(snapshot_day) > int(source["early_decision_day"]):
            raise ValueError(
                f"{scenario['experiment_id']} design uses evidence after {source_id}'s documented decision point"
            )


def _nullable_days(values: np.ndarray) -> pd.arrays.IntegerArray:
    result = pd.array(values, dtype="Int64")
    result[np.asarray(values) < 0] = pd.NA
    return result


def simulate_experiment(
    scenario: dict[str, Any],
    *,
    seed: int,
    n_users: int = N_USERS_PER_EXPERIMENT,
    user_id_start: int = 1,
) -> pd.DataFrame:
    """Simulate one independent batch cohort with coherent potential timing."""
    rng = np.random.default_rng(seed)
    dgp = scenario["dgp_parameters"]
    user_id = np.arange(user_id_start, user_id_start + n_users)

    target_categories = set(scenario["target_categories"])
    eligible_categories = [name for name in CATEGORY_SCENARIOS if name in target_categories]
    shares = np.array([CATEGORY_SCENARIOS[name]["share"] for name in eligible_categories], dtype=float)
    shares /= shares.sum()
    primary_category = rng.choice(eligible_categories, size=n_users, p=shares)

    # Independent latent dimensions: response, timing, value quality, discount
    # sensitivity. No single persona bundles these mechanisms together.
    sure_share = float(dgp["sure_thing_share"])
    incremental_base = float(dgp["genuine_incremental_share"])
    incremental_probability = np.array(
        [incremental_base * CATEGORY_SCENARIOS[name]["incremental_multiplier"] for name in primary_category]
    )
    draw = rng.random(n_users)
    is_sure_thing = draw < sure_share
    is_incremental = (~is_sure_thing) & (draw < sure_share + incremental_probability)
    latent_response_type = np.where(
        is_sure_thing,
        "sure_thing",
        np.where(is_incremental, "genuine_incremental", "no_response"),
    )

    pulled_probability = float(dgp["pulled_forward_share_within_sure_thing"])
    is_pulled_forward = is_sure_thing & (rng.random(n_users) < pulled_probability)
    latent_timing_type = np.where(is_pulled_forward, "pulled_forward", "normal_timing")
    latent_value_type = rng.choice(
        ["high_value", "medium_value", "lower_value"],
        size=n_users,
        p=[0.28, 0.42, 0.30],
    )
    latent_discount_sensitivity = rng.beta(2.0, 2.0, size=n_users)

    # Potential first-purchase days. Pointwise, pulled-forward demand changes
    # timing but not 180-day incidence; genuine incrementality changes incidence.
    control_day = np.full(n_users, -1, dtype=int)
    treatment_day = np.full(n_users, -1, dtype=int)
    normal_sure = is_sure_thing & ~is_pulled_forward
    normal_days = np.clip(np.ceil(rng.exponential(32.0, size=n_users)).astype(int) + 1, 2, 180)
    control_day[normal_sure] = normal_days[normal_sure]
    treatment_day[normal_sure] = np.maximum(
        1,
        normal_days[normal_sure] - rng.integers(0, 4, size=int(normal_sure.sum())),
    )
    control_day[is_pulled_forward] = rng.integers(35, 101, size=int(is_pulled_forward.sum()))
    treatment_day[is_pulled_forward] = rng.integers(3, 22, size=int(is_pulled_forward.sum()))
    treatment_day[is_incremental] = rng.integers(4, 31, size=int(is_incremental.sum()))

    # Randomized assignment is drawn only after category and both potential
    # first-purchase outcomes exist. The observed outcome then selects exactly
    # one potential path; the unassigned path remains validation-only.
    group = rng.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    coupon_received = (group == "treatment").astype(int)
    observed_day_values = np.where(group == "treatment", treatment_day, control_day)
    first_purchase_day_180d = _nullable_days(observed_day_values)
    made_first_purchase_30d = ((observed_day_values >= 1) & (observed_day_values <= 30)).astype(int)
    made_first_purchase_31_180d = ((observed_day_values >= 31) & (observed_day_values <= 180)).astype(int)
    days_to_first_purchase = _nullable_days(
        np.where(made_first_purchase_30d == 1, observed_day_values, -1)
    )

    # Early observable behavior. Value quality and discount sensitivity overlap
    # across response/timing types; treatment can legitimately change behavior.
    value_scale = np.select(
        [latent_value_type == "high_value", latent_value_type == "medium_value"],
        [1.5, 1.0],
        default=0.65,
    )
    repeat_visits_14d = rng.poisson(2.2 * value_scale)
    browse_sessions_14d = rng.poisson(3.8 * value_scale)
    product_views_14d = rng.poisson(10.0 * value_scale)
    cart_adds_14d = rng.poisson(1.8 * value_scale)
    category_discount_multiplier = np.array(
        [CATEGORY_SCENARIOS[name]["discount_multiplier"] for name in primary_category]
    )
    discount_lambda = (
        0.4
        + 4.2 * latent_discount_sensitivity * category_discount_multiplier
        + float(dgp["treatment_discount_attention"]) * (group == "treatment")
    )
    discount_page_views_14d = rng.poisson(discount_lambda)

    coupon_use_probability = np.clip(0.25 + 0.70 * latent_discount_sensitivity, 0.05, 0.98)
    coupon_used = np.where(
        (group == "treatment") & (made_first_purchase_30d == 1),
        rng.binomial(1, coupon_use_probability),
        0,
    )
    coupon_face_value = coupon_used * float(scenario["coupon_value"])

    # Long-term value/repeat quality remains separate from response and timing.
    extra_lambda = np.select(
        [latent_value_type == "high_value", latent_value_type == "medium_value"],
        [3.2, 1.7],
        default=0.55,
    )
    repeat_multiplier = np.where(
        group == "treatment",
        float(dgp["treatment_repeat_multiplier"]),
        1.0,
    )
    has_purchase = observed_day_values >= 1
    extra_orders = np.where(has_purchase, rng.poisson(extra_lambda * repeat_multiplier), 0)
    orders_180d = has_purchase.astype(int) + extra_orders
    orders_31_180d = orders_180d - made_first_purchase_30d
    repeat_purchase_180d = (orders_180d >= 2).astype(int)

    category_aov = np.array([CATEGORY_SCENARIOS[name]["aov_multiplier"] for name in primary_category])
    base_aov = np.select(
        [latent_value_type == "high_value", latent_value_type == "medium_value"],
        [62.0, 43.0],
        default=29.0,
    )
    aov = np.maximum(5.0, rng.normal(base_aov * category_aov, base_aov * category_aov * 0.22))
    gross_revenue_180d = np.round(orders_180d * aov, 2)
    ongoing_discount_rate = 0.04 + 0.22 * latent_discount_sensitivity * category_discount_multiplier
    discount_cost_180d = np.round(coupon_face_value + ongoing_discount_rate * gross_revenue_180d, 2)
    net_revenue_180d = np.round(gross_revenue_180d - discount_cost_180d, 2)

    start_day = int(scenario["start_day"])
    return pd.DataFrame(
        {
            # Analysis-safe assigned-user fields.
            "user_id": user_id,
            "experiment_id": scenario["experiment_id"],
            "primary_category": primary_category,
            "group": group,
            "coupon_received": coupon_received,
            "signup_day": start_day - rng.integers(1, 31, size=n_users),
            "exposure_day": start_day,
            "made_first_purchase_30d": made_first_purchase_30d,
            "days_to_first_purchase": days_to_first_purchase,
            "repeat_visits_14d": repeat_visits_14d,
            "browse_sessions_14d": browse_sessions_14d,
            "product_views_14d": product_views_14d,
            "cart_adds_14d": cart_adds_14d,
            "discount_page_views_14d": discount_page_views_14d,
            "coupon_used": coupon_used,
            "coupon_face_value": coupon_face_value,
            # Mature observed outcomes.
            "made_first_purchase_31_180d": made_first_purchase_31_180d,
            "first_purchase_day_180d": first_purchase_day_180d,
            "repeat_purchase_180d": repeat_purchase_180d,
            "orders_180d": orders_180d,
            "orders_31_180d": orders_31_180d,
            "gross_revenue_180d": gross_revenue_180d,
            "discount_cost_180d": discount_cost_180d,
            "net_revenue_180d": net_revenue_180d,
            "realized_ltv_180d": net_revenue_180d,
            # Simulation validation only; excluded from normalized raw tables.
            "latent_response_type": latent_response_type,
            "latent_timing_type": latent_timing_type,
            "latent_value_type": latent_value_type,
            "latent_discount_sensitivity": latent_discount_sensitivity,
            "latent_control_first_purchase_day_180d": _nullable_days(control_day),
            "latent_treatment_first_purchase_day_180d": _nullable_days(treatment_day),
        }
    )


def simulate_program(
    *, seed: int = PROGRAM_SEED, n_users_per_experiment: int = N_USERS_PER_EXPERIMENT
) -> pd.DataFrame:
    """Simulate three independent cohorts and return one canonical dataframe."""
    config = load_program_config()
    validate_temporal_dependencies(config)
    frames = []
    user_start = 1
    for index, scenario in enumerate(config["experiments"]):
        frame = simulate_experiment(
            scenario,
            seed=seed + 10_000 * index,
            n_users=n_users_per_experiment,
            user_id_start=user_start,
        )
        frames.append(frame)
        user_start += n_users_per_experiment
    return pd.concat(frames, ignore_index=True)


def dgp_validation_summary(canonical: pd.DataFrame) -> pd.DataFrame:
    """Return latent-only mechanism counts and potential cumulative incidence."""
    rows = []
    for experiment_id, frame in canonical.groupby("experiment_id", sort=True):
        control_day = frame["latent_control_first_purchase_day_180d"]
        treatment_day = frame["latent_treatment_first_purchase_day_180d"]
        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "genuine_incremental_cases": int(
                (control_day.isna() & treatment_day.notna()).sum()
            ),
            "pulled_forward_cases": int(
                (control_day.gt(30) & treatment_day.le(30)).sum()
            ),
        }
        for horizon in (7, 14, 21, 30, 60, 90, 180):
            row[f"potential_control_rate_d{horizon}"] = float(
                control_day.le(horizon).fillna(False).mean()
            )
            row[f"potential_treatment_rate_d{horizon}"] = float(
                treatment_day.le(horizon).fillna(False).mean()
            )
        rows.append(row)
    return pd.DataFrame(rows)
