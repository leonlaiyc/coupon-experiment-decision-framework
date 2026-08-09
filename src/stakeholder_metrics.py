"""Reusable, transparent summaries for coupon-experiment stakeholders.

The functions in this module deliberately separate early, observable risk reads
from mature 180-day economics.  All effectiveness and economics summaries use
the intent-to-treat population: every assigned user in each arm is retained in
the denominator.  Net revenue is a revenue measure, not profit or ROI.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


CONTROL = "control"
TREATMENT = "treatment"
ARMS = (CONTROL, TREATMENT)
EARLY_READ_COLUMNS = (
    "quality_read",
    "borrowed_risk_read",
    "discount_dependency_read",
)
READ_BANDS = ("low", "medium", "high")
Z_CRIT_95 = 1.96
DEFAULT_BOOTSTRAP_ITERATIONS = 3_000
DEFAULT_BOOTSTRAP_SEED = 20_260_809


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def _validate_arms(df: pd.DataFrame, group_col: str) -> None:
    _require_columns(df, [group_col])
    if df[group_col].isna().any():
        raise ValueError("Every assigned user must have an experiment arm")
    observed = set(df[group_col].dropna().unique())
    unexpected = observed.difference(ARMS)
    if unexpected:
        raise ValueError(f"Unexpected experiment arms: {sorted(unexpected)}")
    missing = [arm for arm in ARMS if not (df[group_col] == arm).any()]
    if missing:
        raise ValueError(f"Both arms are required; missing: {', '.join(missing)}")


def _binary_rates(
    df: pd.DataFrame, group_col: str, outcome_col: str
) -> dict[str, float | int]:
    """Calculate Stage-4-consistent two-arm conversion statistics."""
    _require_columns(df, [group_col, outcome_col])
    _validate_arms(df, group_col)
    values = df[outcome_col]
    if values.isna().any() or not values.isin([0, 1, False, True]).all():
        raise ValueError(f"{outcome_col} must be populated with binary 0/1 values")

    control = df.loc[df[group_col] == CONTROL, outcome_col].astype(float)
    treatment = df.loc[df[group_col] == TREATMENT, outcome_col].astype(float)
    n_control, n_treatment = len(control), len(treatment)
    control_rate, treatment_rate = float(control.mean()), float(treatment.mean())
    lift = treatment_rate - control_rate

    # Match Stage 4: a pooled standard error for the z-test and an unpooled
    # standard error for the approximate two-sided 95% confidence interval.
    pooled = float((control.sum() + treatment.sum()) / (n_control + n_treatment))
    pooled_se = math.sqrt(
        pooled * (1.0 - pooled) * (1.0 / n_control + 1.0 / n_treatment)
    )
    z_stat = lift / pooled_se if pooled_se > 0 else 0.0
    unpooled_se = math.sqrt(
        control_rate * (1.0 - control_rate) / n_control
        + treatment_rate * (1.0 - treatment_rate) / n_treatment
    )
    return {
        "n_control": n_control,
        "n_treatment": n_treatment,
        "control_rate": control_rate,
        "treatment_rate": treatment_rate,
        "lift": lift,
        "lift_pp": lift * 100.0,
        "z_stat": z_stat,
        "p_value": math.erfc(abs(z_stat) / math.sqrt(2.0)),
        "ci95_lower": lift - Z_CRIT_95 * unpooled_se,
        "ci95_upper": lift + Z_CRIT_95 * unpooled_se,
        "ci95_lower_pp": (lift - Z_CRIT_95 * unpooled_se) * 100.0,
        "ci95_upper_pp": (lift + Z_CRIT_95 * unpooled_se) * 100.0,
    }


def summarize_effectiveness(
    assigned: pd.DataFrame,
    *,
    group_col: str = "group",
    outcome_col: str = "made_first_purchase_30d",
) -> dict[str, float | int]:
    """Summarize 30-day ITT effectiveness for all assigned users.

    The z-test uses a pooled two-proportion standard error, and the 95% lift
    interval uses an unpooled standard error, consistent with Stage 4.
    """
    return _binary_rates(assigned, group_col, outcome_col)


def _early_input_is_safe(stage3: pd.DataFrame) -> None:
    """Reject inputs that could leak mature or simulated latent information."""
    forbidden = [
        str(column)
        for column in stage3.columns
        if "180d" in str(column).lower()
        or "realized_ltv" in str(column).lower()
        or str(column).lower().startswith("latent_")
    ]
    if forbidden:
        raise ValueError(
            "Early-risk input must exclude long-term or latent columns: "
            + ", ".join(forbidden)
        )


def summarize_early_risk(
    stage3: pd.DataFrame, *, group_col: str = "group"
) -> dict[str, Any]:
    """Return arm-level Stage-3 read shares without using mature outcomes.

    Pass a deliberately early-only subset of Stage-3 output.  Inputs containing
    180-day or latent columns are rejected so that this summary cannot quietly
    consume information unavailable at Day 30.
    """
    _require_columns(stage3, [group_col, *EARLY_READ_COLUMNS])
    _validate_arms(stage3, group_col)
    _early_input_is_safe(stage3)
    rows: list[dict[str, Any]] = []
    for read_col in EARLY_READ_COLUMNS:
        valid = stage3[read_col].dropna()
        if not valid.isin(READ_BANDS).all():
            raise ValueError(f"{read_col} must contain only {READ_BANDS} or missing values")
        for arm in ARMS:
            arm_reads = stage3.loc[stage3[group_col] == arm, read_col].dropna()
            n_read = len(arm_reads)
            row: dict[str, Any] = {
                "read": read_col,
                "arm": arm,
                "n_assigned": int((stage3[group_col] == arm).sum()),
                "n_read": n_read,
            }
            for band in READ_BANDS:
                row[f"{band}_share"] = float((arm_reads == band).mean()) if n_read else float("nan")
            rows.append(row)
    return {
        "by_arm": pd.DataFrame(rows),
        "recommendation": (
            "Descriptive early-risk read only; review it with the decision "
            "framework and mature ITT economics before any rollout decision."
        ),
    }


def _validate_revenue_equation(
    assigned: pd.DataFrame,
    gross_col: str,
    discount_col: str,
    net_col: str,
) -> None:
    _require_columns(assigned, [gross_col, discount_col, net_col])
    revenue = assigned[[gross_col, discount_col, net_col]]
    if revenue.isna().any().any():
        raise ValueError("Mature revenue fields must be populated for every assigned user")
    if not np.isfinite(revenue.to_numpy(dtype=float)).all():
        raise ValueError("Mature revenue fields must be finite")
    if not np.allclose(
        assigned[net_col].to_numpy(dtype=float),
        assigned[gross_col].to_numpy(dtype=float) - assigned[discount_col].to_numpy(dtype=float),
    ):
        raise ValueError("net revenue must equal gross revenue minus discount cost")


def bootstrap_incremental_net_revenue(
    assigned: pd.DataFrame,
    *,
    group_col: str = "group",
    net_col: str = "net_revenue_180d",
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Bootstrap the treatment-minus-control net-revenue-per-user difference.

    Users are independently resampled with replacement inside each randomized
    arm.  The supplied fixed seed makes identical inputs reproducible.
    """
    _require_columns(assigned, [group_col, net_col])
    _validate_arms(assigned, group_col)
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if assigned[net_col].isna().any() or not np.isfinite(assigned[net_col].to_numpy(dtype=float)).all():
        raise ValueError("net revenue must be finite for every assigned user")
    control = assigned.loc[assigned[group_col] == CONTROL, net_col].to_numpy(dtype=float)
    treatment = assigned.loc[assigned[group_col] == TREATMENT, net_col].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(iterations, dtype=float)
    batch_size = min(128, iterations)
    for start in range(0, iterations, batch_size):
        stop = min(start + batch_size, iterations)
        size = stop - start
        treatment_draws = rng.integers(0, len(treatment), size=(size, len(treatment)))
        control_draws = rng.integers(0, len(control), size=(size, len(control)))
        draws[start:stop] = treatment[treatment_draws].mean(axis=1) - control[control_draws].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "incremental_net_revenue_per_user": float(treatment.mean() - control.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "iterations": iterations,
        "seed": seed,
    }


def summarize_mature_economics(
    assigned: pd.DataFrame,
    *,
    group_col: str = "group",
    gross_col: str = "gross_revenue_180d",
    discount_col: str = "discount_cost_180d",
    net_col: str = "net_revenue_180d",
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarize mature ITT revenue per assigned user and bootstrap uncertainty.

    ``net_revenue`` is gross revenue less discount cost; it is not profit or ROI.
    """
    _require_columns(assigned, [group_col])
    _validate_arms(assigned, group_col)
    _validate_revenue_equation(assigned, gross_col, discount_col, net_col)
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_data = assigned.loc[assigned[group_col] == arm]
        rows.append(
            {
                "arm": arm,
                "n_assigned": len(arm_data),
                "gross_revenue_per_user": float(arm_data[gross_col].mean()),
                "discount_cost_per_user": float(arm_data[discount_col].mean()),
                "net_revenue_per_user": float(arm_data[net_col].mean()),
            }
        )
    by_arm = pd.DataFrame(rows)
    control = by_arm.loc[by_arm["arm"] == CONTROL].iloc[0]
    treatment = by_arm.loc[by_arm["arm"] == TREATMENT].iloc[0]
    incremental = {
        f"incremental_{column}": float(treatment[column] - control[column])
        for column in (
            "gross_revenue_per_user",
            "discount_cost_per_user",
            "net_revenue_per_user",
        )
    }
    uncertainty = bootstrap_incremental_net_revenue(
        assigned, group_col=group_col, net_col=net_col, iterations=iterations, seed=seed
    )
    return {"by_arm": by_arm, "incremental": incremental, "net_revenue_bootstrap": uncertainty}


def _category_evidence_action(
    conversion_lower_pp: float,
    conversion_upper_pp: float,
    economics_lower: float,
    economics_upper: float,
) -> tuple[str, str]:
    """Separate interval evidence from the cautious stakeholder action."""
    conversion_status = (
        "positive"
        if conversion_lower_pp > 0
        else "non-positive"
        if conversion_upper_pp <= 0
        else "uncertain"
    )
    economics_status = (
        "positive"
        if economics_lower > 0
        else "non-positive"
        if economics_upper <= 0
        else "uncertain"
    )
    conversion_labels = {
        "positive": "Conversion-positive",
        "uncertain": "Conversion uncertain",
        "non-positive": "Conversion non-positive",
    }
    economics_labels = {
        "positive": "economics-positive",
        "uncertain": "economics uncertain",
        "non-positive": "economics non-positive",
    }
    evidence = f"{conversion_labels[conversion_status]}; {economics_labels[economics_status]}"

    if conversion_status == "positive" and economics_status == "positive":
        return evidence, "Scale candidate"
    if conversion_status == "non-positive" and economics_status == "non-positive":
        return evidence, "Stop / redesign candidate"
    if economics_status == "positive":
        return evidence, "Continue measurement / investigate conversion"
    if conversion_status == "positive" or economics_status == "non-positive":
        return evidence, "Continue measurement / investigate offer economics"
    if conversion_status == "non-positive":
        return evidence, "Continue measurement / investigate conversion"
    return evidence, "Continue measurement"


def summarize_category_readouts(
    assigned: pd.DataFrame,
    *,
    category_col: str = "primary_category",
    group_col: str = "group",
    outcome_col: str = "made_first_purchase_30d",
    gross_col: str = "gross_revenue_180d",
    discount_col: str = "discount_cost_180d",
    net_col: str = "net_revenue_180d",
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Return category-specific ITT conversion and mature net-revenue readouts.

    Every category must contain both arms. Evidence labels are kept separate
    from suggested stakeholder actions; neither is an automatic rollout rule.
    """
    _require_columns(assigned, [category_col, group_col, outcome_col])
    _validate_arms(assigned, group_col)
    if assigned[category_col].isna().any():
        raise ValueError("primary categories must be populated for every assigned user")
    _validate_revenue_equation(assigned, gross_col, discount_col, net_col)
    rows: list[dict[str, Any]] = []
    for index, category in enumerate(sorted(assigned[category_col].unique(), key=str)):
        subset = assigned.loc[assigned[category_col] == category]
        try:
            conversion = _binary_rates(subset, group_col, outcome_col)
        except ValueError as error:
            raise ValueError(f"Category {category!r} must contain both experiment arms") from error
        economics = bootstrap_incremental_net_revenue(
            subset,
            group_col=group_col,
            net_col=net_col,
            iterations=iterations,
            seed=seed + index,
        )
        row = {
            category_col: category,
            "n_control": conversion["n_control"],
            "n_treatment": conversion["n_treatment"],
            "control_rate": conversion["control_rate"],
            "treatment_rate": conversion["treatment_rate"],
            "conversion_lift_pp": conversion["lift_pp"],
            "conversion_ci95_lower_pp": conversion["ci95_lower_pp"],
            "conversion_ci95_upper_pp": conversion["ci95_upper_pp"],
            "control_net_revenue_per_user": float(subset.loc[subset[group_col] == CONTROL, net_col].mean()),
            "treatment_net_revenue_per_user": float(subset.loc[subset[group_col] == TREATMENT, net_col].mean()),
            "incremental_net_revenue_per_user": economics["incremental_net_revenue_per_user"],
            "net_revenue_ci95_lower": economics["ci95_lower"],
            "net_revenue_ci95_upper": economics["ci95_upper"],
        }
        evidence_status, stakeholder_action = _category_evidence_action(
            float(row["conversion_ci95_lower_pp"]),
            float(row["conversion_ci95_upper_pp"]),
            float(row["net_revenue_ci95_lower"]),
            float(row["net_revenue_ci95_upper"]),
        )
        row["evidence_status"] = evidence_status
        row["stakeholder_action"] = stakeholder_action
        rows.append(row)
    return pd.DataFrame(rows)
