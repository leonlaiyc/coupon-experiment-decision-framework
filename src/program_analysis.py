"""Decision-ready Bayesian outputs for the simulated experiment program."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .bayesian_economics import bayesian_bootstrap_difference
from .bayesian_experiment import DecisionPolicy, conversion_posterior
from .early_read import add_early_read
from .signals import add_derived_signals


CONVERSION_HORIZONS = (7, 14, 21, 30)
ECONOMICS_HORIZONS = (30, 60, 90, 180)
EARLY_COLUMNS = [
    "user_id",
    "experiment_id",
    "group",
    "coupon_received",
    "signup_day",
    "exposure_day",
    "made_first_purchase_30d",
    "purchased_d14",
    "days_to_first_purchase",
    "repeat_visits_14d",
    "browse_sessions_14d",
    "product_views_14d",
    "cart_adds_14d",
    "discount_page_views_14d",
    "coupon_used",
]


def build_stage3_by_experiment(analysis: pd.DataFrame) -> pd.DataFrame:
    """Build early reads separately within each experiment, without mature data."""
    missing = [column for column in EARLY_COLUMNS if column not in analysis]
    if missing:
        raise ValueError(f"Missing early-only fields: {', '.join(missing)}")
    frames = []
    for _, cohort in analysis[EARLY_COLUMNS].groupby("experiment_id", sort=True):
        frames.append(
            add_early_read(
                add_derived_signals(cohort.copy(), purchase_flag="purchased_d14")
            )
        )
    return pd.concat(frames, ignore_index=True)


def summarize_early_diagnostics(stage3: pd.DataFrame) -> pd.DataFrame:
    """Return Day-14 descriptive cohort diagnostics and a cautious risk flag."""
    rows = []
    for experiment_id, frame in stage3.groupby("experiment_id", sort=True):
        result: dict[str, Any] = {"experiment_id": experiment_id, "available_day": 14}
        for read in ("quality_read", "discount_dependency_read"):
            for arm in ("control", "treatment"):
                values = frame.loc[frame["group"] == arm, read].dropna()
                result[f"{read}_{arm}_high_share"] = float((values == "high").mean())
        for arm in ("control", "treatment"):
            purchasers = frame.loc[
                (frame["group"] == arm) & (frame["purchased_d14"] == 1)
            ]
            values = purchasers["borrowed_risk_read"].dropna()
            result[f"borrowed_risk_read_{arm}_high_share"] = float(
                (values == "high").mean()
            )
            result[f"borrowed_risk_read_{arm}_n_purchasers"] = len(values)

        quality_delta = (
            result["quality_read_treatment_high_share"]
            - result["quality_read_control_high_share"]
        )
        dependency_delta = (
            result["discount_dependency_read_treatment_high_share"]
            - result["discount_dependency_read_control_high_share"]
        )
        borrowed_delta = (
            result["borrowed_risk_read_treatment_high_share"]
            - result["borrowed_risk_read_control_high_share"]
        )
        result["quality_flag"] = "weak" if quality_delta <= -0.05 else "mixed"
        result["discount_dependency_flag"] = (
            "elevated"
            if result["discount_dependency_read_treatment_high_share"] >= 0.40
            or dependency_delta >= 0.05
            else "acceptable"
        )
        result["borrowed_risk_flag"] = "high" if borrowed_delta >= 0.05 else "mixed"
        unfavorable = (
            result["quality_flag"] == "weak"
            or result["discount_dependency_flag"] == "elevated"
            or result["borrowed_risk_flag"] == "high"
        )
        result["early_risk_status"] = "UNFAVORABLE" if unfavorable else "MIXED / ACCEPTABLE"
        rows.append(result)
    return pd.DataFrame(rows)


def sequential_conversion_snapshots(
    analysis: pd.DataFrame,
    *,
    policy: DecisionPolicy,
    early_diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """Return D7/D14/D21/D30 posterior evidence for each batch cohort."""
    diagnostics = early_diagnostics.set_index("experiment_id")
    rows = []
    for experiment_index, (experiment_id, cohort) in enumerate(
        analysis.groupby("experiment_id", sort=True)
    ):
        control = cohort.loc[cohort["group"] == "control"]
        treatment = cohort.loc[cohort["group"] == "treatment"]
        for horizon in CONVERSION_HORIZONS:
            posterior = conversion_posterior(
                control_successes=int(control[f"purchased_d{horizon}"].sum()),
                control_assigned=len(control),
                treatment_successes=int(treatment[f"purchased_d{horizon}"].sum()),
                treatment_assigned=len(treatment),
                policy=policy,
                seed=policy.random_seed + experiment_index * 1_000 + horizon,
            )
            state = str(posterior["decision_state"])
            risk_available = horizon >= 14
            risk_status = (
                str(diagnostics.loc[experiment_id, "early_risk_status"])
                if risk_available
                else "NOT YET AVAILABLE"
            )
            if state == "PROCEED CANDIDATE" and risk_status == "UNFAVORABLE":
                state = "RISK-CONSTRAINED PROCEED"
            posterior.update(
                {
                    "experiment_id": experiment_id,
                    "snapshot_day": horizon,
                    "eligible_control": len(control),
                    "eligible_treatment": len(treatment),
                    "early_risk_available": risk_available,
                    "early_risk_status": risk_status,
                    "decision_state": state,
                }
            )
            rows.append(posterior)
    return pd.DataFrame(rows)


def rolling_bayesian_economics(
    analysis: pd.DataFrame,
    *,
    policy: DecisionPolicy,
) -> pd.DataFrame:
    """Return D30/D60/D90/D180 Bayesian assigned-user economics by experiment."""
    rows = []
    for experiment_index, (experiment_id, cohort) in enumerate(
        analysis.groupby("experiment_id", sort=True)
    ):
        for horizon in ECONOMICS_HORIZONS:
            renamed = cohort[
                [
                    "group",
                    f"gross_revenue_d{horizon}",
                    f"discount_cost_d{horizon}",
                    f"net_revenue_d{horizon}",
                ]
            ].rename(
                columns={
                    f"gross_revenue_d{horizon}": "gross_revenue",
                    f"discount_cost_d{horizon}": "discount_cost",
                    f"net_revenue_d{horizon}": "net_revenue",
                }
            )
            result = bayesian_bootstrap_difference(
                renamed,
                draws=policy.economics_draws,
                seed=policy.random_seed + 50_000 + experiment_index * 1_000 + horizon,
            )
            row: dict[str, Any] = {
                "experiment_id": experiment_id,
                "horizon_day": horizon,
                "n_control": result["n_control"],
                "n_treatment": result["n_treatment"],
                "draws": result["draws"],
                "method": result["method"],
            }
            for metric, values in result["metrics"].items():
                row[f"control_{metric}_per_user"] = values["control_mean"]
                row[f"treatment_{metric}_per_user"] = values["treatment_mean"]
                row[f"delta_{metric}_per_user"] = values["posterior_mean_delta"]
                if metric == "net_revenue":
                    row["net_credible_interval_low"] = values["credible_interval_low"]
                    row["net_credible_interval_high"] = values["credible_interval_high"]
                    row["prob_net_revenue_gt_zero"] = values["prob_delta_gt_zero"]
            rows.append(row)
    return pd.DataFrame(rows)


def bayesian_category_readout(
    analysis: pd.DataFrame,
    *,
    policy: DecisionPolicy,
) -> pd.DataFrame:
    """Return exploratory early-prioritization and mature-calibration evidence."""
    rows = []
    grouped = analysis.groupby(["experiment_id", "primary_category"], sort=True)
    for index, ((experiment_id, category), cohort) in enumerate(grouped):
        control = cohort.loc[cohort["group"] == "control"]
        treatment = cohort.loc[cohort["group"] == "treatment"]
        early = conversion_posterior(
            control_successes=int(control["purchased_d14"].sum()),
            control_assigned=len(control),
            treatment_successes=int(treatment["purchased_d14"].sum()),
            treatment_assigned=len(treatment),
            policy=policy,
            seed=policy.random_seed + 100_000 + index,
        )
        conversion = conversion_posterior(
            control_successes=int(control["purchased_d30"].sum()),
            control_assigned=len(control),
            treatment_successes=int(treatment["purchased_d30"].sum()),
            treatment_assigned=len(treatment),
            policy=policy,
            seed=policy.random_seed + 110_000 + index,
        )
        economics_input = cohort[["group", "net_revenue_d180"]].rename(
            columns={"net_revenue_d180": "net_revenue"}
        )
        economics = bayesian_bootstrap_difference(
            economics_input,
            value_columns=("net_revenue",),
            draws=policy.economics_draws,
            seed=policy.random_seed + 120_000 + index,
        )["metrics"]["net_revenue"]

        strong_conversion = conversion["prob_lift_gt_practical"] >= policy.probability_proceed
        economics_promising = economics["prob_delta_gt_zero"] >= 0.80
        economics_nonpositive = economics["prob_delta_gt_zero"] <= 0.20
        if strong_conversion and economics_promising:
            evidence = "Strong conversion evidence; economics promising"
            action = "Selective rollout candidate"
        elif strong_conversion:
            evidence = (
                "Strong conversion evidence; economics non-positive"
                if economics_nonpositive
                else "Strong conversion evidence; economics uncertain"
            )
            action = "Prioritize follow-up test / investigate offer economics"
        elif economics_nonpositive:
            evidence = "Conversion uncertain; economics non-positive"
            action = "Deprioritize for now"
        else:
            evidence = "Evidence still immature"
            action = "Continue measurement"
        rows.append(
            {
                "experiment_id": experiment_id,
                "primary_category": category,
                "n_control": len(control),
                "n_treatment": len(treatment),
                "early_d14_posterior_mean_lift_pp": early["posterior_mean_lift_pp"],
                "early_d14_prob_lift_gt_practical": early["prob_lift_gt_practical"],
                "posterior_mean_lift_pp": conversion["posterior_mean_lift_pp"],
                "credible_interval_low_pp": conversion["credible_interval_low_pp"],
                "credible_interval_high_pp": conversion["credible_interval_high_pp"],
                "prob_lift_gt_zero": conversion["prob_lift_gt_zero"],
                "prob_lift_gt_practical": conversion["prob_lift_gt_practical"],
                "posterior_mean_delta_net_revenue": economics["posterior_mean_delta"],
                "net_credible_interval_low": economics["credible_interval_low"],
                "net_credible_interval_high": economics["credible_interval_high"],
                "prob_delta_net_revenue_gt_zero": economics["prob_delta_gt_zero"],
                "evidence_status": evidence,
                "stakeholder_action": action,
            }
        )
    return pd.DataFrame(rows)


def build_learning_ledger(
    registry: pd.DataFrame,
    snapshots: pd.DataFrame,
    early_diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """Create the auditable record of what was known at each decision point."""
    metadata = registry.set_index("experiment_id")
    diagnostics = early_diagnostics.set_index("experiment_id")
    rows = []
    for snapshot in snapshots.to_dict("records"):
        experiment_id = snapshot["experiment_id"]
        meta = metadata.loc[experiment_id]
        risk_available = bool(snapshot["early_risk_available"])
        rows.append(
            {
                "experiment_id": experiment_id,
                "snapshot_day": snapshot["snapshot_day"],
                "business_question": meta["hypothesis"],
                "posterior_mean_lift_pp": snapshot["posterior_mean_lift_pp"],
                "credible_interval_low_pp": snapshot["credible_interval_low_pp"],
                "credible_interval_high_pp": snapshot["credible_interval_high_pp"],
                "prob_lift_gt_zero": snapshot["prob_lift_gt_zero"],
                "prob_lift_gt_practical": snapshot["prob_lift_gt_practical"],
                "quality_flag": diagnostics.loc[experiment_id, "quality_flag"] if risk_available else "not available",
                "discount_dependency_flag": diagnostics.loc[experiment_id, "discount_dependency_flag"] if risk_available else "not available",
                "borrowed_risk_flag": diagnostics.loc[experiment_id, "borrowed_risk_flag"] if risk_available else "not available",
                "decision_state": snapshot["decision_state"],
                "stakeholder_action": (
                    "Human review: refine or launch the next experiment; no automatic rollout."
                    if snapshot["decision_state"] in ("PROCEED CANDIDATE", "RISK-CONSTRAINED PROCEED")
                    else "Continue collecting or stop only after stakeholder review."
                ),
                "next_experiment_hypothesis": (
                    meta["next_hypothesis"]
                    if int(snapshot["snapshot_day"]) == int(meta["early_decision_day"])
                    else ""
                ),
                "evidence_available_at_time": (
                    f"Conversion through D{snapshot['snapshot_day']}; Day-14 diagnostics"
                    if risk_available
                    else f"Conversion through D{snapshot['snapshot_day']}; diagnostics not yet mature"
                ),
            }
        )
    return pd.DataFrame(rows)


def observed_cumulative_conversion(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for experiment_id, cohort in analysis.groupby("experiment_id", sort=True):
        for horizon in (7, 14, 21, 30, 60, 90, 180):
            control = cohort.loc[cohort["group"] == "control", f"purchased_d{horizon}"]
            treatment = cohort.loc[cohort["group"] == "treatment", f"purchased_d{horizon}"]
            rows.append(
                {
                    "experiment_id": experiment_id,
                    "horizon_day": horizon,
                    "control_rate": float(control.mean()),
                    "treatment_rate": float(treatment.mean()),
                    "treatment_minus_control_pp": float((treatment.mean() - control.mean()) * 100.0),
                }
            )
    return pd.DataFrame(rows)
