"""Simulate a coupon-driven first-purchase experiment.

Generates ~10,000 users randomly split into control / treatment. Each user is
drawn from one of six hidden personas that act as ground truth. Three kinds of
fields are written to the output CSV:

* Observable fields  - available during the experiment (used by Stages 1-4)
* Long-term fields   - only observed after 180 days (used by Stage 5)
* Latent fields      - the hidden ground truth, revealed only for validation

The simulation is tuned to satisfy fixed guardrails on the primary metric:

* control   30d first-purchase rate in 16-20%
* treatment 30d first-purchase rate in 22-26%
* headline lift in +5pp to +7pp

All observable signals are drawn from probability distributions with
overlapping ranges, so no single signal cleanly separates the personas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:  # Supports both ``py src/simulate.py`` and ``from src.simulate import ...``.
    from .raw_tables import reconciliation_summary, write_raw_tables
except ImportError:  # pragma: no cover - exercised by the script entry point
    from raw_tables import reconciliation_summary, write_raw_tables

SEED = 42
N_USERS = 10_000

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "simulated_coupon_experiment.csv"

# Pre-treatment primary-category scenario. Categories deliberately overlap:
# each shifts baseline conversion, treatment responsiveness, AOV, and discount
# propensity, while persona effects and random draws remain the larger sources
# of user-level variation. Values are illustrative simulated assumptions only.
CATEGORY_SCENARIOS = {
    "apparel": {"share": 0.22, "baseline_shift": -0.012, "treatment_response": 1.14, "aov_multiplier": 0.90, "discount_sensitivity": 1.15},
    "beauty": {"share": 0.20, "baseline_shift": 0.006, "treatment_response": 1.04, "aov_multiplier": 0.85, "discount_sensitivity": 1.05},
    "home": {"share": 0.20, "baseline_shift": 0.000, "treatment_response": 0.92, "aov_multiplier": 1.10, "discount_sensitivity": 0.85},
    "electronics": {"share": 0.18, "baseline_shift": -0.005, "treatment_response": 0.82, "aov_multiplier": 1.35, "discount_sensitivity": 0.75},
    "grocery": {"share": 0.20, "baseline_shift": 0.012, "treatment_response": 0.98, "aov_multiplier": 0.70, "discount_sensitivity": 1.25},
}

# Persona ground truth: (response, value, timing, share). Shares sum to 1.0.
PERSONAS = [
    ("persuadable", "high_value", "normal_timing", 0.12),
    ("persuadable", "discount_driven_low_value", "normal_timing", 0.15),
    ("sure_thing", "high_value", "normal_timing", 0.13),
    ("sure_thing", "medium_value", "pulled_forward", 0.12),
    ("persuadable", "discount_driven_low_value", "pulled_forward", 0.18),
    ("lost_cause", "no_value", "no_purchase", 0.30),
]

# 30-day first-purchase probability by response type and arm.
# response_type drives the headline behaviour:
#   persuadable - low in control, much higher in treatment (the real increment)
#   sure_thing  - high in both arms (the coupon adds almost no first-purchase lift)
#   lost_cause  - very low in both arms
FIRST_PURCHASE_RATE = {
    "persuadable": {"control": 0.10, "treatment": 0.216},
    "sure_thing": {"control": 0.516, "treatment": 0.536},
    "lost_cause": {"control": 0.02, "treatment": 0.03},
}

# Conditional probability of a first purchase in Days 31-180 for users who did
# not purchase by Day 30.  The pulled-forward persona has a lower late-purchase
# probability in treatment than control: some demand that would otherwise
# arrive after Day 30 has already been accelerated into the treatment arm's
# Day-30 outcome.  These are mature outcomes and never enter Stages 1-4.
LATE_FIRST_PURCHASE_RATE = {
    "normal_timing": {"control": 0.20, "treatment": 0.20},
    "pulled_forward": {"control": 0.55, "treatment": 0.25},
    "no_purchase": {"control": 0.02, "treatment": 0.02},
}


def _by_value(value: np.ndarray, high: float, medium: float, discount: float, none: float) -> np.ndarray:
    """Map a value_type array onto per-user parameters via np.select."""
    return np.select(
        [
            value == "high_value",
            value == "medium_value",
            value == "discount_driven_low_value",
            value == "no_value",
        ],
        [high, medium, discount, none],
        default=medium,
    )


def simulate(seed: int = SEED, n_users: int = N_USERS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Pre-treatment categories and assignment --------------------------
    user_id = np.arange(1, n_users + 1)
    category_names = np.array(list(CATEGORY_SCENARIOS))
    category_shares = np.array([CATEGORY_SCENARIOS[name]["share"] for name in category_names])
    primary_category = rng.choice(category_names, size=n_users, p=category_shares)
    group = rng.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])
    coupon_received = (group == "treatment").astype(int)

    baseline_shift = np.array([CATEGORY_SCENARIOS[name]["baseline_shift"] for name in primary_category])
    treatment_response = np.array([CATEGORY_SCENARIOS[name]["treatment_response"] for name in primary_category])
    aov_multiplier = np.array([CATEGORY_SCENARIOS[name]["aov_multiplier"] for name in primary_category])
    discount_sensitivity = np.array([CATEGORY_SCENARIOS[name]["discount_sensitivity"] for name in primary_category])

    shares = np.array([p[3] for p in PERSONAS])
    persona_idx = rng.choice(len(PERSONAS), size=n_users, p=shares)
    response = np.array([p[0] for p in PERSONAS])[persona_idx]
    value = np.array([p[1] for p in PERSONAS])[persona_idx]
    timing = np.array([p[2] for p in PERSONAS])[persona_idx]

    # --- Timeline ----------------------------------------------------------
    signup_day = rng.integers(1, 91, size=n_users)
    exposure_day = signup_day + rng.integers(0, 8, size=n_users)

    # --- Primary metric: 30d first purchase --------------------------------
    control_rate = np.array([FIRST_PURCHASE_RATE[r]["control"] for r in response])
    base_increment = np.array(
        [FIRST_PURCHASE_RATE[r]["treatment"] - FIRST_PURCHASE_RATE[r]["control"] for r in response]
    )
    rate = control_rate + baseline_shift + (group == "treatment") * base_increment * treatment_response
    rate = np.clip(rate, 0.001, 0.999)
    made_first_purchase_30d = rng.binomial(1, rate)

    # Timing of the first purchase (only meaningful for purchasers).
    # pulled_forward + treatment buys earlier; everyone else buys at normal timing.
    mean_days = np.full(n_users, 13.0)
    pulled_forward_treat = (timing == "pulled_forward") & (group == "treatment")
    mean_days[pulled_forward_treat] = 7.0
    days_raw = np.clip(np.round(rng.normal(mean_days, 5.0)), 1, 30).astype(int)
    days_to_first_purchase = pd.array(days_raw, dtype="Int64")
    days_to_first_purchase[made_first_purchase_30d == 0] = pd.NA

    # --- Early behavioural signals (14d, observed for everyone) ------------
    # Driven by value_type; Poisson draws give overlapping, noisy distributions.
    repeat_visits_14d = rng.poisson(_by_value(value, 4.0, 2.5, 1.5, 0.4))
    browse_sessions_14d = rng.poisson(_by_value(value, 6.0, 4.0, 2.5, 0.6))
    product_views_14d = rng.poisson(_by_value(value, 18.0, 11.0, 7.0, 1.5))
    cart_adds_14d = rng.poisson(_by_value(value, 3.5, 2.0, 1.2, 0.2))

    # Discount-page views: high for discount-driven users; nudged up slightly in
    # treatment because the coupon draws attention to discounts.
    discount_lambda = (
        _by_value(value, 1.0, 2.0, 5.0, 0.5) * discount_sensitivity
        + 0.5 * (group == "treatment")
    )
    discount_page_views_14d = rng.poisson(discount_lambda)

    # A coupon can only be "used" on a purchase, and only in treatment.
    p_use = np.clip(_by_value(value, 0.5, 0.7, 0.9, 0.3) * discount_sensitivity, 0.05, 0.98)
    coupon_used = np.where(
        (group == "treatment") & (made_first_purchase_30d == 1),
        rng.binomial(1, p_use),
        0,
    )

    # --- Long-term outcomes (180d) -----------------------------------------
    # Draw genuine late first purchases separately for Day-30 non-purchasers.
    # A dedicated deterministic stream keeps the established Day-30 experiment
    # and existing purchaser outcomes unchanged when this mature path is added.
    mature_rng = np.random.default_rng(seed + 180)
    late_rate = np.array([LATE_FIRST_PURCHASE_RATE[t][g] for t, g in zip(timing, group, strict=True)])
    eligible_late = made_first_purchase_30d == 0
    made_first_purchase_31_180d = np.where(
        eligible_late,
        mature_rng.binomial(1, late_rate),
        0,
    )
    late_first_day = mature_rng.integers(31, 181, size=n_users)
    first_purchase_day_180d = pd.array(days_raw, dtype="Int64")
    first_purchase_day_180d[eligible_late & (made_first_purchase_31_180d == 0)] = pd.NA
    first_purchase_day_180d[eligible_late & (made_first_purchase_31_180d == 1)] = late_first_day[
        eligible_late & (made_first_purchase_31_180d == 1)
    ]

    # Extra orders beyond an early first purchase; pulled_forward treatment
    # also has a lower repeat-order rate after Day 30. Late first purchasers
    # contribute their real first order to the post-period order count.
    lam_extra = _by_value(value, 3.5, 1.8, 0.5, 0.1)
    borrow = np.where(pulled_forward_treat, 0.45, 1.0)
    extra_orders = rng.poisson(lam_extra * borrow)
    orders_31_180d = np.where(
        made_first_purchase_30d == 1,
        extra_orders,
        made_first_purchase_31_180d,
    )
    orders_180d = made_first_purchase_30d + orders_31_180d
    repeat_purchase_180d = (orders_180d >= 2).astype(int)

    aov = _by_value(value, 60.0, 40.0, 30.0, 25.0) * aov_multiplier
    aov_user = np.maximum(5.0, rng.normal(aov, aov * 0.25))
    gross_revenue_180d = np.where(orders_180d > 0, orders_180d * aov_user, 0.0)

    # Discount cost = the coupon face value (treatment users who redeemed) plus
    # ongoing markdown that discount-driven users keep claiming over time.
    coupon_face = np.where(coupon_used == 1, np.maximum(0.0, rng.normal(10.0, 2.0)), 0.0)
    ongoing_rate = _by_value(value, 0.05, 0.12, 0.35, 0.10) * discount_sensitivity
    gross_revenue_180d = np.round(gross_revenue_180d, 2)
    coupon_face = np.round(coupon_face, 2)
    discount_cost_180d = np.round(coupon_face + ongoing_rate * gross_revenue_180d, 2)
    net_revenue_180d = np.round(gross_revenue_180d - discount_cost_180d, 2)
    realized_ltv_180d = net_revenue_180d

    df = pd.DataFrame(
        {
            # Observable fields
            "user_id": user_id,
            "primary_category": primary_category,
            "group": group,
            "coupon_received": coupon_received,
            "signup_day": signup_day,
            "exposure_day": exposure_day,
            "made_first_purchase_30d": made_first_purchase_30d,
            "days_to_first_purchase": days_to_first_purchase,
            "repeat_visits_14d": repeat_visits_14d,
            "browse_sessions_14d": browse_sessions_14d,
            "product_views_14d": product_views_14d,
            "cart_adds_14d": cart_adds_14d,
            "discount_page_views_14d": discount_page_views_14d,
            "coupon_used": coupon_used,
            "coupon_face_value": coupon_face,
            # Long-term fields (observed after 180 days)
            "made_first_purchase_31_180d": made_first_purchase_31_180d,
            "first_purchase_day_180d": first_purchase_day_180d,
            "repeat_purchase_180d": repeat_purchase_180d,
            "orders_180d": orders_180d,
            "orders_31_180d": orders_31_180d,
            "gross_revenue_180d": gross_revenue_180d,
            "discount_cost_180d": discount_cost_180d,
            "net_revenue_180d": net_revenue_180d,
            "realized_ltv_180d": realized_ltv_180d,
            # Latent ground truth (revealed only for validation)
            "latent_response_type": response,
            "latent_value_type": value,
            "latent_timing_type": timing,
        }
    )
    return df


def sanity_check(df: pd.DataFrame) -> None:
    n_c = int((df["group"] == "control").sum())
    n_t = int((df["group"] == "treatment").sum())
    control_rate = df.loc[df["group"] == "control", "made_first_purchase_30d"].mean()
    treatment_rate = df.loc[df["group"] == "treatment", "made_first_purchase_30d"].mean()
    lift = treatment_rate - control_rate

    ok_c = 0.16 <= control_rate <= 0.20
    ok_t = 0.22 <= treatment_rate <= 0.26
    ok_l = 0.05 <= lift <= 0.07

    print("=" * 60)
    print("SANITY CHECK - primary metric guardrails")
    print("=" * 60)
    print(f"Users: {len(df):,}  (control={n_c:,}, treatment={n_t:,})")
    print(f"Control   30d first-purchase rate: {control_rate:7.2%}   target 16-20%")
    print(f"Treatment 30d first-purchase rate: {treatment_rate:7.2%}   target 22-26%")
    print(f"Headline lift:                     {lift * 100:+6.2f}pp   target +5 to +7pp")
    print("-" * 60)
    print(f"Control in range:    {ok_c}")
    print(f"Treatment in range:  {ok_t}")
    print(f"Lift in range:       {ok_l}")
    print(f"ALL GUARDRAILS MET:  {ok_c and ok_t and ok_l}")
    print("=" * 60)


def main() -> None:
    df = simulate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {OUTPUT_PATH}")
    sanity_check(df)
    raw_tables = write_raw_tables(df)
    checks = reconciliation_summary(df, raw_tables)
    print(f"Wrote {len(raw_tables):,} normalized raw tables to {OUTPUT_PATH.parent / 'raw'}")
    print(f"RAW RECONCILIATION MET: {all(checks.values())} ({sum(checks.values())}/{len(checks)})")


if __name__ == "__main__":
    main()
