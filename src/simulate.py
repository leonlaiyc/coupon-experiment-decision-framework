"""Compatibility entry point for the first Bayesian experiment cohort.

The full three-wave program lives in :mod:`src.experiment_program`.  This file
keeps ``simulate()`` and ``py src/simulate.py`` available for focused DGP work.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:  # Support package imports and direct script execution.
    from .experiment_program import (
        CATEGORY_SCENARIOS,
        N_USERS_PER_EXPERIMENT,
        PROGRAM_SEED,
        load_program_config,
        simulate_experiment,
    )
    from .raw_tables import reconciliation_summary, write_raw_tables
except ImportError:  # pragma: no cover - direct script entry point
    from experiment_program import (
        CATEGORY_SCENARIOS,
        N_USERS_PER_EXPERIMENT,
        PROGRAM_SEED,
        load_program_config,
        simulate_experiment,
    )
    from raw_tables import reconciliation_summary, write_raw_tables


SEED = PROGRAM_SEED
N_USERS = N_USERS_PER_EXPERIMENT
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "simulated_coupon_experiment.csv"


def simulate(seed: int = SEED, n_users: int = N_USERS) -> pd.DataFrame:
    """Return coherent EXP-001 data with latent fields for validation only."""
    scenario = load_program_config()["experiments"][0]
    return simulate_experiment(scenario, seed=seed, n_users=n_users)


def sanity_check(df: pd.DataFrame) -> None:
    """Print observed cumulative first-purchase incidence by randomized arm."""
    print("CUMULATIVE FIRST-PURCHASE INCIDENCE")
    for horizon in (7, 14, 21, 30, 60, 90, 180):
        rates = {}
        for arm in ("control", "treatment"):
            arm_frame = df.loc[df["group"] == arm]
            rates[arm] = float(
                arm_frame["first_purchase_day_180d"].le(horizon).fillna(False).mean()
            )
        print(
            f"D{horizon:<3} control={rates['control']:.2%} "
            f"treatment={rates['treatment']:.2%} "
            f"delta={(rates['treatment'] - rates['control']) * 100:+.2f}pp"
        )


def main() -> None:
    df = simulate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    raw_tables = write_raw_tables(df)
    checks = reconciliation_summary(df, raw_tables)
    sanity_check(df)
    print(f"Wrote {len(df):,} rows to {OUTPUT_PATH}")
    print(f"Raw reconciliation: {sum(checks.values())}/{len(checks)} checks")
    if not all(checks.values()):
        raise AssertionError("Raw-table reconciliation failed")


if __name__ == "__main__":
    main()
