"""One-command deterministic build for the Bayesian growth portfolio."""

from __future__ import annotations

import sys
import time
from dataclasses import asdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bayesian_experiment import DecisionPolicy
from src.build_demo import build_metrics, write_html, write_metrics, write_readme
from src.build_visuals import build_all_visuals
from src.decision_tree import gate0_data_quality
from src.experiment_program import (
    CANONICAL_PATH,
    dgp_validation_summary,
    experiment_registry,
    simulate_program,
)
from src.program_analysis import (
    bayesian_category_readout,
    build_learning_ledger,
    build_stage3_by_experiment,
    observed_cumulative_conversion,
    rolling_bayesian_economics,
    sequential_conversion_snapshots,
    summarize_early_diagnostics,
)
from src.raw_tables import reconciliation_summary, write_raw_tables
from src.run_sql import DERIVED_DIR, run_pipeline


DOCS_DIR = PROJECT_ROOT / "docs"
METRICS_PATH = DOCS_DIR / "data" / "stakeholder_metrics.json"
HTML_PATH = DOCS_DIR / "index.html"
README_PATH = PROJECT_ROOT / "README.md"


def _write_derived(name: str, frame: object) -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DERIVED_DIR / name, index=False)


def build_portfolio(*, verbose: bool = True) -> dict:
    policy = DecisionPolicy.from_json()
    canonical = simulate_program()
    CANONICAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_csv(CANONICAL_PATH, index=False)
    try:
        raw_tables = write_raw_tables(canonical)
    except OSError:
        time.sleep(0.05)
        raw_tables = write_raw_tables(canonical)
    raw_checks = reconciliation_summary(canonical, raw_tables)
    if not all(raw_checks.values()):
        failed = [name for name, passed in raw_checks.items() if not passed]
        raise AssertionError(f"Raw-table reconciliation failed: {', '.join(failed)}")
    if verbose:
        print(f"[1/8] Three coherent experiment cohorts: {len(canonical):,} assigned users")

    analysis, _, reconciliation = run_pipeline()
    if not reconciliation["status"].eq("PASS").all():
        raise AssertionError("SQL/Python reconciliation failed")
    if verbose:
        print(f"[2/8] Experiment-aware SQL parity: {len(reconciliation)} checks")

    stage3 = build_stage3_by_experiment(analysis)
    readiness_rows = []
    for experiment_id, cohort in stage3.groupby("experiment_id", sort=True):
        readiness = gate0_data_quality(cohort)
        if not readiness.passed:
            raise AssertionError(f"{experiment_id} readiness failed: {readiness.summary}")
        readiness_rows.append(
            {"experiment_id": experiment_id, "readiness_status": "READY", "summary": readiness.summary}
        )
    import pandas as pd

    readiness_frame = pd.DataFrame(readiness_rows)
    early = summarize_early_diagnostics(stage3)
    snapshots = sequential_conversion_snapshots(
        analysis, policy=policy, early_diagnostics=early
    )
    if verbose:
        print("[3/8] SRM/readiness separated from Bayesian effect decisions")
        print(f"[4/8] Sequential conversion: {len(snapshots)} posterior snapshots")

    economics = rolling_bayesian_economics(analysis, policy=policy)
    categories = bayesian_category_readout(analysis, policy=policy)
    registry = experiment_registry()
    ledger = build_learning_ledger(registry, snapshots, early)
    observed = observed_cumulative_conversion(analysis)
    dgp_validation = dgp_validation_summary(canonical)
    if verbose:
        print(f"[5/8] Rolling economics: {len(economics)} Bayesian checkpoints")

    for name, frame in (
        ("experiment_registry.csv", registry),
        ("experiment_readiness.csv", readiness_frame),
        ("bayesian_snapshots.csv", snapshots),
        ("rolling_bayesian_economics.csv", economics),
        ("bayesian_category_readout.csv", categories),
        ("experiment_learning_ledger.csv", ledger),
        ("observed_cumulative_conversion.csv", observed),
        ("dgp_validation.csv", dgp_validation),
    ):
        _write_derived(name, frame)
    if verbose:
        print("[6/8] Registry, learning ledger, and validation artifacts written")

    metrics = build_metrics(
        assigned_users=len(analysis),
        policy=asdict(policy),
        registry=registry,
        snapshots=snapshots,
        early_diagnostics=early,
        rolling_economics=economics,
        categories=categories,
        ledger=ledger,
        observed_conversion=observed,
        reconciliation=reconciliation,
    )
    write_metrics(metrics, METRICS_PATH)
    build_all_visuals(metrics, DOCS_DIR / "assets")
    write_html(metrics, HTML_PATH)
    write_readme(metrics, README_PATH)
    if verbose:
        print("[7/8] Decision loop, iteration visual, and three Bayesian charts generated")
        print(f"[8/8] Responsive Demo: {HTML_PATH.relative_to(PROJECT_ROOT)}")
    return metrics


def main() -> None:
    build_portfolio()


if __name__ == "__main__":
    main()
