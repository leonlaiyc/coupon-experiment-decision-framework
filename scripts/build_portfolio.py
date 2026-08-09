"""One-command deterministic build for the stakeholder portfolio case study."""

from __future__ import annotations

import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_demo import build_metrics, update_readme_summary, write_html, write_metrics
from src.build_visuals import build_all_charts
from src.decision_tree import run_decision_tree
from src.early_read import add_early_read
from src.raw_tables import reconciliation_summary, write_raw_tables
from src.run_sql import run_pipeline
from src.signals import add_derived_signals
from src.simulate import OUTPUT_PATH, simulate


DOCS_DIR = PROJECT_ROOT / "docs"
METRICS_PATH = DOCS_DIR / "data" / "stakeholder_metrics.json"
HTML_PATH = DOCS_DIR / "index.html"
README_PATH = PROJECT_ROOT / "README.md"
EARLY_COLUMNS = [
    "user_id",
    "group",
    "coupon_received",
    "signup_day",
    "exposure_day",
    "made_first_purchase_30d",
    "days_to_first_purchase",
    "repeat_visits_14d",
    "browse_sessions_14d",
    "product_views_14d",
    "cart_adds_14d",
    "discount_page_views_14d",
    "coupon_used",
]


def build_portfolio(*, verbose: bool = True) -> dict:
    canonical = simulate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_csv(OUTPUT_PATH, index=False)
    try:
        raw_tables = write_raw_tables(canonical)
    except OSError:
        # Windows can briefly retain a just-closed CSV handle after DuckDB has
        # read a previous build. A single bounded retry keeps repeated local
        # builds reliable while preserving the same fail-loud behavior.
        time.sleep(0.05)
        raw_tables = write_raw_tables(canonical)
    raw_checks = reconciliation_summary(canonical, raw_tables)
    if not all(raw_checks.values()):
        failed = [name for name, passed in raw_checks.items() if not passed]
        raise AssertionError(f"Raw-table reconciliation failed: {', '.join(failed)}")
    if verbose:
        print(f"[1/5] Simulation + raw tables: PASS ({len(canonical):,} assigned users)")

    analysis, _, reconciliation = run_pipeline()
    if not (reconciliation["status"] == "PASS").all():
        raise AssertionError("SQL/Python reconciliation did not pass")
    if verbose:
        print(f"[2/5] DuckDB SQL + Python parity: PASS ({len(reconciliation)} checks)")

    early_source = canonical.loc[:, EARLY_COLUMNS].copy()
    stage3 = add_early_read(add_derived_signals(early_source))
    decision = run_decision_tree(stage3)
    early_summary_input = stage3.loc[
        :, ["group", "quality_read", "borrowed_risk_read", "discount_dependency_read"]
    ]
    if verbose:
        print(f"[3/5] Stages 2–4 early-only path: PASS ({decision.decision})")

    metrics = build_metrics(analysis, early_summary_input, decision, reconciliation)
    write_metrics(metrics, METRICS_PATH)
    if verbose:
        print("[4/5] Stakeholder metrics + reconciliation: PASS")

    build_all_charts(metrics, DOCS_DIR / "assets")
    write_html(metrics, HTML_PATH)
    update_readme_summary(metrics, README_PATH)
    if verbose:
        print("[5/5] SVG charts + responsive HTML: PASS")
        print(f"PORTFOLIO BUILD: PASS — {HTML_PATH.relative_to(PROJECT_ROOT)}")
    return metrics


def main() -> None:
    build_portfolio()


if __name__ == "__main__":
    main()
