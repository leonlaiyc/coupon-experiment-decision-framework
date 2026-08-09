"""End-to-end contract tests for the deterministic portfolio build."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.build_portfolio import build_portfolio
from src.build_demo import EARLY_DISCLAIMER
from src.build_visuals import chart_titles


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS = PROJECT_ROOT / "docs"
HTML_PATH = DOCS / "index.html"
JSON_PATH = DOCS / "data" / "stakeholder_metrics.json"
README_PATH = PROJECT_ROOT / "README.md"
CHART_PATHS = [
    DOCS / "assets" / "chart_01_effectiveness.svg",
    DOCS / "assets" / "chart_02_economics.svg",
    DOCS / "assets" / "chart_03_category_opportunity.svg",
]
ARTIFACT_PATHS = [HTML_PATH, JSON_PATH, README_PATH, *CHART_PATHS]


@pytest.fixture(scope="module")
def built() -> tuple[dict, str]:
    build_portfolio(verbose=False)
    metrics = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    return metrics, HTML_PATH.read_text(encoding="utf-8")


def test_build_outputs_exist_and_are_genuine(built: tuple[dict, str]) -> None:
    for path in ARTIFACT_PATHS:
        assert path.exists()
        assert path.stat().st_size > 1_000
    for path in CHART_PATHS:
        svg = path.read_text(encoding="utf-8")
        assert "<svg" in svg
        assert "Coupon Experiment Decision Framework" in svg


def test_html_and_json_values_reconcile(built: tuple[dict, str]) -> None:
    metrics, page = built
    overall = metrics["overall"]
    economics = metrics["economics"]
    assert f"{overall['lift_pp']:+.2f} pp" in page
    assert f"{overall['control_rate']:.1%}" in page
    assert f"{overall['treatment_rate']:.1%}" in page
    assert f"${economics['incremental']['incremental_net_revenue_per_user']:,.2f}" in page
    assert metrics["build"]["assigned_users"] == sum(
        row["n_assigned"] for row in metrics["allocation"]
    )
    assert all(row["status"] == "PASS" for row in metrics["reconciliation"])

    readme = README_PATH.read_text(encoding="utf-8")
    assert f"{overall['lift_pp']:+.2f}pp" in readme
    assert f"{overall['control_rate']:.2%}" in readme
    assert f"${economics['incremental']['incremental_net_revenue_per_user']:,.2f}" in readme


def test_page_has_required_disclosures_links_and_charts(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert EARLY_DISCLAIMER in page
    assert "Exploratory:" in page
    assert "github.com/leonlaiyc/coupon-experiment-decision-framework" in page
    assert "/blob/main/sql/build_experiment_analysis.sql" in page
    assert "/blob/main/sql/category_experiment_readout.sql" in page
    assert "/blob/main/notebooks/coupon_experiment_walkthrough.ipynb" in page
    assert "Business question" in page
    assert "Available at Day 30" in page
    assert metrics["early_risk"]["decision"] in page
    assert metrics["early_risk"]["rationale"] in page
    assert "definitive heterogeneous treatment effects" in page
    assert "No individual LTV prediction" in page
    assert "rolling cohorts" in page
    assert "Users + Experiment Exposures + Web Events + Orders + Coupon Redemptions" in page
    for category in metrics["categories"]:
        assert f"{category['conversion_ci95_lower_pp']:+.2f}" in page
        assert f"${category['net_revenue_ci95_lower']:,.2f}" in page
    for chart in CHART_PATHS:
        assert f'src="assets/{chart.name}"' in page
    for required_section in (
        "Measurement Design",
        "Early Signal Layer",
        "Early Read Model",
        "Decision Mapping / Tree",
        "Backtest &amp; Calibration Loop",
    ):
        assert required_section in page
    assert metrics["economics"]["net_revenue_bootstrap"]["method"]
    assert metrics["economics"]["net_revenue_bootstrap"]["iterations"] > 0
    assert isinstance(metrics["economics"]["net_revenue_bootstrap"]["seed"], int)


def test_titles_are_result_derived_and_propagated(built: tuple[dict, str]) -> None:
    metrics, page = built
    expected = chart_titles(metrics)
    assert metrics["chart_titles"] == expected
    assert expected["effectiveness"] in page
    assert expected["economics"] in page
    assert expected["category"] in page
    for title, chart in zip(expected.values(), CHART_PATHS, strict=True):
        assert title in chart.read_text(encoding="utf-8")


def test_outputs_do_not_expose_latent_or_proprietary_names(built: tuple[dict, str]) -> None:
    output = "\n".join(path.read_text(encoding="utf-8") for path in ARTIFACT_PATHS).lower()
    assert "latent_" not in output
    for company in ("amazon", "uber", "doordash", "shopify", "walmart"):
        assert company not in output


def test_public_artifacts_do_not_expose_local_or_branch_paths(built: tuple[dict, str]) -> None:
    public_artifacts = [path for path in DOCS.rglob("*") if path.is_file()]
    output = "\n".join(path.read_text(encoding="utf-8") for path in public_artifacts).lower()

    for forbidden in (
        "f:/",
        "f:\\",
        "file://",
        "localhost",
        "127.0.0.1",
        ".git/worktrees",
        "refs/heads/",
        "/codex/",
        "f%3a%2f",
        "f%3a%5c",
        "file%3a%2f%2f",
        "%2fcodex%2f",
    ):
        assert forbidden not in output


def test_repeat_build_is_byte_deterministic(built: tuple[dict, str]) -> None:
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS
    }
    build_portfolio(verbose=False)
    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS
    }
    assert before == after
