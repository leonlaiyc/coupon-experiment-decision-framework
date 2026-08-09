"""End-to-end contracts for the deterministic Bayesian portfolio build."""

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
DERIVED = PROJECT_ROOT / "data" / "derived"
HTML_PATH = DOCS / "index.html"
JSON_PATH = DOCS / "data" / "stakeholder_metrics.json"
README_PATH = PROJECT_ROOT / "README.md"
VISUAL_PATHS = [
    DOCS / "assets" / "decision_loop.svg",
    DOCS / "assets" / "experiment_iteration.svg",
    DOCS / "assets" / "chart_01_bayesian_effectiveness.svg",
    DOCS / "assets" / "chart_02_rolling_economics.svg",
    DOCS / "assets" / "chart_03_category_opportunity.svg",
]
DERIVED_PATHS = [
    DERIVED / "experiment_registry.csv",
    DERIVED / "experiment_readiness.csv",
    DERIVED / "bayesian_snapshots.csv",
    DERIVED / "rolling_bayesian_economics.csv",
    DERIVED / "bayesian_category_readout.csv",
    DERIVED / "experiment_learning_ledger.csv",
    DERIVED / "observed_cumulative_conversion.csv",
    DERIVED / "dgp_validation.csv",
]
ARTIFACT_PATHS = [HTML_PATH, JSON_PATH, README_PATH, *VISUAL_PATHS, *DERIVED_PATHS]


@pytest.fixture(scope="module")
def built() -> tuple[dict, str]:
    build_portfolio(verbose=False)
    metrics = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    return metrics, HTML_PATH.read_text(encoding="utf-8")


def test_build_outputs_exist_and_visuals_are_genuine(built: tuple[dict, str]) -> None:
    for path in ARTIFACT_PATHS:
        assert path.exists()
        assert path.stat().st_size > 100
    for path in VISUAL_PATHS:
        svg = path.read_text(encoding="utf-8")
        assert "<svg" in svg
        assert "Bayesian Growth Experiment Decision Framework" in svg


def test_demo_tells_the_fast_bayesian_two_clock_story(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "Bayesian Growth Experiment Decision Framework" in page
    assert "Conversion lift is not the final answer" in page
    assert "Computed evidence informs—people decide" in page
    assert "The next experiment launches before the prior cohort reaches D180" in page
    assert "Fast operating loop" in page and "Slow calibration loop" in page
    assert "D180 is the final mature calibration checkpoint" in page
    assert EARLY_DISCLAIMER in page
    assert "Purchaser-conditioned descriptive diagnostic, not causal" in page
    assert "p-value" not in page.lower()
    assert metrics["selected_experiment_id"] in page


def test_demo_uses_result_derived_titles_and_posterior_values(built: tuple[dict, str]) -> None:
    metrics, page = built
    expected = chart_titles(metrics)
    assert metrics["chart_titles"] == expected
    for title in expected.values():
        assert title in page
    latest = next(
        row
        for row in metrics["snapshots"]
        if row["experiment_id"] == metrics["selected_experiment_id"]
        and row["snapshot_day"] == 30
    )
    assert f"{latest['posterior_mean_lift_pp']:+.2f}pp" in page
    assert f"{latest['prob_lift_gt_practical']:.1%}" in page
    assert len(metrics["registry"]) == 3
    assert len(metrics["snapshots"]) == 12
    assert len(metrics["rolling_economics"]) == 12
    assert len(metrics["learning_ledger"]) == 12
    assert len(metrics["reconciliation"]) == 66


def test_demo_preserves_evidence_action_and_human_automation_boundaries(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "Solid arrows are automated analytical transitions" in page
    assert "Dashed arrows are stakeholder choices" in page
    assert "Suggested action:" in page
    for row in metrics["categories"]:
        assert row["evidence_status"]
        assert row["stakeholder_action"]
        assert row["stakeholder_action"] != "Scale"
    assert "no automatic rollout" in page.lower()


def test_public_outputs_exclude_latent_proprietary_and_local_paths(built: tuple[dict, str]) -> None:
    public = [path for path in DOCS.rglob("*") if path.is_file()] + [README_PATH]
    output = "\n".join(path.read_text(encoding="utf-8") for path in public).lower()
    for forbidden in (
        "latent_",
        "amazon",
        "uber",
        "doordash",
        "shopify",
        "walmart",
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


def test_public_links_and_asset_references_are_merge_safe(built: tuple[dict, str]) -> None:
    _, page = built
    assert "github.com/leonlaiyc/coupon-experiment-decision-framework" in page
    assert "/blob/main/sql/build_experiment_analysis.sql" in page
    assert 'href="data/stakeholder_metrics.json"' in page
    for visual in VISUAL_PATHS:
        assert f'src="assets/{visual.name}"' in page


def test_repeat_build_is_byte_deterministic(built: tuple[dict, str]) -> None:
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    build_portfolio(verbose=False)
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    assert before == after
