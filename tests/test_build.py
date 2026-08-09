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
FAVICON_PATH = DOCS / "favicon.svg"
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
ARTIFACT_PATHS = [HTML_PATH, JSON_PATH, README_PATH, FAVICON_PATH, *VISUAL_PATHS, *DERIVED_PATHS]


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
    favicon = FAVICON_PATH.read_text(encoding="utf-8")
    assert "Leon Lai monogram" in favicon


def test_demo_tells_the_fast_bayesian_two_clock_story(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "<title>Leon Lai · 貝葉斯成長實驗作品集</title>" in page
    assert "Leon Lai · Bayesian Growth Experiment Portfolio" in page
    assert "LEON LAI · BAYESIAN GROWTH EXPERIMENT PORTFOLIO" in page
    assert "Leon Lai</strong><small>" in page
    assert "Growth Analytics Portfolio" in page
    assert 'rel="icon" type="image/svg+xml" href="favicon.svg"' in page
    assert "You do not have to wait 30 days to make the next move" in page
    assert "Act at D7 to D14" in page
    assert "The slow track feeds future calibration; it is not a launch dependency" in page
    assert "known-at-that-moment" in page
    assert "The purchase-timing comparison is among purchasers" in page
    assert "It does not block today&#x27;s experiment decision" in page
    assert "Recommended human action: narrowly scale EXP-003" in page
    d180 = {
        row["experiment_id"]: row
        for row in metrics["rolling_economics"]
        if row["horizon_day"] == 180
    }
    assert (
        d180["EXP-001"]["net_credible_interval_low"]
        <= 0
        <= d180["EXP-001"]["net_credible_interval_high"]
    )
    assert (
        d180["EXP-002"]["net_credible_interval_low"]
        <= 0
        <= d180["EXP-002"]["net_credible_interval_high"]
    )
    assert d180["EXP-003"]["net_credible_interval_low"] > 0
    assert EARLY_DISCLAIMER in page
    assert "descriptive, not a causal treatment effect" in page
    assert page.count('data-i18n-en="Decision supported:"') == 5
    assert page.index('id="fast-decision"') < page.index('id="iteration"')
    assert page.index('id="iteration"') < page.index('id="economics"')
    assert page.index('id="economics"') < page.index('id="method"')
    assert "p-value" not in page.lower()
    assert "borrowed demand" not in page.lower()
    assert "borrowed-risk" not in page.lower()
    assert metrics["selected_experiment_id"] in page


def test_demo_uses_result_derived_titles_and_posterior_values(built: tuple[dict, str]) -> None:
    metrics, page = built
    expected = chart_titles(metrics)
    assert metrics["chart_titles"] == expected
    for title in expected.values():
        assert title in page
    for experiment_id in {row["experiment_id"] for row in metrics["registry"]}:
        for snapshot_day in (7, 14):
            snapshot = next(
                row
                for row in metrics["snapshots"]
                if row["experiment_id"] == experiment_id and row["snapshot_day"] == snapshot_day
            )
            assert f"{snapshot['posterior_mean_lift_pp']:+.2f}pp" in page
            assert f"{snapshot['prob_lift_gt_practical']:.1%}" in page
    assert len(metrics["registry"]) == 3
    assert len(metrics["snapshots"]) == 12
    assert len(metrics["rolling_economics"]) == 12
    assert len(metrics["learning_ledger"]) == 12
    assert len(metrics["reconciliation"]) == 66


def test_demo_preserves_evidence_action_and_human_automation_boundaries(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "Solid arrows are automated evidence steps" in page
    assert "Dashed arrows are human choices" in page
    assert "Suggested action" in page
    assert "Apparel + Grocery: conversion-positive; economics promising." in page
    assert "Beauty: conversion-positive; economics non-positive." in page
    assert "Electronics + Home: conversion-positive; economics uncertain." in page
    for row in metrics["categories"]:
        assert row["evidence_status"]
        assert row["stakeholder_action"]
        assert row["stakeholder_action"] != "Scale"
    assert "not automatic authorization" in page.lower()


def test_demo_removes_repeated_cards_and_folds_methods_by_default(built: tuple[dict, str]) -> None:
    _, page = built
    assert page.count('<article class="fast-card">') == 3
    assert page.count('<article class="experiment-card">') == 3
    assert page.count('class="durability-card ') == 3
    assert page.count('<div class="category-row">') == 3
    assert 'id="risk-modifier"' not in page
    assert 'class="risk-card"' not in page
    assert 'class="mini-card"' not in page
    assert 'class="category-card"' not in page
    assert '<details class="method-details">' in page
    assert '<details class="method-details" open>' not in page


def test_demo_language_switch_is_complete_and_accessible(built: tuple[dict, str]) -> None:
    _, page = built
    assert '<html lang="zh-Hant">' in page
    assert '<button type="button" data-lang="zh" aria-pressed="true">中</button>' in page
    assert '<button type="button" data-lang="en" aria-pressed="false">EN</button>' in page
    assert "function applyLanguage(language, announce = true)" in page
    assert "leon-portfolio-language" in page
    assert 'aria-live="polite"' in page
    assert page.count("data-i18n-en=") == page.count("data-i18n-zh=")
    assert page.count("data-i18n-en=") >= 70
    assert "不必等滿 30 天，才能做出下一步決策。" in page


def test_effectiveness_headline_matches_current_multi_experiment_result(built: tuple[dict, str]) -> None:
    metrics, page = built
    headline = metrics["chart_titles"]["effectiveness"]
    assert headline == "EXP-003 cleared the practical lift policy from D7 onward"
    assert "first cleared the practical lift policy" not in headline
    assert headline in page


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
    assert 'href="favicon.svg"' in page
    for visual in VISUAL_PATHS:
        assert f'src="assets/{visual.name}"' in page


def test_repeat_build_is_byte_deterministic(built: tuple[dict, str]) -> None:
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    build_portfolio(verbose=False)
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    assert before == after
