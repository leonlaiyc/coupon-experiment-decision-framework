"""End-to-end contracts for the deterministic Bayesian portfolio build."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.build_portfolio import build_portfolio
from src.build_visuals import chart_titles


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS = PROJECT_ROOT / "docs"
DERIVED = PROJECT_ROOT / "data" / "derived"
HTML_PATH = DOCS / "index.html"
JSON_PATH = DOCS / "data" / "stakeholder_metrics.json"
README_PATH = PROJECT_ROOT / "README.md"
FAVICON_PATH = DOCS / "favicon-l.svg"
VISUAL_PATHS = [
    DOCS / "assets" / "experiment_iteration.svg",
    DOCS / "assets" / "chart_02_rolling_economics.svg",
    DOCS / "assets" / "chart_03_category_opportunity.svg",
]
REMOVED_VISUAL_PATHS = [
    DOCS / "assets" / "decision_loop.svg",
    DOCS / "assets" / "chart_01_bayesian_effectiveness.svg",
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
    for path in REMOVED_VISUAL_PATHS:
        assert not path.exists()
    favicon = FAVICON_PATH.read_text(encoding="utf-8")
    assert "Leon Lai single-L mark" in favicon
    assert '<rect width="48" height="48" rx="4" fill="#e7ad3c"/>' in favicon
    assert not (DOCS / "favicon.svg").exists()


def test_demo_tells_the_fast_bayesian_two_clock_story(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "<title>Leon Lai · 貝葉斯成長實驗作品集</title>" in page
    assert "Leon Lai · Bayesian Growth Experiment Portfolio" in page
    assert "LEON LAI · BAYESIAN GROWTH EXPERIMENT PORTFOLIO" in page
    assert "Leon Lai</strong><small>" in page
    assert "Decision Systems &amp; Architecture" in page
    assert "決策系統與架構" in page
    assert '<span class="brand-mark" aria-hidden="true">L</span>' in page
    assert 'rel="icon" type="image/svg+xml" href="favicon-l.svg"' in page
    assert "How can a team get decision-ready evidence within one to two weeks?" in page
    assert "This project uses D7/D14 metrics for early risk control and hypothesis validation" in page
    assert "本專案透過 D7/D14 數據指標實現『早期風險控管與假設驗證』" in page
    assert "long-term LTV/ARPU tracking" in page
    assert "長期 LTV/ARPU 追蹤" in page
    assert "This framework uses D7 and D14 Bayesian evidence" not in page
    assert "這套框架利用 D7／D14 的貝葉斯證據" not in page
    assert "How do you decide within two weeks instead of waiting 30 days?" in page
    assert "One randomized cohort serves two different jobs" in page
    assert "avoiding hindsight bias" in page
    assert "Purchase pull-forward comparisons among purchasers" in page
    assert "The D180 backtest shows which early patterns translated into sustained net revenue" in page
    assert "Recommendation: selectively expand EXP-003" in page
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
    assert "descriptive diagnostics, not causal treatment effects" in page
    assert "時點" not in page
    assert "D14 的顧客行為指標只用來提醒風險" not in page
    assert "The purchase-timing comparison is among purchasers" not in page
    assert page.count('class="experiment-arm ') == 2
    assert page.count('class="evidence-card"') == 3
    assert page.count('class="action-rule ') == 4
    assert "font:850 1.17rem/1.4 var(--mono)" in page
    assert "overflow-wrap:anywhere;word-break:break-word" in page
    assert "Treatment − control" in page
    assert "Quality · discount · pull-forward" in page
    assert "品質 · 折扣 · 預支" in page
    assert "Confidence · quality · discount · pull-forward" in page
    assert "信心度 · 品質 · 折扣 · 預支" in page
    assert "P(lift &gt; 1pp) ≥ 95%" in page
    assert "P(提升 &gt; 1pp) ≥ 95%" in page
    assert "決策信心度" in page
    assert "快軌決策，長軌校準" in page
    assert 'class="experiment-system"' in page
    assert 'class="decision-map data-map"' in page
    assert page.count('class="decision-node') == 4
    assert "First economics checkpoint" in page
    assert "Trend and uncertainty update" in page
    assert "Mature net-revenue check" in page
    assert "Did the early decision hold up?" in page
    assert "Update offer size, targeting, and future decision thresholds." in page
    assert "短期高轉換，不等於長期淨收入成立。" in page
    assert "D14 先找出值得優先測試的品類；D180 再確認長期效益，據此安排資源。" in page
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
    assert expected["effectiveness"] not in page
    assert expected["economics"] in page
    economics_chart = (DOCS / "assets" / "chart_02_rolling_economics.svg").read_text(
        encoding="utf-8"
    )
    for experiment_id in ("EXP-001", "EXP-002", "EXP-003"):
        assert experiment_id in economics_chart
    assert "#ff6848" in economics_chart
    assert "Below zero" in economics_chart
    category_chart = (DOCS / "assets" / "chart_03_category_opportunity.svg").read_text(
        encoding="utf-8"
    )
    assert expected["category"] in category_chart
    fast_section = page.split('<section id="fast-decision">', 1)[1].split("</section>", 1)[0]
    for experiment_id in {row["experiment_id"] for row in metrics["registry"]}:
        for snapshot_day in (7, 14):
            snapshot = next(
                row
                for row in metrics["snapshots"]
                if row["experiment_id"] == experiment_id and row["snapshot_day"] == snapshot_day
            )
            assert f"{snapshot['posterior_mean_lift_pp']:+.2f}pp" not in fast_section
            assert f"{snapshot['prob_lift_gt_practical']:.1%}" not in fast_section
    assert len(metrics["registry"]) == 3
    assert len(metrics["snapshots"]) == 12
    assert len(metrics["rolling_economics"]) == 12
    assert len(metrics["learning_ledger"]) == 12
    assert len(metrics["reconciliation"]) == 66


def test_demo_preserves_evidence_action_and_human_automation_boundaries(built: tuple[dict, str]) -> None:
    metrics, page = built
    assert "The system computes evidence; people own the offer" in page
    assert "Human-owned action" in page
    assert "Recommended action" in page
    assert "Conversion-positive; long-term economics promising." in page
    assert "Conversion-positive; long-term net revenue non-positive." in page
    assert "Conversion-positive; long-term economics uncertain." in page
    for row in metrics["categories"]:
        assert row["evidence_status"]
        assert row["stakeholder_action"]
        assert row["stakeholder_action"] != "Scale"
    assert "guides resource allocation" in page.lower()
    assert "ANALYTICAL DATA FOUNDATION" in page
    assert "PUBLISHED EVIDENCE PRODUCTS" in page
    assert "Scenario config → normalized raw tables" not in page


def test_demo_removes_repeated_cards_and_folds_methods_by_default(built: tuple[dict, str]) -> None:
    _, page = built
    fast_section = page.split('<section id="fast-decision">', 1)[1].split("</section>", 1)[0]
    assert '<article class="fast-card">' not in page
    assert 'class="indicator-item"' not in page
    assert "EXP-001" not in fast_section
    assert "EXP-002" not in fast_section
    assert "EXP-003" not in fast_section
    assert page.count('<article class="experiment-card">') == 3
    assert page.count('class="durability-card ') == 3
    assert page.count('<div class="category-head">') == 1
    assert page.count('<div class="category-row">') == 3
    assert 'id="risk-modifier"' not in page
    assert 'class="risk-card"' not in page
    assert 'class="mini-card"' not in page
    assert 'class="category-card"' not in page
    assert '<details class="method-details">' in page
    assert '<details class="method-details" open>' not in page
    assert "Three experiment results" not in page
    assert "三輪實驗結果" not in page
    assert "chart_01_bayesian_effectiveness.svg" not in page
    assert "decision_loop.svg" not in page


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
    assert "一到兩週內，團隊要如何取得足以行動的決策資訊？" in page
    assert "如何在兩週內快速決策，而不是等滿 30 天才能確認？" in page
    for removed_copy in (
        "資深資料分析師 · 行銷",
        "利害關係人 JSON",
        "首次可行動讀數",
        "支援的決策",
        "背景持續成熟",
        "每位分派使用者淨收入",
        "轉換讀數",
        "後續讀數",
    ):
        assert removed_copy not in page
    assert 'class="hero-grid"' not in page
    for label in (
        "電商增長策略",
        "貝葉斯實驗設計",
        "D7/D14 敏捷決策",
        "LTV／淨收入校準",
        "SQL / Python",
    ):
        assert label in page
    assert 'data-i18n-en="Methodology &amp; Framework Assumptions" data-i18n-zh="技術架構與統計假設"' in page
    assert "技術架構與統計假設 (Methodology &amp; Framework Assumptions)" not in page
    assert page.count("<li>") == 9
    assert "全數數據皆為設定固定種子（Fixed Seed）之可重現模擬資料" in page
    assert "人均淨收入定義為總收入扣除折扣成本" in page
    assert "Leon Lai ｜ 貝葉斯成長實驗框架：基於合成數據之 PoC 概念驗證" in page


def test_removed_effectiveness_headline_remains_available_in_metrics_only(
    built: tuple[dict, str],
) -> None:
    metrics, page = built
    headline = metrics["chart_titles"]["effectiveness"]
    assert headline == "EXP-003 cleared the practical lift policy from D7 onward"
    assert "first cleared the practical lift policy" not in headline
    assert headline not in page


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
    readme = README_PATH.read_text(encoding="utf-8")
    assert "github.com/leonlaiyc/coupon-experiment-decision-framework" in page
    assert "/blob/main/sql/build_experiment_analysis.sql" in page
    assert 'href="data/stakeholder_metrics.json"' not in page
    assert 'href="favicon-l.svg"' in page
    assert (
        "https://leonlaiyc.github.io/coupon-experiment-decision-framework/"
        "?utm_source=github&utm_medium=referral&utm_campaign=portfolio"
    ) in readme
    assert readme.index("Explore the portfolio walkthrough") < readme.index("## Business problem")
    assert "[portfolio Demo](docs/index.html)" not in readme
    assert "stakeholder metrics" not in readme.lower()
    for visual in VISUAL_PATHS:
        assert f'src="assets/{visual.name}"' in page


def test_demo_uses_personal_ga4_measurement(built: tuple[dict, str]) -> None:
    _, page = built
    measurement_id = "G-7T6Q37M71H"
    loader = f"https://www.googletagmanager.com/gtag/js?id={measurement_id}"

    assert page.count(loader) == 1
    assert page.count(f'gtag("config", "{measurement_id}");') == 1
    assert page.index(loader) < page.index("</head>")


def test_repeat_build_is_byte_deterministic(built: tuple[dict, str]) -> None:
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    build_portfolio(verbose=False)
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in ARTIFACT_PATHS}
    assert before == after
