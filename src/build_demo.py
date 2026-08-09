"""Build the serializable metrics and static stakeholder case-study page."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .build_visuals import chart_titles
from .decision_tree import DecisionTreeResult
from .stakeholder_metrics import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_BOOTSTRAP_SEED,
    summarize_category_readouts,
    summarize_early_risk,
    summarize_effectiveness,
    summarize_mature_economics,
)


EARLY_DISCLAIMER = "No 180-day outcome is used here"
README_SUMMARY_START = "<!-- GENERATED:EXECUTIVE_SUMMARY:START -->"
README_SUMMARY_END = "<!-- GENERATED:EXECUTIVE_SUMMARY:END -->"


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def build_metrics(
    assigned: pd.DataFrame,
    stage3_early_only: pd.DataFrame,
    decision: DecisionTreeResult,
    reconciliation: pd.DataFrame,
) -> dict[str, Any]:
    """Compute stakeholder metrics from the reconciled assigned-user output."""
    effectiveness = summarize_effectiveness(assigned)
    early = summarize_early_risk(stage3_early_only)
    economics = summarize_mature_economics(
        assigned, iterations=DEFAULT_BOOTSTRAP_ITERATIONS, seed=DEFAULT_BOOTSTRAP_SEED
    )
    categories = summarize_category_readouts(
        assigned, iterations=DEFAULT_BOOTSTRAP_ITERATIONS, seed=DEFAULT_BOOTSTRAP_SEED
    )
    allocation = (
        assigned.groupby("group", sort=True).size().rename("n_assigned").reset_index()
    )
    allocation["share"] = allocation["n_assigned"] / len(assigned)
    payload: dict[str, Any] = {
        "build": {
            "artifact_version": 1,
            "simulation_seed": 42,
            "assigned_users": len(assigned),
            "data_classification": "Seeded, deterministic simulated data",
            "source_of_truth": "Reconciled SQL assigned-user output",
        },
        "overall": effectiveness,
        "early_risk": {
            "by_arm": _records(early["by_arm"]),
            "recommendation": early["recommendation"],
            "disclaimer": EARLY_DISCLAIMER,
            "decision": decision.decision,
            "rationale": decision.rationale,
        },
        "economics": {
            "by_arm": _records(economics["by_arm"]),
            "incremental": economics["incremental"],
            "net_revenue_bootstrap": {
                **economics["net_revenue_bootstrap"],
                "method": "Nonparametric user bootstrap, resampled independently within randomized arm",
            },
            "definition": "Net revenue is gross revenue minus discount cost; it is not profit or ROI.",
        },
        "allocation": _records(allocation),
        "categories": _records(categories),
        "reconciliation": _records(reconciliation),
        "limitations": [
            "All results are illustrative and use seeded, deterministic simulated data.",
            "Category comparisons use smaller subgroup samples, are exploratory, and are not adjusted for multiple comparisons; they do not establish definitive heterogeneous treatment effects.",
            "The Stage 3 read is a transparent rule-based v1, not a causal or production model.",
            "No individual LTV prediction is implemented.",
            "Realized LTV at 180 days is the simplified net-revenue proxy defined by this framework.",
            "Production use would require real instrumentation, rolling cohorts, a sustained holdout, and operational monitoring.",
        ],
    }
    payload["chart_titles"] = chart_titles(payload)
    return payload


def write_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def render_readme_summary(metrics: dict[str, Any]) -> str:
    """Render the generated README result block from reconciled metrics."""
    overall = metrics["overall"]
    economics = metrics["economics"]
    bootstrap = economics["net_revenue_bootstrap"]
    decision = metrics["early_risk"]["decision"]
    incremental_net = economics["incremental"]["incremental_net_revenue_per_user"]
    return f"""{README_SUMMARY_START}
### Illustrative Result

- Control: {overall['n_control']:,} users; {overall['control_rate']:.2%} first-purchase rate.
- Treatment: {overall['n_treatment']:,} users; {overall['treatment_rate']:.2%} first-purchase rate.
- Lift: {overall['lift_pp']:+.2f}pp (95% CI {overall['ci95_lower_pp']:+.2f} to {overall['ci95_upper_pp']:+.2f}pp).
- Incremental net revenue per assigned user: ${incremental_net:,.2f}
  (bootstrap 95% CI ${bootstrap['ci95_lower']:,.2f} to ${bootstrap['ci95_upper']:,.2f}).

### Decision

The coupon clears the initial effectiveness gate, but mature economics remain
uncertain. The provisional Stage 4 recommendation is **{decision}**: avoid broad
rollout, investigate category-level allocation, and retain a randomized holdout.
{README_SUMMARY_END}"""


def update_readme_summary(metrics: dict[str, Any], path: Path) -> None:
    """Replace the generated README block, failing if its boundary markers drift."""
    content = path.read_text(encoding="utf-8")
    if content.count(README_SUMMARY_START) != 1 or content.count(README_SUMMARY_END) != 1:
        raise ValueError("README generated-summary markers are missing or duplicated")
    prefix, remainder = content.split(README_SUMMARY_START, 1)
    _, suffix = remainder.split(README_SUMMARY_END, 1)
    path.write_text(prefix + render_readme_summary(metrics) + suffix, encoding="utf-8")


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _signed(value: float, suffix: str = "") -> str:
    return f"{value:+.2f}{suffix}"


def render_html(metrics: dict[str, Any]) -> str:
    """Render a standalone responsive page; every displayed result comes from metrics."""
    overall = metrics["overall"]
    economics = metrics["economics"]
    bootstrap = economics["net_revenue_bootstrap"]
    economics_arms = {row["arm"]: row for row in economics["by_arm"]}
    early_treatment = {
        row["read"]: row
        for row in metrics["early_risk"]["by_arm"]
        if row["arm"] == "treatment"
    }
    category_rows = "".join(
        f"""<tr><th scope=\"row\">{html.escape(str(row['primary_category']).title())}</th>
        <td>{int(row['n_control']):,} / {int(row['n_treatment']):,}</td>
        <td>{_signed(row['conversion_lift_pp'], ' pp')}<small class=\"interval\">95% CI {_signed(row['conversion_ci95_lower_pp'])} to {_signed(row['conversion_ci95_upper_pp'])} pp</small></td>
        <td>{_money(row['incremental_net_revenue_per_user'])}<small class=\"interval\">95% CI {_money(row['net_revenue_ci95_lower'])} to {_money(row['net_revenue_ci95_upper'])}</small></td>
        <td>{html.escape(row['evidence_status'])}</td>
        <td><span class=\"status\">{html.escape(row['stakeholder_action'])}</span></td></tr>"""
        for row in metrics["categories"]
    )
    allocation = " · ".join(
        f"{row['group'].title()} {int(row['n_assigned']):,} ({_pct(row['share'])})"
        for row in metrics["allocation"]
    )
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in metrics["limitations"])
    title = html.escape(metrics["chart_titles"]["effectiveness"])
    repository_url = "https://github.com/leonlaiyc/coupon-experiment-decision-framework"
    return f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
<title>Coupon Experiment Decision Framework — Simulated Case Study</title>
<meta name=\"description\" content=\"A reproducible, simulated coupon experiment case study connecting early signals to mature economics.\">
<style>
:root{{--ink:#17243d;--muted:#607089;--paper:#f5f7fa;--card:#fff;--accent:#146b8c;--line:#dce3eb;--good:#16705a;--warn:#9a5b15}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}}
a{{color:#0b607f}}a:focus-visible{{outline:3px solid #d78920;outline-offset:3px}}.wrap{{width:min(1120px,calc(100% - 32px));margin:auto}}
header{{background:#122038;color:#fff;padding:72px 0 64px}}.eyebrow{{font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;color:#a8d7e5;font-weight:700}}
h1{{font-size:clamp(2.25rem,6vw,4.6rem);line-height:1.02;max-width:900px;margin:.25em 0}}h2{{font-size:clamp(1.7rem,4vw,2.5rem);line-height:1.15;margin:0 0 .35em}}h3{{margin:.2em 0}}
.lede{{font-size:1.15rem;max-width:780px;color:#d8e3ee}}.hero-links{{display:flex;flex-wrap:wrap;gap:18px;margin-top:22px}}.hero-links a{{color:#b9e7f3;font-weight:700}}.business-question{{max-width:780px;margin-top:28px;padding:18px 20px;border-left:4px solid #6fc1d8;background:#1a2b45}}.business-question strong{{color:#a8d7e5;text-transform:uppercase;letter-spacing:.08em;font-size:.8rem}}.business-question p{{margin:.35em 0 0;font-size:1.08rem}}.hero-grid,.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}.hero-grid{{margin-top:36px}}
.hero-stat{{border-top:1px solid #4b5d76;padding-top:14px}}.hero-stat strong{{display:block;font-size:1.55rem}}main section{{padding:64px 0;border-bottom:1px solid var(--line)}}
.kicker{{color:var(--accent);font-weight:700}}.section-head{{max-width:760px;margin-bottom:28px}}.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px;box-shadow:0 8px 30px rgba(23,36,61,.05)}}
.metric strong{{font-size:1.7rem;display:block}}.metric span,.note{{color:var(--muted)}}figure{{margin:26px 0 0;background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px}}figure img{{display:block;width:100%;height:auto}}figcaption{{color:var(--muted);font-size:.9rem;padding:8px 8px 0}}
.risk{{background:#eaf2f6;border-left:5px solid var(--accent)}}.risk-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:18px}}.risk-grid div{{background:#fff;padding:14px;border-radius:9px}}.risk-grid strong{{display:block;font-size:1.35rem}}.risk-decision{{margin-top:18px;padding-top:16px;border-top:1px solid #bdd2dc}}.risk-decision strong{{display:block;font-size:1.1rem}}.risk-decision p{{margin:.35em 0 0}}
table{{width:100%;border-collapse:collapse;background:#fff}}th,td{{text-align:left;padding:13px;border-bottom:1px solid var(--line)}}thead th{{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}.table-wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:12px}}.status{{font-size:.82rem;font-weight:700;color:var(--accent)}}.interval{{display:block;color:var(--muted);font-size:.78rem;margin-top:2px}}
.loop{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;counter-reset:stage}}.loop div{{counter-increment:stage;background:#fff;border-top:4px solid var(--accent);padding:16px;border-radius:8px}}.loop div:before{{content:"0" counter(stage);font-weight:800;color:var(--accent)}}
.pipeline{{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#122038;color:#e8eef5;padding:18px;border-radius:10px;overflow:auto}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:760px){{header{{padding:52px 0}}.hero-grid,.grid{{grid-template-columns:1fr}}main section{{padding:48px 0}}.risk-grid{{grid-template-columns:1fr}}.loop{{grid-template-columns:1fr}}th,td{{white-space:nowrap}}}}
</style></head><body>
<header><div class=\"wrap\"><div class=\"eyebrow\">Coupon Experiment Decision Framework</div><h1>From coupon lift to a defensible rollout decision.</h1>
<p class=\"lede\">A simulated, randomized e-commerce growth analytics case study connecting a Day-30 read to early customer-quality signals, mature unit economics, and calibrated decision guardrails.</p>
<nav class=\"hero-links\" aria-label=\"Project resources\"><a href=\"{repository_url}\">GitHub repository</a><a href=\"{repository_url}/blob/main/sql/build_experiment_analysis.sql\">SQL analysis</a><a href=\"{repository_url}/blob/main/notebooks/coupon_experiment_walkthrough.ipynb\">Analytical notebook</a></nav>
<div class=\"business-question\"><strong>Business question</strong><p>A coupon increases first purchase. Should it be scaled broadly, adjusted, or targeted selectively?</p></div>
<div class=\"hero-grid\"><div class=\"hero-stat\"><span>Day-30 lift</span><strong>{_signed(overall['lift_pp'], ' pp')}</strong></div><div class=\"hero-stat\"><span>Incremental net / user</span><strong>{_money(economics['incremental']['incremental_net_revenue_per_user'])}</strong></div><div class=\"hero-stat\"><span>Stage 4 decision</span><strong>{html.escape(metrics['early_risk']['decision'])}</strong></div></div></div></header>
<main><section id=\"effectiveness\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">01 · Effectiveness</div><h2>{title}</h2><p>Intent-to-treat: every assigned user remains in the denominator.</p></div>
<div class=\"grid\"><div class=\"card metric\"><span>Control</span><strong>{_pct(overall['control_rate'])}</strong><span>n={overall['n_control']:,}</span></div><div class=\"card metric\"><span>Treatment</span><strong>{_pct(overall['treatment_rate'])}</strong><span>n={overall['n_treatment']:,}</span></div><div class=\"card metric\"><span>95% lift interval</span><strong>{_signed(overall['ci95_lower_pp'])} to {_signed(overall['ci95_upper_pp'])}</strong><span>percentage points</span></div></div>
<figure><img src=\"assets/chart_01_effectiveness.svg\" alt=\"Control and treatment Day-30 first-purchase rates with sample sizes and lift confidence interval.\"><figcaption>Two-proportion interval aligned to the Stage 4 primary-metric gate.</figcaption></figure></div></section>
<section id=\"early-risk\"><div class=\"wrap\"><div class=\"card risk\"><div class=\"kicker\">02–03 · Day-30 risk read</div><h2>Early signals describe who responded.</h2><p><strong>{EARLY_DISCLAIMER}.</strong> These reads use early observable behavior and do not substitute for mature economics.</p>
<div class=\"risk-grid\"><div><span>High quality read</span><strong>{_pct(early_treatment['quality_read']['high_share'])}</strong><small>Treatment users with a read</small></div><div><span>High borrowed-risk read</span><strong>{_pct(early_treatment['borrowed_risk_read']['high_share'])}</strong><small>Treatment purchasers with a read; descriptive, not causal</small></div><div><span>High discount dependency</span><strong>{_pct(early_treatment['discount_dependency_read']['high_share'])}</strong><small>Treatment users with a read</small></div></div><div class=\"risk-decision\"><span class=\"kicker\">Available at Day 30</span><strong>Provisional recommendation: {html.escape(metrics['early_risk']['decision'])}</strong><p>{html.escape(metrics['early_risk']['rationale'])} {html.escape(metrics['early_risk']['recommendation'])}</p></div></div></div></section>
<section id=\"economics\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">Mature economics</div><h2>{html.escape(metrics['chart_titles']['economics'])}</h2><p>At Day 180, revenue is summarized per assigned user—not per purchaser. Net revenue is not profit or ROI.</p></div>
<div class=\"grid\"><div class=\"card metric\"><span>Control net / user</span><strong>{_money(economics_arms['control']['net_revenue_per_user'])}</strong></div><div class=\"card metric\"><span>Treatment net / user</span><strong>{_money(economics_arms['treatment']['net_revenue_per_user'])}</strong></div><div class=\"card metric\"><span>Bootstrap 95% CI</span><strong>{_money(bootstrap['ci95_lower'])} to {_money(bootstrap['ci95_upper'])}</strong><span>{bootstrap['iterations']:,} resamples · seed {bootstrap['seed']}</span></div></div>
<figure><img src=\"assets/chart_02_economics.svg\" alt=\"Gross revenue, discount cost, and net revenue per assigned user by randomized arm.\"><figcaption>{html.escape(bootstrap['method'])}.</figcaption></figure></div></section>
<section id=\"categories\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">Allocation &amp; category opportunity</div><h2>{html.escape(metrics['chart_titles']['category'])}</h2><p>{allocation}</p></div>
<figure><img src=\"assets/chart_03_category_opportunity.svg\" alt=\"Category conversion lift against incremental net revenue per assigned user, with zero reference lines.\"><figcaption>Colors encode suggested stakeholder action; evidence status remains separate and neither is an automated rule.</figcaption></figure>
<div class=\"table-wrap\"><table><thead><tr><th>Category</th><th>n control / treatment</th><th>Lift &amp; 95% CI</th><th>Incremental net / user &amp; 95% CI</th><th>Evidence status</th><th>Suggested stakeholder action</th></tr></thead><tbody>{category_rows}</tbody></table></div>
<p class=\"note\"><strong>Exploratory:</strong> subgroup samples are smaller and intervals are not adjusted for multiple comparisons. These results prioritize follow-up targeting hypotheses; they do not establish definitive heterogeneous treatment effects. Keep a holdout and validate in another cycle before segment-level rollout.</p></div></section>
<section id=\"decision-loop\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">Decision loop</div><h2>One structure, methods that can improve.</h2></div><div class=\"loop\"><div><h3>Measurement Design</h3><p>Assignment, ITT outcome, guardrails.</p></div><div><h3>Early Signal Layer</h3><p>Observable engagement and intent.</p></div><div><h3>Early Read Model</h3><p>Transparent rule-based v1.</p></div><div><h3>Decision Mapping / Tree</h3><p>Green, Amber, Grey guardrails.</p></div><div><h3>Backtest &amp; Calibration Loop</h3><p>Compare reads with mature value.</p></div></div></div></section>
<section id=\"data-sql\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">Data &amp; SQL</div><h2>Rebuilt from raw events in one command.</h2><p>Inspect the <a href=\"{repository_url}/blob/main/sql/build_experiment_analysis.sql\">assigned-user SQL</a>, <a href=\"{repository_url}/blob/main/sql/category_experiment_readout.sql\">category SQL</a>, <a href=\"data/stakeholder_metrics.json\">machine-readable metrics</a>, and <a href=\"{repository_url}/blob/main/data/simulated_coupon_experiment.csv\">simulated canonical data</a>.</p></div>
<div class=\"pipeline\">py scripts/build_portfolio.py<br><br>Users + Experiment Exposures + Web Events + Orders + Coupon Redemptions<br>↓<br>DuckDB SQL Analysis Layer<br>↓<br>Assigned-user Experiment Dataset + SQL/Python Parity<br>↓<br>Python Statistical Analysis<br>↓<br>Stakeholder Decision Outputs → SVG + HTML</div></div></section>
<section id=\"methodology\"><div class=\"wrap\"><div class=\"section-head\"><div class=\"kicker\">Methodology &amp; limitations</div><h2>Transparent by design.</h2><p>Effectiveness uses a two-proportion z read with an unpooled 95% lift interval. Mature net-revenue uncertainty uses the documented deterministic bootstrap. Decision lanes provide guardrails—not an automated lookup table.</p></div><ul>{limitations}</ul></div></section></main>
<footer><div class=\"wrap\">Coupon Experiment Decision Framework · illustrative simulated data only.</div></footer></body></html>"""


def write_html(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(metrics), encoding="utf-8")
