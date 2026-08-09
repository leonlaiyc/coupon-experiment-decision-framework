"""Build the stakeholder JSON, responsive Demo, and generated README."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .build_visuals import chart_titles


EARLY_DISCLAIMER = "Available from Day 14 - a confidence modifier, not a long-term prediction"


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def build_metrics(
    *,
    assigned_users: int,
    policy: dict[str, Any],
    registry: pd.DataFrame,
    snapshots: pd.DataFrame,
    early_diagnostics: pd.DataFrame,
    rolling_economics: pd.DataFrame,
    categories: pd.DataFrame,
    ledger: pd.DataFrame,
    observed_conversion: pd.DataFrame,
    reconciliation: pd.DataFrame,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "build": {
            "artifact_version": 2,
            "simulation_seed": 42,
            "assigned_users": assigned_users,
            "experiments": len(registry),
            "data_classification": "Seeded, deterministic simulated data",
            "source_of_truth": "Experiment-aware SQL output reconciled to normalized raw tables",
        },
        "policy": policy,
        "selected_experiment_id": str(registry.sort_values("iteration").iloc[-1]["experiment_id"]),
        "selected_category_experiment_id": "EXP-002",
        "registry": _records(registry),
        "snapshots": _records(snapshots),
        "early_diagnostics": _records(early_diagnostics),
        "rolling_economics": _records(rolling_economics),
        "categories": _records(categories),
        "learning_ledger": _records(ledger),
        "observed_cumulative_conversion": _records(observed_conversion),
        "reconciliation": _records(reconciliation),
        "limitations": [
            "All cohorts and results are seeded, deterministic simulated data; no company or proprietary data is used.",
            "Beta(1,1) priors and decision thresholds are illustrative configuration, not universal statistical standards.",
            "Posterior probabilities depend on the model, prior, decision policy, and simulated batch-cohort design.",
            "Early behavioral reads are provisional risk screens, not individual predictions or causal classifications.",
            "The timing-pattern comparison among purchasers is descriptive, not a causal treatment effect.",
            "Category evidence is exploratory and is not protected from multiplicity merely because inference is Bayesian.",
            "Net revenue is gross revenue minus modeled discount cost; it is not profit, ROI, or contribution margin.",
            "The multi-experiment sequence is a simulated operating scenario, not a production deployment claim.",
            "Each materially different experiment starts from the same documented weak prior; posteriors are not silently carried forward.",
        ],
    }
    payload["chart_titles"] = chart_titles(payload)
    return payload


def write_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _pp(value: float) -> str:
    return f"{value:+.2f}pp"


def _money(value: float) -> str:
    return f"${value:+,.2f}"


def _plain_decision_state(state: str) -> str:
    return {
        "PROCEED CANDIDATE": "Proceed candidate",
        "RISK-CONSTRAINED PROCEED": "Proceed with limited scope",
        "CONTINUE COLLECTING": "Keep collecting",
        "FUTILITY / STOP CANDIDATE": "Futile / stop candidate",
    }.get(state, state.title())


def render_html(metrics: dict[str, Any]) -> str:
    selected = metrics["selected_experiment_id"]
    category_source = metrics["selected_category_experiment_id"]
    registry = sorted(metrics["registry"], key=lambda row: row["iteration"])
    snapshots = metrics["snapshots"]
    selected_snapshots = [row for row in snapshots if row["experiment_id"] == selected]
    early_by_id = {row["experiment_id"]: row for row in metrics["early_diagnostics"]}
    selected_economics = [
        row for row in metrics["rolling_economics"] if row["experiment_id"] == selected
    ]

    snapshots_by_key = {
        (row["experiment_id"], row["snapshot_day"]): row for row in snapshots
    }
    d7_proceed_count = sum(
        snapshots_by_key[(row["experiment_id"], 7)]["decision_state"]
        == "PROCEED CANDIDATE"
        for row in registry
    )
    d14_limited_count = sum(
        snapshots_by_key[(row["experiment_id"], 14)]["decision_state"]
        == "RISK-CONSTRAINED PROCEED"
        for row in registry
    )

    fast_decision_cards = []
    risk_modifier_cards = []
    durability_cards = []
    for row in registry:
        experiment_id = row["experiment_id"]
        d7 = snapshots_by_key[(experiment_id, 7)]
        d14 = snapshots_by_key[(experiment_id, 14)]
        early = early_by_id[experiment_id]
        d180 = next(
            item
            for item in metrics["rolling_economics"]
            if item["experiment_id"] == experiment_id and item["horizon_day"] == 180
        )
        fast_decision_cards.append(
            f"""<article class="fast-card"><div class="meta">{experiment_id} · {html.escape(row['experiment_name'])}</div>
            <h3>{html.escape(_plain_decision_state(d14['decision_state']))}</h3>
            <div class="fast-read"><span>D7</span><strong>{_pp(d7['posterior_mean_lift_pp'])}</strong><small>P(meaningful lift) {_pct(d7['prob_lift_gt_practical'])}</small></div>
            <div class="fast-read"><span>D14</span><strong>{_pp(d14['posterior_mean_lift_pp'])}</strong><small>P(meaningful lift) {_pct(d14['prob_lift_gt_practical'])}</small></div>
            <p><strong>Decision available by D14:</strong> {html.escape(_plain_decision_state(d14['decision_state']))}.</p></article>"""
        )
        scope = (
            "Keep the next move narrow while the broad offer matures."
            if d14["decision_state"] == "RISK-CONSTRAINED PROCEED"
            else "The early read does not require an added scope restriction."
        )
        risk_modifier_cards.append(
            f"""<article class="risk-card"><div class="meta">{experiment_id} · D14 modifier</div>
            <h3>{html.escape(_plain_decision_state(d14['decision_state']))}</h3>
            <p>Customer-quality pattern: <strong>{html.escape(early['quality_flag'])}</strong><br>
            Discount dependence: <strong>{html.escape(early['discount_dependency_flag'])}</strong><br>
            Purchase-timing caution: <strong>{html.escape(early['borrowed_risk_flag'])}</strong></p>
            <p class="scope"><strong>Scope implication:</strong> {scope}</p></article>"""
        )
        durable = d180["net_credible_interval_low"] > 0
        durability_cards.append(
            f"""<article class="durability-card {'held' if durable else 'uncertain'}"><div class="meta">{experiment_id} · background result</div>
            <h3>{'Held up' if durable else 'Durable economics not established'}</h3>
            <p><strong>{_money(d180['delta_net_revenue_per_user'])}</strong> net revenue / assigned user</p>
            <p>95% credible interval {_money(d180['net_credible_interval_low'])} to {_money(d180['net_credible_interval_high'])}</p>
            <p class="action"><strong>Human action:</strong> {'Scale the targeted design narrowly.' if durable else 'Do not broadly scale this design.'}</p></article>"""
        )

    experiment_cards = []
    for row in registry:
        experiment_id = row["experiment_id"]
        decisive = next(
            snapshot
            for snapshot in snapshots
            if snapshot["experiment_id"] == experiment_id
            and snapshot["snapshot_day"] == row["early_decision_day"]
        )
        experiment_cards.append(
            f"""<article class="experiment-card">
            <div class="meta">Iteration {row['iteration']} · Launch calendar D{row['start_day']}</div>
            <h3>{html.escape(row['experiment_name'])}</h3>
            <p>{html.escape(row['hypothesis'])}</p>
            <dl><div><dt>Strategy</dt><dd>{html.escape(row['treatment_description'])}</dd></div>
            <div><dt>D{row['early_decision_day']} evidence</dt><dd>{_pp(decisive['posterior_mean_lift_pp'])} · P(&gt; practical) {_pct(decisive['prob_lift_gt_practical'])}</dd></div>
            <div><dt>Risk read</dt><dd>{html.escape(decisive['early_risk_status'])}</dd></div>
            <div><dt>Decision state</dt><dd>{html.escape(_plain_decision_state(decisive['decision_state']))}</dd></div>
            <div><dt>Known at launch</dt><dd>{'No prior experiment evidence' if not row['source_experiment_id'] else f"{row['source_experiment_id']} evidence through D{int(row['source_snapshot_day'])} only"}</dd></div></dl>
            <p class="human"><strong>Human change:</strong> {html.escape(row['human_decision'])}</p>
            </article>"""
        )

    snapshot_cards = "".join(
        f"""<div class="mini-card"><span>D{row['snapshot_day']}</span>
        <strong>{_pp(row['posterior_mean_lift_pp'])}</strong>
        <small>95% CrI {_pp(row['credible_interval_low_pp'])} to {_pp(row['credible_interval_high_pp'])}</small>
        <small>P(lift &gt; 0) {_pct(row['prob_lift_gt_zero'])}</small>
        <small>P(lift &gt; practical) {_pct(row['prob_lift_gt_practical'])}</small>
        <em>{html.escape(row['decision_state'])}</em></div>"""
        for row in selected_snapshots
    )

    economics_cards = "".join(
        f"""<div class="mini-card"><span>D{row['horizon_day']}</span>
        <strong>{_money(row['delta_net_revenue_per_user'])}</strong>
        <small>Net revenue / assigned user</small>
        <small>95% CrI {_money(row['net_credible_interval_low'])} to {_money(row['net_credible_interval_high'])}</small>
        <em>P(delta &gt; 0) {_pct(row['prob_net_revenue_gt_zero'])}</em></div>"""
        for row in selected_economics
    )

    category_cards = "".join(
        f"""<article class="category-card"><h3>{html.escape(str(row['primary_category']).title())}</h3>
        <p><strong>Early prioritization:</strong> D14 P(lift &gt; practical) {_pct(row['early_d14_prob_lift_gt_practical'])}</p>
        <p><strong>Mature calibration:</strong> D30 lift {_pp(row['posterior_mean_lift_pp'])}; D180 P(delta net &gt; 0) {_pct(row['prob_delta_net_revenue_gt_zero'])}</p>
        <p class="evidence">{html.escape(row['evidence_status'])}</p>
        <p class="action">Suggested action: {html.escape(row['stakeholder_action'])}</p></article>"""
        for row in metrics["categories"]
        if row["experiment_id"] == category_source
    )
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in metrics["limitations"])
    repository_url = "https://github.com/leonlaiyc/coupon-experiment-decision-framework"
    practical = metrics["policy"]["minimum_practical_lift_pp"]

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leon Lai · Bayesian Growth Experiment Portfolio</title>
<meta name="description" content="A simulated e-commerce growth experiment system connecting fast Bayesian decisions, early risk, and rolling economics.">
<meta name="author" content="Leon Lai">
<meta name="theme-color" content="#122038">
<meta property="og:title" content="Leon Lai · Bayesian Growth Experiment Portfolio">
<meta property="og:description" content="Fast D7-D14 growth decisions with behavioral risk context and background economics calibration.">
<meta property="og:type" content="website">
<meta property="og:url" content="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="canonical" href="https://leonlaiyc.github.io/coupon-experiment-decision-framework/">
<link rel="icon" type="image/svg+xml" href="favicon.svg">
<style>
:root{{--ink:#17243d;--muted:#607089;--paper:#f4f7f9;--card:#fff;--teal:#146b8c;--green:#16705a;--amber:#9a5b15;--line:#dce3eb;--navy:#122038}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;overflow-x:hidden}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;overflow-x:hidden}}
a{{color:#0b607f}}a:focus-visible{{outline:3px solid #d78920;outline-offset:3px}}.wrap{{width:min(1160px,calc(100% - 32px));margin:auto}}
header{{background:var(--navy);color:white;padding:24px 0 58px}}.eyebrow,.kicker,.meta{{font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;font-weight:800;color:#72c1d6}}
.site-brand{{display:flex;align-items:center;justify-content:space-between;padding-bottom:46px}}.brand{{display:inline-flex;align-items:center;gap:12px;color:white;text-decoration:none}}.brand-mark{{display:grid;place-items:center;width:44px;height:44px;border:1px solid #49617d;border-radius:11px;color:#72c1d6;font-weight:900;letter-spacing:-.08em}}.brand-copy strong,.brand-copy small{{display:block}}.brand-copy small{{color:#9fb4c8;font-size:.75rem}}.brand-role{{color:#9fb4c8;font-size:.82rem;text-transform:uppercase;letter-spacing:.08em}}
h1{{font-size:clamp(2.35rem,6vw,4.9rem);line-height:1.02;max-width:980px;margin:.18em 0}}h2{{font-size:clamp(1.75rem,4vw,2.6rem);line-height:1.15;margin:0 0 .35em}}h3{{margin:.15em 0 .45em}}.lede{{font-size:1.18rem;max-width:820px;color:#d7e4ee}}
.chips,.links{{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}}.chip{{padding:7px 11px;border:1px solid #49617d;border-radius:999px;color:#d8e8f1;font-size:.84rem}}.links a{{color:#b9e7f3;font-weight:700;margin-right:14px}}
.hero-grid,.grid-3,.experiment-grid,.category-grid,.metrics-grid,.fast-grid,.risk-modifier-grid,.durability-grid{{display:grid;gap:16px}}.hero-grid{{grid-template-columns:repeat(3,1fr);margin-top:34px}}.hero-stat{{border-top:1px solid #4b5d76;padding-top:12px}}.hero-stat strong{{display:block;font-size:1.55rem}}
main section{{padding:64px 0;border-bottom:1px solid var(--line)}}.section-head{{max-width:790px;margin-bottom:28px}}.grid-3{{grid-template-columns:repeat(3,1fr)}}.card,.experiment-card,.category-card,.mini-card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;box-shadow:0 8px 28px rgba(23,36,61,.045)}}
.mechanism strong{{display:block;color:var(--teal);margin-bottom:5px}}figure{{margin:24px 0 0;background:white;border:1px solid var(--line);border-radius:14px;padding:14px}}figure img{{display:block;width:100%;height:auto}}figcaption,.note{{color:var(--muted);font-size:.9rem;padding:8px 6px 0}}
.fast-grid,.risk-modifier-grid,.durability-grid{{grid-template-columns:repeat(3,1fr)}}.fast-card,.risk-card,.durability-card{{background:white;border:1px solid var(--line);border-radius:14px;padding:20px}}.fast-card h3,.risk-card h3{{color:var(--teal)}}.fast-read{{display:grid;grid-template-columns:auto 1fr;column-gap:12px;border-top:1px solid var(--line);padding:10px 0}}.fast-read span{{font-weight:800;color:var(--teal)}}.fast-read small{{grid-column:2;color:var(--muted)}}
.state-strip{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:0 0 26px}}.state-strip div{{background:#eaf2f6;border-radius:10px;padding:13px}}.state-strip strong{{display:block}}.scope{{border-left:3px dashed var(--amber);padding-left:10px}}.durability-card{{border-top:5px solid var(--amber)}}.durability-card.held{{border-top-color:var(--green)}}.durability-card .action{{color:#684616}}.finding{{background:var(--navy);color:white;border-radius:14px;padding:24px;margin:28px 0}}.finding h3{{font-size:1.45rem}}.finding p{{color:#d7e4ee}}
.experiment-grid{{grid-template-columns:repeat(3,1fr)}}.experiment-card .meta{{color:var(--teal)}}dl{{margin:16px 0}}dl div{{border-top:1px solid var(--line);padding:9px 0}}dt{{font-size:.75rem;text-transform:uppercase;color:var(--muted);font-weight:700}}dd{{margin:2px 0}}.human{{border-left:3px dashed var(--amber);padding-left:10px;color:#684616}}
.metrics-grid{{grid-template-columns:repeat(4,1fr);margin-top:20px}}.mini-card span{{font-weight:800;color:var(--teal)}}.mini-card strong{{display:block;font-size:1.35rem;margin:.2em 0}}.mini-card small,.mini-card em{{display:block;color:var(--muted);font-size:.8rem;font-style:normal;margin-top:5px}}.mini-card em{{color:var(--amber);font-weight:800}}
.risk-panel{{background:#eaf2f6;border-left:5px solid var(--teal)}}.risk-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:18px}}.risk-grid div{{background:white;border-radius:9px;padding:14px}}.risk-grid strong{{display:block;font-size:1.25rem}}.category-grid{{grid-template-columns:repeat(3,1fr)}}.category-card .evidence{{font-weight:800}}.category-card .action{{color:var(--amber)}}
.two-clock{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.clock{{padding:22px;border-radius:14px;background:white;border-top:5px solid var(--teal)}}.clock.slow{{border-color:var(--green)}}.pipeline{{font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--navy);color:#e8eef5;padding:18px;border-radius:10px;white-space:normal}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:850px){{.hero-grid,.experiment-grid,.category-grid,.fast-grid,.risk-modifier-grid,.durability-grid{{grid-template-columns:1fr}}.grid-3,.metrics-grid{{grid-template-columns:repeat(2,1fr)}}.two-clock{{grid-template-columns:1fr}}}}
@media(max-width:520px){{header{{padding:18px 0 48px}}.site-brand{{padding-bottom:34px}}.brand-role{{display:none}}main section{{padding:44px 0}}.wrap{{width:min(100% - 22px,1160px)}}.grid-3,.metrics-grid,.risk-grid,.state-strip{{grid-template-columns:1fr}}figure{{padding:8px}}h1{{font-size:2.3rem}}}}
</style></head><body>
<header id="top"><div class="wrap"><div class="site-brand"><a class="brand" href="#top" aria-label="Leon Lai portfolio home"><span class="brand-mark" aria-hidden="true">LL</span><span class="brand-copy"><strong>Leon Lai</strong><small>Growth Analytics Portfolio</small></span></a><span class="brand-role">Senior Data Analyst · Marketing</span></div><div class="eyebrow">LEON LAI · BAYESIAN GROWTH EXPERIMENT PORTFOLIO</div><h1>You do not have to wait 30 days to make the next move.</h1>
<p class="lede"><strong>By D7 to D14, the team gets an actionable decision state, how much to trust it, and the specific reason to keep the rollout narrow.</strong> Long-term economics continue in the background and sharpen the next fast decision.</p>
<div class="chips"><span class="chip">Simulated deterministic data</span><span class="chip">SQL</span><span class="chip">Python</span><span class="chip">Bayesian experimentation</span><span class="chip">E-commerce growth analytics</span></div>
<nav class="links" aria-label="Project links"><a href="{repository_url}">GitHub</a><a href="{repository_url}/blob/main/sql/build_experiment_analysis.sql">SQL analysis</a><a href="data/stakeholder_metrics.json">Stakeholder JSON</a></nav>
<div class="hero-grid"><div class="hero-stat"><span>Actionable first read</span><strong>D7</strong></div><div class="hero-stat"><span>D7 proceed candidates</span><strong>{d7_proceed_count} of {len(registry)}</strong></div><div class="hero-stat"><span>D14 decisions narrowed by risk</span><strong>{d14_limited_count} of {len(registry)}</strong></div></div></div></header>
<main>
<section id="fast-decision"><div class="wrap"><div class="section-head"><div class="kicker">1 · The fast decision</div><h2>Act at D7 to D14—not after a 30-day wait.</h2><p>The conversion read answers one practical question: is the offer promising enough to move, too uncertain to call, or unlikely to help?</p></div><div class="state-strip"><div><strong>Proceed candidate</strong>Evidence supports the next decision layer.</div><div><strong>Keep collecting</strong>The result is still too uncertain.</div><div><strong>Futile / stop candidate</strong>The chance of any positive lift is low.</div></div><div class="fast-grid">{''.join(fast_decision_cards)}</div><h3>{html.escape(metrics['chart_titles']['effectiveness'])}</h3><figure><img src="assets/chart_01_bayesian_effectiveness.svg" alt="Sequential conversion evidence available at D7, D14, D21, and D30."><figcaption><strong>Decision supported:</strong> proceed, keep collecting, or stop based on conversion evidence; the D14 modifier determines whether proceeding should stay limited in scope.</figcaption></figure><div class="metrics-grid">{snapshot_cards}</div></div></section>
<section id="system"><div class="wrap"><div class="section-head"><div class="kicker">2 · Two clocks</div><h2>The fast track launches the next test while value keeps maturing underneath.</h2><p>Solid arrows are automated evidence steps. Dashed arrows are human choices about offer size, targeting, and rollout. The slow track feeds future calibration; it is not a launch dependency.</p></div><figure><img src="assets/decision_loop.svg" alt="Fast D7 and D14 decision track above a slower background economics calibration track."><figcaption><strong>Decision supported:</strong> when the team can launch the next experiment, what is computed automatically, and where human judgment changes the business intervention.</figcaption></figure></div></section>
<section id="iteration"><div class="wrap"><div class="section-head"><div class="kicker">3 · Fast iteration in practice</div><h2>Three experiments launched on a roughly two-week cadence.</h2><p>EXP-002 launched at calendar D15 using only EXP-001 evidence through D14. EXP-003 launched at calendar D30 using only EXP-002 evidence through its D14 checkpoint. Later outcomes were not available to those choices.</p></div><figure><img src="assets/experiment_iteration.svg" alt="Three overlapping experiments with D14 evidence boundaries and background economics checkpoints."><figcaption><strong>Decision supported:</strong> launch timing for the next test, with the “known at that moment” boundary made explicit.</figcaption></figure><div class="experiment-grid">{''.join(experiment_cards)}</div></div></section>
<section id="risk-modifier"><div class="wrap"><div class="section-head"><div class="kicker">4 · The D14 confidence modifier</div><h2>A promising result can proceed without pretending every conversion is durable.</h2><p><strong>{EARLY_DISCLAIMER}.</strong> The behavioral read does not veto a launch. It tells the team when to keep the scope limited because purchases may simply have happened earlier than they otherwise would, or because users appear unusually discount-dependent.</p></div><div class="grid-3"><div class="card mechanism"><strong>New demand</strong>Purchases unlikely to occur without the offer.</div><div class="card mechanism"><strong>Purchases shifted earlier</strong>Purchases that may have happened later anyway.</div><div class="card mechanism"><strong>Discount-dependent response</strong>Conversion that may not translate into durable customer value.</div></div><div class="risk-modifier-grid">{''.join(risk_modifier_cards)}</div><p class="note">The purchase-timing comparison is among purchasers and is descriptive, not a causal treatment effect or an individual label.</p></div></section>
<section id="economics"><div class="wrap"><div class="section-head"><div class="kicker">5 · Background calibration</div><h2>The later read tells us whether the fast signal deserved trust.</h2><p>It does not block today’s experiment decision. It improves the next decision by showing which early patterns translated into durable net revenue.</p></div><div class="finding"><h3>Headline finding</h3><p>EXP-001 and EXP-002 showed strong short-term conversion, but their D180 economic intervals still crossed zero. EXP-003—after narrowing the offer to apparel and grocery—held up on both conversion and net revenue.</p><strong>Recommended human action: narrowly scale EXP-003; do not broadly scale EXP-001 or EXP-002.</strong></div><div class="durability-grid">{''.join(durability_cards)}</div><h3>{html.escape(metrics['chart_titles']['economics'])}</h3><figure><img src="assets/chart_02_rolling_economics.svg" alt="Background net-revenue calibration at D30, D60, D90, and D180."><figcaption><strong>Decision supported:</strong> whether to broaden, keep narrow, or revise the offer in future cycles—not whether the next experiment may launch today.</figcaption></figure><div class="metrics-grid">{economics_cards}</div></div></section>
<section id="categories"><div class="wrap"><div class="section-head"><div class="kicker">6 · Category action</div><h2>{html.escape(metrics['chart_titles']['category'])}</h2><p>At D14, category evidence prioritizes what to test next; that is why apparel and grocery became EXP-003. After value matures, the same view informs whether a narrow rollout should expand. It is exploratory evidence, not automatic authorization.</p></div><figure><img src="assets/chart_03_category_opportunity.svg" alt="Category evidence for next-test selection and later rollout review."><figcaption><strong>Decision supported:</strong> which categories deserve the next test now, and which deserve selective rollout review after economics mature.</figcaption></figure><div class="category-grid">{category_cards}</div></div></section>
<section id="data"><div class="wrap"><div class="section-head"><div class="kicker">Data &amp; SQL</div><h2>One experiment-aware analytical spine.</h2><p>Distinct cohorts flow through normalized users, exposures, events, orders, and redemptions. Reusable DuckDB SQL produces horizon-specific assigned-user outputs across all experiments.</p></div><div class="pipeline">Scenario config → normalized raw tables → experiment-aware SQL → SQL/Python parity → Bayesian snapshots + rolling economics → learning ledger → stakeholder evidence</div></div></section>
<section id="method"><div class="wrap"><div class="section-head"><div class="kicker">Methods, validation &amp; limitations</div><h2>Credibility supports the decision story—it does not lead it.</h2><p>The primary decision engine uses independent Beta(1,1) priors, a configurable {practical:.1f}pp business threshold, normalized event-level SQL, and deterministic SQL/Python reconciliation. SRM remains a separate assignment-integrity check.</p></div><ul>{limitations}</ul></div></section>
</main><footer><div class="wrap">Leon Lai · Bayesian Growth Experiment Portfolio · illustrative simulated data only.</div></footer></body></html>"""


def write_html(metrics: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(metrics), encoding="utf-8")


def render_readme(metrics: dict[str, Any]) -> str:
    selected = metrics["selected_experiment_id"]
    latest = next(
        row
        for row in metrics["snapshots"]
        if row["experiment_id"] == selected and row["snapshot_day"] == 30
    )
    mature = next(
        row
        for row in metrics["rolling_economics"]
        if row["experiment_id"] == selected and row["horizon_day"] == 180
    )
    return f"""# Bayesian Growth Experiment Decision Framework

A reproducible, simulated e-commerce experimentation system for making fast
decisions without mistaking short-term conversion lift for durable value.

## Business problem

A coupon can increase short-term conversion through genuine incremental demand,
pulled-forward demand, or discount-dependent behavior. This project therefore
does not treat conversion lift as the final rollout answer and does not claim to
identify individual users causally.

## Operating model

The framework runs two clocks:

- **Fast operating loop:** D7 / D14 / D21 / D30 Bayesian conversion updates,
  Day-14 behavioral risk diagnostics, a provisional evidence state, and a human
  decision about the next experiment.
- **Slow calibration loop:** D30 / D60 / D90 / D180 Bayesian assigned-user
  economics that test whether short-term decisions translated into durable value.

The slow loop does not block the fast loop. EXP-002 launches after EXP-001 D14,
and EXP-003 launches after EXP-002 D14, while earlier cohorts continue maturing.

## Why Bayesian

Instead of centering the stakeholder decision on rejection of a null hypothesis,
the primary engine estimates decision-relevant quantities such as
`P(treatment > control)` and `P(lift > minimum practical lift)`.

Each experiment starts with independent `Beta(1, 1)` priors. The illustrative
policy requires at least {metrics['policy']['minimum_users_per_arm']} assigned users per arm and uses a configurable
minimum practical lift of {metrics['policy']['minimum_practical_lift_pp']:.1f} percentage point. These are scenario settings,
not universal statistical thresholds. SRM remains a separate randomization and
instrumentation quality check.

## Current simulated output

For {selected} at D30:

- Posterior mean conversion lift: {_pp(latest['posterior_mean_lift_pp'])}
- 95% credible interval: {_pp(latest['credible_interval_low_pp'])} to {_pp(latest['credible_interval_high_pp'])}
- P(lift > practical threshold): {_pct(latest['prob_lift_gt_practical'])}
- Evidence state: **{latest['decision_state']}**

At D180, posterior mean delta net revenue per assigned user is
{_money(mature['delta_net_revenue_per_user'])}, with P(delta > 0) of
{_pct(mature['prob_net_revenue_gt_zero'])}. Net revenue is not profit or ROI.

## Experiment program

| Experiment | Launch | Strategy | Evidence source for next design |
|---|---:|---|---|
| EXP-001 Broad Coupon | D0 | $10 broad offer | Its D14 evidence informs EXP-002 |
| EXP-002 Offer Refinement | D15 | $7 broad offer | Its D14 evidence informs EXP-003 |
| EXP-003 Targeting Refinement | D30 | $7 apparel + grocery offer | Ongoing selective-rollout review |

Prior results influence hypotheses and human choices, not the next experiment's
prior. Temporal checks prevent a design from citing evidence unavailable at its
launch time.

## Analytical architecture

1. Scenario configuration and coherent potential first-purchase timing DGP
2. Normalized users, experiment exposures, web events, orders, redemptions
3. Reusable experiment-aware DuckDB SQL with horizon reconciliation
4. Beta-Binomial sequential conversion posteriors
5. Day-14 quality, discount-dependency, and purchaser-conditioned borrowed-risk diagnostics
6. Bayesian bootstrap rolling economics using all assigned users
7. Category evidence for next-test prioritization and mature calibration
8. Auditable experiment learning ledger and generated stakeholder Demo

## Run

```bash
# macOS / Linux
python scripts/build_portfolio.py

# Windows on the documented local environment
py scripts/build_portfolio.py

py -m pytest -q
```

The build regenerates the simulated cohorts, normalized tables, SQL outputs,
Bayesian artifacts, diagrams, charts, stakeholder JSON, Demo, and this summary.

## Data and SQL

- `sql/build_experiment_analysis.sql` reads normalized users, exposures, events,
  orders, and redemptions and emits one row per assigned user per experiment.
- `sql/category_experiment_readout.sql` reuses that assigned-user output.
- SQL/Python parity covers experiment and arm counts, D7/D14/D21/D30 conversion,
  D30/D60/D90/D180 economics, and category sample sizes.

## Critical limitations

- All data and the three-experiment operating sequence are deterministic simulation.
- Priors, thresholds, DGP parameters, and business actions are illustrative.
- Early behavioral signals are risk screens, not future-LTV predictions.
- Borrowed-risk comparisons condition on purchasers and are descriptive, not causal.
- Category analysis is exploratory and retains multiplicity concerns.
- Bayesian probabilities depend on model and prior assumptions.
- No individual causal classification, production deployment, profit, ROI, or
  contribution-margin model is claimed.

## Demo

Open the generated [portfolio Demo](docs/index.html) or inspect the
[stakeholder metrics](docs/data/stakeholder_metrics.json).
"""


def write_readme(metrics: dict[str, Any], path: Path) -> None:
    path.write_text(render_readme(metrics), encoding="utf-8")
