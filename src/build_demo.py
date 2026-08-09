"""Build the stakeholder JSON, responsive Demo, and generated README."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .build_visuals import chart_titles


EARLY_DISCLAIMER = "Available from Day 14 · diagnostic, not long-term prediction"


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
            "The borrowed-risk arm comparison is purchaser-conditioned and descriptive, not a causal treatment effect.",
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


def render_html(metrics: dict[str, Any]) -> str:
    selected = metrics["selected_experiment_id"]
    category_source = metrics["selected_category_experiment_id"]
    registry = sorted(metrics["registry"], key=lambda row: row["iteration"])
    snapshots = metrics["snapshots"]
    selected_snapshots = [row for row in snapshots if row["experiment_id"] == selected]
    selected_latest = next(row for row in selected_snapshots if row["snapshot_day"] == 30)
    early_by_id = {row["experiment_id"]: row for row in metrics["early_diagnostics"]}
    selected_early = early_by_id[selected]
    selected_economics = [
        row for row in metrics["rolling_economics"] if row["experiment_id"] == selected
    ]
    mature = next(row for row in selected_economics if row["horizon_day"] == 180)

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
            <div><dt>Decision state</dt><dd>{html.escape(decisive['decision_state'])}</dd></div></dl>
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
<title>Bayesian Growth Experiment Decision Framework</title>
<meta name="description" content="A simulated e-commerce growth experiment system connecting fast Bayesian decisions, early risk, and rolling economics.">
<style>
:root{{--ink:#17243d;--muted:#607089;--paper:#f4f7f9;--card:#fff;--teal:#146b8c;--green:#16705a;--amber:#9a5b15;--line:#dce3eb;--navy:#122038}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;overflow-x:hidden}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;overflow-x:hidden}}
a{{color:#0b607f}}a:focus-visible{{outline:3px solid #d78920;outline-offset:3px}}.wrap{{width:min(1160px,calc(100% - 32px));margin:auto}}
header{{background:var(--navy);color:white;padding:72px 0 58px}}.eyebrow,.kicker,.meta{{font-size:.76rem;letter-spacing:.1em;text-transform:uppercase;font-weight:800;color:#72c1d6}}
h1{{font-size:clamp(2.35rem,6vw,4.9rem);line-height:1.02;max-width:980px;margin:.18em 0}}h2{{font-size:clamp(1.75rem,4vw,2.6rem);line-height:1.15;margin:0 0 .35em}}h3{{margin:.15em 0 .45em}}.lede{{font-size:1.18rem;max-width:820px;color:#d7e4ee}}
.chips,.links{{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}}.chip{{padding:7px 11px;border:1px solid #49617d;border-radius:999px;color:#d8e8f1;font-size:.84rem}}.links a{{color:#b9e7f3;font-weight:700;margin-right:14px}}
.hero-grid,.grid-3,.experiment-grid,.category-grid,.metrics-grid{{display:grid;gap:16px}}.hero-grid{{grid-template-columns:repeat(3,1fr);margin-top:34px}}.hero-stat{{border-top:1px solid #4b5d76;padding-top:12px}}.hero-stat strong{{display:block;font-size:1.55rem}}
main section{{padding:64px 0;border-bottom:1px solid var(--line)}}.section-head{{max-width:790px;margin-bottom:28px}}.grid-3{{grid-template-columns:repeat(3,1fr)}}.card,.experiment-card,.category-card,.mini-card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;box-shadow:0 8px 28px rgba(23,36,61,.045)}}
.mechanism strong{{display:block;color:var(--teal);margin-bottom:5px}}figure{{margin:24px 0 0;background:white;border:1px solid var(--line);border-radius:14px;padding:14px}}figure img{{display:block;width:100%;height:auto}}figcaption,.note{{color:var(--muted);font-size:.9rem;padding:8px 6px 0}}
.experiment-grid{{grid-template-columns:repeat(3,1fr)}}.experiment-card .meta{{color:var(--teal)}}dl{{margin:16px 0}}dl div{{border-top:1px solid var(--line);padding:9px 0}}dt{{font-size:.75rem;text-transform:uppercase;color:var(--muted);font-weight:700}}dd{{margin:2px 0}}.human{{border-left:3px dashed var(--amber);padding-left:10px;color:#684616}}
.metrics-grid{{grid-template-columns:repeat(4,1fr);margin-top:20px}}.mini-card span{{font-weight:800;color:var(--teal)}}.mini-card strong{{display:block;font-size:1.35rem;margin:.2em 0}}.mini-card small,.mini-card em{{display:block;color:var(--muted);font-size:.8rem;font-style:normal;margin-top:5px}}.mini-card em{{color:var(--amber);font-weight:800}}
.risk-panel{{background:#eaf2f6;border-left:5px solid var(--teal)}}.risk-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:18px}}.risk-grid div{{background:white;border-radius:9px;padding:14px}}.risk-grid strong{{display:block;font-size:1.25rem}}.category-grid{{grid-template-columns:repeat(3,1fr)}}.category-card .evidence{{font-weight:800}}.category-card .action{{color:var(--amber)}}
.two-clock{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.clock{{padding:22px;border-radius:14px;background:white;border-top:5px solid var(--teal)}}.clock.slow{{border-color:var(--green)}}.pipeline{{font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--navy);color:#e8eef5;padding:18px;border-radius:10px;white-space:normal}}footer{{padding:36px 0;color:var(--muted)}}
@media(max-width:850px){{.hero-grid,.experiment-grid,.category-grid{{grid-template-columns:1fr}}.grid-3,.metrics-grid{{grid-template-columns:repeat(2,1fr)}}.two-clock{{grid-template-columns:1fr}}}}
@media(max-width:520px){{header{{padding:48px 0}}main section{{padding:44px 0}}.wrap{{width:min(100% - 22px,1160px)}}.grid-3,.metrics-grid,.risk-grid{{grid-template-columns:1fr}}figure{{padding:8px}}h1{{font-size:2.3rem}}}}
</style></head><body>
<header><div class="wrap"><div class="eyebrow">Bayesian Growth Experiment Decision Framework</div><h1>Move fast without confusing conversion lift with durable value.</h1>
<p class="lede">A repeatable simulated e-commerce system connecting sequential Bayesian reads, early behavioral risk screens, rolling economics, and the next experiment cycle.</p>
<div class="chips"><span class="chip">Simulated deterministic data</span><span class="chip">SQL</span><span class="chip">Python</span><span class="chip">Bayesian experimentation</span><span class="chip">E-commerce growth analytics</span></div>
<nav class="links" aria-label="Project links"><a href="{repository_url}">GitHub</a><a href="{repository_url}/blob/main/sql/build_experiment_analysis.sql">SQL analysis</a><a href="data/stakeholder_metrics.json">Stakeholder JSON</a></nav>
<div class="hero-grid"><div class="hero-stat"><span>Current D30 posterior lift</span><strong>{_pp(selected_latest['posterior_mean_lift_pp'])}</strong></div><div class="hero-stat"><span>P(lift &gt; {practical:.1f}pp)</span><strong>{_pct(selected_latest['prob_lift_gt_practical'])}</strong></div><div class="hero-stat"><span>D180 P(delta net &gt; 0)</span><strong>{_pct(mature['prob_net_revenue_gt_zero'])}</strong></div></div></div></header>
<main>
<section id="why"><div class="wrap"><div class="section-head"><div class="kicker">Why</div><h2>Conversion lift is not the final answer.</h2><p>A campaign can move the short-term target through different mechanisms. The framework separates short-term evidence, early risk, and mature value; it does not classify individuals into these mechanisms.</p></div><div class="grid-3">
<div class="card mechanism"><strong>Genuine incremental demand</strong>Users who would not otherwise purchase within the measurement window.</div><div class="card mechanism"><strong>Pulled-forward demand</strong>Users who purchase now but may have purchased later anyway.</div><div class="card mechanism"><strong>Discount-dependent / weaker-value demand</strong>Users who respond to the offer without necessarily creating durable value.</div></div></div></section>
<section id="system"><div class="wrap"><div class="section-head"><div class="kicker">Decision architecture</div><h2>Computed evidence informs—people decide.</h2><p>Solid arrows are automated analytical transitions. Dashed arrows are stakeholder choices about offer design, targeting, and rollout. There is no automatic rollout.</p></div><figure><img src="assets/decision_loop.svg" alt="Closed-loop experiment decision architecture with fast Bayesian and slow economics lanes."><figcaption>Bayesian effect evidence drives the experiment state. SRM remains a separate randomization-integrity check.</figcaption></figure></div></section>
<section id="iteration"><div class="wrap"><div class="section-head"><div class="kicker">Fast iteration</div><h2>The next experiment launches before the prior cohort reaches D180.</h2><p>New cohorts start with the same documented weak prior. Earlier results shape the human hypothesis—not the next posterior prior.</p></div><figure><img src="assets/experiment_iteration.svg" alt="Three overlapping experiment waves with background economics checkpoints."><figcaption>Long-term measurement continues in the background while experiments iterate in the foreground.</figcaption></figure><div class="experiment-grid">{''.join(experiment_cards)}</div></div></section>
<section id="snapshots"><div class="wrap"><div class="section-head"><div class="kicker">Bayesian decision snapshots</div><h2>{html.escape(metrics['chart_titles']['effectiveness'])}</h2><p>Beta(1,1) priors are updated independently for each experiment. The {practical:.1f}pp practical threshold is an editable simulated business policy—not a universal cutoff.</p></div><figure><img src="assets/chart_01_bayesian_effectiveness.svg" alt="Sequential posterior conversion lift and credible intervals at D7, D14, D21, and D30."></figure><div class="metrics-grid">{snapshot_cards}</div></div></section>
<section id="early-risk"><div class="wrap"><div class="card risk-panel"><div class="kicker">Early behavioral risk</div><h2>Risk context arrives before long-term economics mature.</h2><p><strong>{EARLY_DISCLAIMER}.</strong> These screens prevent a promising conversion result from automatically becoming a broad rollout decision.</p><div class="risk-grid"><div><span>Quality flag</span><strong>{html.escape(selected_early['quality_flag'])}</strong><small>Treatment/control cohort mix</small></div><div><span>Discount dependency</span><strong>{html.escape(selected_early['discount_dependency_flag'])}</strong><small>Symmetric behavioral proxy</small></div><div><span>Borrowed-risk flag</span><strong>{html.escape(selected_early['borrowed_risk_flag'])}</strong><small>Purchaser-conditioned descriptive diagnostic, not causal</small></div></div></div></div></section>
<section id="economics"><div class="wrap"><div class="section-head"><div class="kicker">Slow calibration clock</div><h2>{html.escape(metrics['chart_titles']['economics'])}</h2><p>We do not wait until D180 to act. D180 is the final mature calibration checkpoint in this simulation, while provisional decisions and follow-up experiments occur earlier.</p></div><figure><img src="assets/chart_02_rolling_economics.svg" alt="Rolling Bayesian posterior change in net revenue per assigned user at D30, D60, D90, and D180."></figure><div class="metrics-grid">{economics_cards}</div><div class="two-clock"><div class="clock"><h3>Fast operating loop</h3><p>Launch → data quality → Bayesian update → early-risk screen → provisional decision → next experiment.</p><strong>Purpose: move quickly.</strong></div><div class="clock slow"><h3>Slow calibration loop</h3><p>D30 → D60 → D90 → D180 → evaluate whether early concerns aligned with durable value.</p><strong>Purpose: improve future decisions without blocking the fast loop.</strong></div></div></div></section>
<section id="categories"><div class="wrap"><div class="section-head"><div class="kicker">Category learning</div><h2>{html.escape(metrics['chart_titles']['category'])}</h2><p><strong>Early prioritization</strong> uses Bayesian conversion and diagnostics to choose the next test. <strong>Mature calibration</strong> adds rolling economics for future offer and rollout review. Neither automatically authorizes scale.</p></div><figure><img src="assets/chart_03_category_opportunity.svg" alt="Category posterior conversion and mature net-revenue evidence with credible intervals."><figcaption>Exploratory category evidence; Bayesian modeling does not remove multiplicity concerns.</figcaption></figure><div class="category-grid">{category_cards}</div></div></section>
<section id="data"><div class="wrap"><div class="section-head"><div class="kicker">Data &amp; SQL</div><h2>One experiment-aware analytical spine.</h2><p>Distinct cohorts flow through normalized users, exposures, events, orders, and redemptions. Reusable DuckDB SQL produces horizon-specific assigned-user outputs across all experiments.</p></div><div class="pipeline">Scenario config → normalized raw tables → experiment-aware SQL → SQL/Python parity → Bayesian snapshots + rolling economics → learning ledger → stakeholder evidence</div></div></section>
<section id="method"><div class="wrap"><div class="section-head"><div class="kicker">Methodology &amp; limitations</div><h2>Transparent assumptions, explicit boundaries.</h2></div><ul>{limitations}</ul></div></section>
</main><footer><div class="wrap">Bayesian Growth Experiment Decision Framework · illustrative simulated data only.</div></footer></body></html>"""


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
