# Growth Marketing Coupon Experiment Decision Framework

> A reproducible e-commerce marketing experimentation framework connecting
> conversion lift, early customer-quality signals, long-term economics, and
> category-level rollout decisions.

*This is a generalized framework illustrated with simulated data. It does not
reference any specific company or proprietary information.*

## Executive summary

### Business Question

A first-purchase coupon increases conversion. Should the business scale it
broadly, adjust the offer, or target the next experiment selectively?

### Analytical Approach

The framework connects a randomized intention-to-treat effectiveness read with
a Day-30 early-risk layer, mature 180-day economics per assigned user, and
exploratory category allocation. DuckDB SQL rebuilds the analysis dataset from
normalized users, exposure, web-event, order, and redemption tables; automated
checks require SQL and Python metrics to agree.

<!-- GENERATED:EXECUTIVE_SUMMARY:START -->
### Illustrative Result

- Control: 4,923 users; 18.50% first-purchase rate.
- Treatment: 5,077 users; 23.62% first-purchase rate.
- Lift: +5.11pp (95% CI +3.52 to +6.71pp).
- Incremental net revenue per assigned user: $-1.20
  (bootstrap 95% CI $-4.42 to $1.97).

### Decision

The coupon clears the initial effectiveness gate, but mature economics remain
uncertain. The provisional Stage 4 recommendation is **Scale selectively / Adjust**: avoid broad
rollout, investigate category-level allocation, and retain a randomized holdout.
<!-- GENERATED:EXECUTIVE_SUMMARY:END -->

### Live Demo

[Open the one-page stakeholder case study](docs/index.html). To publish it,
configure GitHub Pages to deploy from the repository's `/docs` folder.

## What this project demonstrates

- A repeatable decision framework for evaluating coupon-driven first-purchase experiments before long-term LTV fully matures.
- A way to separate headline lift from customer quality, discount dependency, and borrowed-demand risk.
- An operating loop that turns early reads into scale / adjust / continue decisions, then updates the next experiment cycle after mature outcomes arrive.

## The Problem

When an e-commerce platform uses coupons to encourage new users to make their
first purchase, the first question is whether the 30-day first-purchase rate
increases. The harder follow-up is what that increase actually means.

A short-term lift can reflect very different realities:

* **Real incremental demand:** users who would not have purchased within the target window without the coupon
* **Borrowed demand:** purchases that would likely have happened later, pulled forward by the incentive
* **Low-quality discount-driven users:** users who convert once because of the coupon but show weak repeat behavior afterward

In the first few weeks, these outcomes can look similar in the headline metric.
The long-term truth only becomes clearer after LTV and repeat behavior mature.
However, in a fast-moving experimentation environment, the decision to scale,
adjust, or stop often has to be made before that data is fully available.

This framework explores one angle: can early behavioral signals create a more
defensible early read on customer quality and borrowed-demand risk, before
long-term outcomes mature?

The goal is not to replace LTV. The goal is to add an earlier layer of evidence,
then use mature long-term outcomes later to calibrate the next experiment.

## The Framework

The framework breaks the problem into five stages. The structure is designed to
stay consistent across experiments, while the method inside each stage can
improve over time. For example, a simple rule-based read can later be upgraded
to a statistical model or machine learning model without changing the overall
decision flow.

### Stage 1: Measurement Design

Before analyzing results, design the experiment so it can answer a stronger
question: not only whether the first-purchase rate increased, but what kind of
value that increase may represent.

This includes defining the primary metric, guardrail metrics, holdout logic,
observation windows, and post-period tracking needed to assess incremental
demand, customer quality, and borrowed-demand risk.

### Stage 2: Early Signal Layer

While long-term outcomes are still immature, collect early behavioral signals
that may indicate customer quality and demand authenticity.

Examples include repeat visits, browsing depth, cart behavior, category intent,
and dependency on the discount itself.

### Stage 3: Early Read Model

Turn early signals into an initial read on customer quality and borrowed-demand
risk.

This stage is intentionally modular. Version 1 can use transparent rules. Later
versions can use statistical models or machine learning while keeping the rest
of the framework unchanged.

### Stage 4: Decision Mapping

Translate the early read into an actionable recommendation: scale, adjust, or
stop.

The output should make the reasoning explicit, including what supports the
decision, what remains uncertain, and what should be monitored next.

The decision logic uses three lanes:
- **Green:** scale only when lift is supported by strong quality, low borrowed-risk read, and acceptable dependency.
- **Amber:** adjust when lift exists but quality, borrowed-risk, or dependency signals are unfavorable.
- **Grey:** use selective rollout or more measurement when evidence is mixed.

The framework provides guardrails, not a lookup table that automates every business decision.

### Stage 5: Backtest and Calibration Loop

Once LTV and repeat behavior mature, compare the early read with actual long-term
outcomes.

This closes the loop. Signals that predicted durable value can be weighted more
heavily in future experiments. Signals that failed can be adjusted, replaced, or
removed. Over time, the framework becomes a learning system rather than a
one-off analysis.

## Framework Flow

The structure stays fixed across experiments; the method inside each stage can
improve over time. Stage 4 is where the flow branches into a decision, and
Stage 5 feeds what it learns back into the next cycle.

```
Stage 1  Measurement Design
   |  primary metric, guardrails, holdout, observation windows, post-period tracking
   v
Stage 2  Early Signal Layer
   |  observable behaviour -> transparent derived signals (0-1 percentile scale)
   v
Stage 3  Early Read Model
   |  signals -> high / medium / low reads (quality, borrowed risk, discount dependency)
   v
Stage 4  Decision Tree
   |  Gate 0  data quality ----fail----> do not decide; fix instrumentation
   |  Gate 1  primary lift ----none----> Stop / redesign offer
   |  Gate 2  discount dependency (early risk proxy)
   |  Gate 3  quality mix
   |  Gate 4  borrowed-risk mix
   |  Gate 5  combine --> Scale | Scale selectively / Adjust | Adjust | Continue | Stop
   v
Stage 5  Backtest, Calibration & Monitoring
   |  5A backtest reads vs mature long-term outcomes
   |  5B next-cycle operating update (stage-by-stage changes for the next cycle)
   |  5C post-launch monitoring design (mode the framework would enter if scaled)
   v
Next experiment  (improved signals, gates, and targeting)
```

## Upgradability

Stage 3 (the Early Read model) is intentionally modular. Version 1 is a
transparent, rule-based read: every score is a simple, inspectable combination of
observable signals. Because the rest of the framework depends only on the *read
columns* Stage 3 emits (`quality_read`, `borrowed_risk_read`,
`discount_dependency_read`), that rule-based v1 can later be replaced by a
statistical model or a machine-learning model without changing Stages 1, 2, 4,
or 5. The framework flow stays the same; only the method inside the stage
improves.

## How to Run

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
python scripts/build_portfolio.py
python -m pytest
```

On Windows, use `py` instead of `python` if the Python launcher is configured:

```powershell
py scripts/build_portfolio.py
py -m pytest
```

The build regenerates the canonical and normalized simulated data, executes the
DuckDB SQL, enforces SQL/Python parity, runs the early-only Stage 2–4 path,
calculates mature stakeholder metrics, and rebuilds every chart and the static
portfolio page. The deeper notebook can then be opened separately:

```bash
jupyter notebook notebooks/coupon_experiment_walkthrough.ipynb
```

## Data and SQL Layer

The analytical layer starts from five normalized simulated tables:

- `users`: signup date and pre-treatment primary-category affinity
- `experiment_exposures`: randomized assignment and coupon exposure
- `web_events`: visits, sessions, product views, carts, and discount-page views
- `orders`: dated order-level gross revenue, discount cost, and net revenue
- `coupon_redemptions`: coupon usage tied to the corresponding order

[`sql/build_experiment_analysis.sql`](sql/build_experiment_analysis.sql) rebuilds
the assigned-user experiment dataset. [`sql/category_experiment_readout.sql`](sql/category_experiment_readout.sql)
produces category metrics using all randomized users as the denominator. The
portfolio build fails if key SQL and Python metrics disagree.

## Scope and Limitations

This is a portfolio project that demonstrates a repeatable decision framework, so
its boundaries are stated explicitly by design:

- This is **simulated** data, not production data. The results are illustrative.
- The project demonstrates a repeatable **decision framework**, not a production
  model.
- Category comparisons are exploratory subgroup analysis with smaller samples
  and multiple-comparison concerns; they prioritize follow-up experiments rather
  than claim definitive heterogeneous treatment effects.
- Net revenue is gross revenue minus discount cost in this simulation. It is not
  profit, contribution margin, or ROI.
- `realized_ltv_180d` is defined as `net_revenue_180d`, a simplified
  realized-value proxy.
- The current simulated dataset does not include post-purchase engagement
  signals.
- Post-launch monitoring requires rolling cohort data with fields such as
  `period` and `strategy_version`; the current single snapshot does not have them.
- Stage 3 is a transparent rule-based v1 and is intentionally replaceable.

Before real deployment, this would require real data, rolling cohorts, and
production metrics for validation.
