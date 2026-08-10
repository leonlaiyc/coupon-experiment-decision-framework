"""Deterministic Bayesian charts and decision-architecture visuals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "bayesian-growth-experiment-v2"

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#0a2f32"
MUTED = "#506366"
TEAL = "#0b6865"
GREEN = "#15a39a"
AMBER = "#e7ad3c"
RED = "#ff6848"
GRID = "#d8d0c1"
PALE = "#d9ece6"
CARD = "#fbf8f1"


def chart_titles(metrics: dict[str, Any]) -> dict[str, str]:
    selected = metrics["selected_experiment_id"]
    snapshots = [row for row in metrics["snapshots"] if row["experiment_id"] == selected]
    first_proceed = next(
        (
            row
            for row in snapshots
            if row["decision_state"] in ("PROCEED CANDIDATE", "RISK-CONSTRAINED PROCEED")
        ),
        None,
    )
    if first_proceed:
        first_day = first_proceed["snapshot_day"]
        subsequent = [row for row in snapshots if row["snapshot_day"] >= first_day]
        stayed_clear = all(
            row["decision_state"] in ("PROCEED CANDIDATE", "RISK-CONSTRAINED PROCEED")
            for row in subsequent
        )
        effectiveness = (
            f"{selected} cleared the practical lift policy from D{first_day} onward"
            if stayed_clear
            else f"{selected} cleared the practical lift policy at D{first_day}"
        )
    else:
        effectiveness = f"{selected} conversion evidence remains unresolved"
    mature_rows = [
        row for row in metrics["rolling_economics"] if row["horizon_day"] == 180
    ]
    supported = [row for row in mature_rows if row["net_credible_interval_low"] > 0]
    economics = (
        f"Only {supported[0]['experiment_id']} has a D180 net-revenue interval above zero"
        if len(supported) == 1
        else "D180 net-revenue evidence remains mixed across experiments"
    )
    category_source = metrics["selected_category_experiment_id"]
    category = f"{category_source} category evidence informed the targeted follow-up"
    return {"effectiveness": effectiveness, "economics": economics, "category": category}


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_facecolor(CARD)
    for axis in fig.axes:
        axis.set_facecolor(CARD)
    fig.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        facecolor=CARD,
        metadata={"Date": None, "Creator": "Bayesian Growth Experiment Decision Framework"},
    )
    plt.close(fig)
    svg = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")


def _style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def build_bayesian_effectiveness_chart(metrics: dict[str, Any], path: Path) -> None:
    selected = metrics["selected_experiment_id"]
    rows = [row for row in metrics["snapshots"] if row["experiment_id"] == selected]
    x = np.array([row["snapshot_day"] for row in rows])
    mean = np.array([row["posterior_mean_lift_pp"] for row in rows])
    lower = np.array([row["credible_interval_low_pp"] for row in rows])
    upper = np.array([row["credible_interval_high_pp"] for row in rows])
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    ax.axhline(0, color=MUTED, linewidth=1.0, zorder=0)
    threshold = float(metrics["policy"]["minimum_practical_lift_pp"])
    ax.axhline(threshold, color=AMBER, linewidth=1.2, linestyle="--", label="Practical threshold")
    ax.fill_between(x, lower, upper, color="#b8d9e5", alpha=0.65, label="95% credible interval")
    ax.plot(x, mean, color=TEAL, marker="o", linewidth=2.5, label="Posterior mean lift")
    for day, value, row in zip(x, mean, rows, strict=True):
        ax.annotate(
            f"{value:+.1f}pp\nP(>{threshold:.0f}pp) {row['prob_lift_gt_practical']:.1%}",
            (day, value),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=8.5,
        )
    ax.set_xticks(x, [f"D{day}" for day in x])
    ax.set_ylabel("Treatment - control conversion (pp)", color=MUTED)
    ax.set_title(metrics["chart_titles"]["effectiveness"], loc="left", color=INK, fontsize=14, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    _style_axis(ax)
    _finish(fig, path)


def build_rolling_economics_chart(metrics: dict[str, Any], path: Path) -> None:
    rows = metrics["rolling_economics"]
    experiment_ids = sorted({row["experiment_id"] for row in rows})
    colors = {"EXP-001": AMBER, "EXP-002": TEAL, "EXP-003": GREEN}
    all_lower = np.array([row["net_credible_interval_low"] for row in rows])
    all_upper = np.array([row["net_credible_interval_high"] for row in rows])
    y_padding = max(1.0, (all_upper.max() - all_lower.min()) * 0.08)
    y_min = float(all_lower.min() - y_padding)
    y_max = float(all_upper.max() + y_padding)
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    ax.set_ylim(y_min, y_max)
    ax.axhspan(y_min, 0, color=RED, alpha=0.10, zorder=0, label="Below zero")
    ax.axhline(0, color=MUTED, linewidth=1.0, zorder=0)
    for index, experiment_id in enumerate(experiment_ids):
        experiment_rows = sorted(
            (row for row in rows if row["experiment_id"] == experiment_id),
            key=lambda row: row["horizon_day"],
        )
        x = np.array([row["horizon_day"] for row in experiment_rows])
        mean = np.array([row["delta_net_revenue_per_user"] for row in experiment_rows])
        lower = np.array([row["net_credible_interval_low"] for row in experiment_rows])
        upper = np.array([row["net_credible_interval_high"] for row in experiment_rows])
        color = colors.get(experiment_id, TEAL)
        ax.fill_between(x, lower, upper, color=color, alpha=0.12)
        ax.plot(x, mean, color=color, marker="o", linewidth=2.2, label=experiment_id)
        mature = experiment_rows[-1]
        ax.annotate(
            f"{experiment_id}  ${mature['delta_net_revenue_per_user']:+.2f}",
            (mature["horizon_day"], mature["delta_net_revenue_per_user"]),
            xytext=(8, (-16, 2, 14)[index]),
            textcoords="offset points",
            ha="left",
            color=INK,
            fontsize=8.0,
        )
    horizons = sorted({row["horizon_day"] for row in rows})
    ax.set_xticks(horizons, [f"D{day}" for day in horizons])
    ax.set_ylabel("Delta net revenue / assigned user ($)", color=MUTED)
    ax.set_title(metrics["chart_titles"]["economics"], loc="left", color=INK, fontsize=14, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2, ncol=2)
    _style_axis(ax)
    _finish(fig, path)


def build_category_chart(metrics: dict[str, Any], path: Path) -> None:
    selected = metrics["selected_category_experiment_id"]
    rows = [row for row in metrics["categories"] if row["experiment_id"] == selected]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.axhline(0, color=GRID, linewidth=1.2)
    ax.axvline(0, color=GRID, linewidth=1.2)
    for index, row in enumerate(rows):
        color = GREEN if row["stakeholder_action"] == "Selective rollout candidate" else AMBER
        xerr = np.array(
            [[row["posterior_mean_lift_pp"] - row["credible_interval_low_pp"]],
             [row["credible_interval_high_pp"] - row["posterior_mean_lift_pp"]]]
        )
        yerr = np.array(
            [[row["posterior_mean_delta_net_revenue"] - row["net_credible_interval_low"]],
             [row["net_credible_interval_high"] - row["posterior_mean_delta_net_revenue"]]]
        )
        ax.errorbar(
            row["posterior_mean_lift_pp"],
            row["posterior_mean_delta_net_revenue"],
            xerr=xerr,
            yerr=yerr,
            fmt="o",
            color=color,
            ecolor=color,
            alpha=0.85,
            capsize=2,
            zorder=3,
        )
        ax.annotate(
            str(row["primary_category"]).title(),
            (row["posterior_mean_lift_pp"], row["posterior_mean_delta_net_revenue"]),
            xytext=(6, 7 if index % 2 == 0 else -13),
            textcoords="offset points",
            color=INK,
            fontsize=8.5,
        )
    ax.set_xlabel("D30 posterior conversion lift (pp)", color=MUTED)
    ax.set_ylabel("D180 posterior delta net revenue / user ($)", color=MUTED)
    ax.set_title(metrics["chart_titles"]["category"], loc="left", color=INK, fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.7, alpha=0.6)
    _finish(fig, path)


def _node(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, detail: str, color: str = TEAL) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="white", edgecolor=color, linewidth=1.6
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.30, detail, ha="center", va="center", fontsize=7.7, color=MUTED, wrap=True)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, dashed: bool = False) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.5,
            linestyle="--" if dashed else "-",
            color=AMBER if dashed else TEAL,
            connectionstyle="arc3,rad=0.0",
        )
    )


def build_decision_loop_diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.03, 0.96, "Two clocks: decide fast, calibrate in the background", fontsize=16, fontweight="bold", color=INK)
    ax.text(0.03, 0.875, "FAST TRACK · days to weeks", fontsize=9, fontweight="bold", color=TEAL)
    _node(ax, 0.03, 0.60, 0.14, 0.17, "D0 · Launch", "Randomized cohort")
    _node(ax, 0.22, 0.60, 0.14, 0.17, "D7 · First read", "Conversion evidence")
    _node(ax, 0.41, 0.60, 0.17, 0.17, "D14 · Decision state", "Proceed · collect · stop\n+ confidence modifier")
    _node(ax, 0.64, 0.60, 0.16, 0.17, "Human choice", "Offer · target · scope", AMBER)
    _node(ax, 0.85, 0.60, 0.12, 0.17, "D15 · Next test", "Fast loop repeats")
    _arrow(ax, (0.17, 0.685), (0.22, 0.685))
    _arrow(ax, (0.36, 0.685), (0.41, 0.685))
    _arrow(ax, (0.58, 0.685), (0.64, 0.685), dashed=True)
    _arrow(ax, (0.80, 0.685), (0.85, 0.685), dashed=True)

    ax.text(0.03, 0.49, "SLOW TRACK · runs underneath; never blocks the next launch", fontsize=9, fontweight="bold", color=GREEN)
    _node(ax, 0.10, 0.18, 0.13, 0.15, "D30", "Net revenue")
    _node(ax, 0.28, 0.18, 0.13, 0.15, "D60", "Value update")
    _node(ax, 0.46, 0.18, 0.13, 0.15, "D90", "Value update")
    _node(ax, 0.64, 0.18, 0.13, 0.15, "D180", "Final calibration")
    _node(ax, 0.82, 0.18, 0.15, 0.15, "Future policy", "Sharpen the next\nfast decision", AMBER)
    _arrow(ax, (0.165, 0.60), (0.165, 0.33))
    _arrow(ax, (0.23, 0.255), (0.28, 0.255))
    _arrow(ax, (0.41, 0.255), (0.46, 0.255))
    _arrow(ax, (0.59, 0.255), (0.64, 0.255))
    _arrow(ax, (0.77, 0.255), (0.82, 0.255), dashed=True)
    _arrow(ax, (0.895, 0.33), (0.29, 0.60), dashed=True)

    ax.plot([0.55, 0.59], [0.94, 0.94], color=TEAL, linewidth=2)
    ax.text(0.595, 0.94, "computed evidence", va="center", fontsize=8.0, color=MUTED)
    ax.plot([0.75, 0.79], [0.94, 0.94], color=AMBER, linewidth=2, linestyle="--")
    ax.text(0.795, 0.94, "human decision", va="center", fontsize=8.0, color=MUTED)
    _finish(fig, path)


def build_iteration_diagram(metrics: dict[str, Any], path: Path) -> None:
    registry = sorted(metrics["registry"], key=lambda row: row["iteration"])
    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    ax.set_xlim(-5, 225)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    colors = [TEAL, "#3a7f9b", GREEN]
    for index, (row, color) in enumerate(zip(registry, colors, strict=True)):
        y = 3.35 - index * 1.05
        start = row["start_day"]
        ax.add_patch(FancyBboxPatch((start, y), 30, 0.64, boxstyle="round,pad=0.02", facecolor=PALE, edgecolor=color, linewidth=1.6))
        ax.text(start + 2, y + 0.42, f"{row['experiment_id']} · {row['experiment_name']}", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(start + 2, y + 0.16, f"Launch calendar D{start}", fontsize=7.8, color=MUTED)
        boundary = start + row["early_decision_day"]
        ax.plot([boundary, boundary], [y - 0.08, y + 0.72], color=AMBER, linewidth=1.1, linestyle="--")
        ax.text(boundary + 1.5, y - 0.08, "Known through D14 only", va="top", fontsize=7.2, color=AMBER)
        ax.plot([start + 30, start + 180], [y + 0.32, y + 0.32], color=color, linewidth=1.4, alpha=0.65)
        for checkpoint in (30, 60, 90, 180):
            ax.plot(start + checkpoint, y + 0.25, marker="o", color=color, markersize=3.5)
        if index < len(registry) - 1:
            next_start = registry[index + 1]["start_day"]
            _arrow(ax, (boundary, y), (next_start, y - 0.32), dashed=True)
    ax.text(-4, 4.15, "D14 evidence launches the next test; later outcomes remain unavailable", fontsize=15, fontweight="bold", color=INK)
    ax.text(-4, 0.22, "Solid lines: background D30 · D60 · D90 · D180 calibration   |   Dashed arrows: human launch choices", fontsize=9, color=MUTED)
    _finish(fig, path)


def build_all_visuals(metrics: dict[str, Any], assets_dir: Path) -> list[Path]:
    for obsolete_name in ("decision_loop.svg", "chart_01_bayesian_effectiveness.svg"):
        (assets_dir / obsolete_name).unlink(missing_ok=True)
    paths = [
        assets_dir / "experiment_iteration.svg",
        assets_dir / "chart_02_rolling_economics.svg",
        assets_dir / "chart_03_category_opportunity.svg",
    ]
    build_iteration_diagram(metrics, paths[0])
    build_rolling_economics_chart(metrics, paths[1])
    build_category_chart(metrics, paths[2])
    return paths
