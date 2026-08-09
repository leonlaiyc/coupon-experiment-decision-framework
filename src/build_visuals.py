"""Deterministic stakeholder charts built from serialized portfolio metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "coupon-experiment-portfolio-v1"

import matplotlib.pyplot as plt
import numpy as np


INK = "#17243d"
MUTED = "#607089"
CONTROL = "#9aa8ba"
TREATMENT = "#146b8c"
POSITIVE = "#16705a"
NEGATIVE = "#a23b3b"
GRID = "#dce3eb"
STATUS_COLORS = {
    "Scale candidate": "#16705a",
    "Adjust/investigate economics": "#b46a18",
    "Value-positive/conversion uncertain": "#146b8c",
    "Continue measurement": "#6b7280",
    "Stop/redesign": "#a23b3b",
}


def chart_titles(metrics: dict[str, Any]) -> dict[str, str]:
    """Return evidence-aware titles without assuming that results are positive."""
    overall = metrics["overall"]
    if overall["ci95_lower_pp"] > 0:
        effectiveness = "Coupon increased Day-30 purchase conversion"
    elif overall["ci95_upper_pp"] < 0:
        effectiveness = "Coupon decreased Day-30 purchase conversion"
    else:
        effectiveness = "Day-30 conversion effect is uncertain"

    bootstrap = metrics["economics"]["net_revenue_bootstrap"]
    if bootstrap["ci95_lower"] > 0:
        economics = "Mature net revenue per user increased"
    elif bootstrap["ci95_upper"] < 0:
        economics = "Mature net revenue per user decreased"
    else:
        economics = "Mature net revenue effect remains uncertain"

    categories = metrics["categories"]
    scale_count = sum(row["status"] == "Scale candidate" for row in categories)
    stop_count = sum(row["status"] == "Stop/redesign" for row in categories)
    if stop_count:
        category = "Category results include stop/redesign signals"
    elif scale_count:
        category = f"{scale_count} of {len(categories)} categories are scale candidates"
    else:
        category = "Category results remain exploratory"
    return {"effectiveness": effectiveness, "economics": economics, "category": category}


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="svg",
        bbox_inches="tight",
        facecolor="white",
        metadata={"Date": None, "Creator": "Coupon Experiment Decision Framework"},
    )
    plt.close(fig)


def _style_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def build_effectiveness_chart(metrics: dict[str, Any], path: Path) -> None:
    overall = metrics["overall"]
    title = metrics["chart_titles"]["effectiveness"]
    rates = [overall["control_rate"] * 100, overall["treatment_rate"] * 100]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar([0, 1], rates, color=[CONTROL, TREATMENT], width=0.58, zorder=2)
    ax.set_ylim(0, max(rates) * 1.55)
    ax.set_xticks([0, 1], ["Control", "Treatment"])
    ax.set_ylabel("First-purchase rate (%)", color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=15, fontweight="bold", pad=18)
    for bar, rate, n in zip(
        bars, rates, [overall["n_control"], overall["n_treatment"]], strict=True
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + max(rates) * 0.04,
            f"{rate:.1f}%\nn={n:,}",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=10,
            fontweight="bold",
        )
    ax.text(
        0.99,
        0.95,
        f"Lift {overall['lift_pp']:+.2f} pp\n95% CI {overall['ci95_lower_pp']:+.2f} to {overall['ci95_upper_pp']:+.2f} pp",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=INK,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#eef4f8", "edgecolor": "none"},
    )
    _style_axis(ax)
    _finish(fig, path)


def build_economics_chart(metrics: dict[str, Any], path: Path) -> None:
    economics = metrics["economics"]
    rows = {row["arm"]: row for row in economics["by_arm"]}
    series = [
        ("Gross revenue", "gross_revenue_per_user"),
        ("Discount cost", "discount_cost_per_user"),
        ("Net revenue", "net_revenue_per_user"),
    ]
    x = np.arange(len(series))
    width = 0.34
    control = [rows["control"][key] for _, key in series]
    treatment = [rows["treatment"][key] for _, key in series]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.bar(x - width / 2, control, width, color=CONTROL, label="Control", zorder=2)
    ax.bar(x + width / 2, treatment, width, color=TREATMENT, label="Treatment", zorder=2)
    ax.set_xticks(x, [label for label, _ in series])
    ax.set_ylabel("Revenue per assigned user ($)", color=MUTED)
    ax.set_title(
        metrics["chart_titles"]["economics"], loc="left", color=INK, fontsize=15, fontweight="bold", pad=18
    )
    bootstrap = economics["net_revenue_bootstrap"]
    delta = economics["incremental"]["incremental_net_revenue_per_user"]
    ax.text(
        0.99,
        0.95,
        f"Delta net {delta:+.2f} / user\nBootstrap 95% CI {bootstrap['ci95_lower']:+.2f} to {bootstrap['ci95_upper']:+.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=INK,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#eef4f8", "edgecolor": "none"},
    )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92), labelcolor=INK)
    _style_axis(ax)
    _finish(fig, path)


def build_category_chart(metrics: dict[str, Any], path: Path) -> None:
    categories = metrics["categories"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.axhline(0, color=GRID, linewidth=1.2, zorder=0)
    ax.axvline(0, color=GRID, linewidth=1.2, zorder=0)
    for index, row in enumerate(categories):
        color = STATUS_COLORS[row["status"]]
        ax.scatter(
            row["conversion_lift_pp"],
            row["incremental_net_revenue_per_user"],
            s=70,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            str(row["primary_category"]).title(),
            (row["conversion_lift_pp"], row["incremental_net_revenue_per_user"]),
            xytext=(6, 7 if index % 2 == 0 else -13),
            textcoords="offset points",
            color=INK,
            fontsize=9,
        )
    ax.set_xlabel("Day-30 conversion lift (percentage points)", color=MUTED)
    ax.set_ylabel("Incremental net revenue / assigned user ($)", color=MUTED)
    ax.set_title(
        metrics["chart_titles"]["category"], loc="left", color=INK, fontsize=15, fontweight="bold", pad=18
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.7, alpha=0.7, zorder=0)
    _finish(fig, path)


def build_all_charts(metrics: dict[str, Any], assets_dir: Path) -> list[Path]:
    """Build all three charts and return their paths."""
    paths = [
        assets_dir / "chart_01_effectiveness.svg",
        assets_dir / "chart_02_economics.svg",
        assets_dir / "chart_03_category_opportunity.svg",
    ]
    build_effectiveness_chart(metrics, paths[0])
    build_economics_chart(metrics, paths[1])
    build_category_chart(metrics, paths[2])
    return paths
