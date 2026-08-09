"""Build normalized, deterministic raw tables for the simulated experiment.

The canonical simulation is user-level and retains latent validation fields.
This module emits stakeholder-facing analytical tables only: no latent persona
or value labels are propagated to the raw outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_FILENAMES = (
    "users.csv",
    "experiment_exposures.csv",
    "web_events.csv",
    "orders.csv",
    "coupon_redemptions.csv",
)

_EVENT_COLUMNS = {
    "repeat_visits_14d": "repeat_visit",
    "browse_sessions_14d": "browse_session",
    "product_views_14d": "product_view",
    "cart_adds_14d": "cart_add",
    "discount_page_views_14d": "discount_page_view",
}


def _split_cents(total_cents: int, pieces: int) -> list[int]:
    """Split a non-negative cent amount deterministically across orders."""
    base, remainder = divmod(total_cents, pieces)
    return [base + int(index < remainder) for index in range(pieces)]


def build_raw_tables(canonical: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return normalized raw tables that reconcile exactly to ``canonical``.

    ``order_day`` is measured since coupon exposure. First orders can occur in
    Days 1-30 or Days 31-180; repeat orders are placed in Days 31-180. This
    makes post-period order measurement a date-window query instead of a
    subtraction from a user-level purchase flag.
    """
    users = canonical[["user_id", "experiment_id", "signup_day", "primary_category"]].copy()
    exposures = canonical[
        ["user_id", "experiment_id", "exposure_day", "group", "coupon_received"]
    ].copy()
    exposures.insert(0, "exposure_id", np.arange(1, len(exposures) + 1))

    event_rows: list[dict[str, object]] = []
    event_id = 1
    for row in canonical.itertuples(index=False):
        for source_column, event_type in _EVENT_COLUMNS.items():
            count = int(getattr(row, source_column))
            for occurrence in range(count):
                event_rows.append(
                    {
                        "event_id": event_id,
                        "user_id": row.user_id,
                        "experiment_id": row.experiment_id,
                        "event_day": 1 + ((row.user_id * 11 + occurrence * 3) % 14),
                        "event_type": event_type,
                    }
                )
                event_id += 1
        if row.made_first_purchase_30d == 1:
            event_rows.append(
                {
                    "event_id": event_id,
                    "user_id": row.user_id,
                    "experiment_id": row.experiment_id,
                    "event_day": int(row.days_to_first_purchase),
                    "event_type": "first_purchase",
                }
            )
            event_id += 1
    web_events = pd.DataFrame(
        event_rows,
        columns=["event_id", "user_id", "experiment_id", "event_day", "event_type"],
    )

    order_rows: list[dict[str, object]] = []
    redemption_rows: list[dict[str, object]] = []
    order_id = 1
    redemption_id = 1
    for row in canonical.itertuples(index=False):
        count = int(row.orders_180d)
        if count == 0:
            continue

        gross_cents = int(round(float(row.gross_revenue_180d) * 100))
        coupon_cents = int(round(float(row.coupon_face_value) * 100))
        discount_cents = int(round(float(row.discount_cost_180d) * 100))
        ongoing_cents = discount_cents - coupon_cents
        gross_parts = _split_cents(gross_cents, count)
        ongoing_parts = _split_cents(ongoing_cents, count)
        first_order_id = order_id

        for occurrence in range(count):
            if occurrence == 0:
                order_day = int(row.first_purchase_day_180d)
            else:
                earliest_repeat_day = max(31, int(row.first_purchase_day_180d) + 1)
                available_days = max(1, 181 - earliest_repeat_day)
                order_day = min(
                    180,
                    earliest_repeat_day
                    + ((row.user_id * 37 + occurrence * 17) % available_days),
                )
            order_discount_cents = ongoing_parts[occurrence] + (coupon_cents if occurrence == 0 else 0)
            order_rows.append(
                {
                    "order_id": order_id,
                    "user_id": row.user_id,
                    "experiment_id": row.experiment_id,
                    "order_day": order_day,
                    "gross_revenue": gross_parts[occurrence] / 100,
                    "discount_cost": order_discount_cents / 100,
                    "net_revenue": (gross_parts[occurrence] - order_discount_cents) / 100,
                }
            )
            order_id += 1

        if row.coupon_used == 1:
            redemption_rows.append(
                {
                    "redemption_id": redemption_id,
                    "user_id": row.user_id,
                    "experiment_id": row.experiment_id,
                    "order_id": first_order_id,
                    "redeemed_day": int(row.days_to_first_purchase),
                    "coupon_discount_amount": coupon_cents / 100,
                }
            )
            redemption_id += 1

    orders = pd.DataFrame(
        order_rows,
        columns=[
            "order_id",
            "user_id",
            "experiment_id",
            "order_day",
            "gross_revenue",
            "discount_cost",
            "net_revenue",
        ],
    )
    coupon_redemptions = pd.DataFrame(
        redemption_rows,
        columns=[
            "redemption_id",
            "user_id",
            "experiment_id",
            "order_id",
            "redeemed_day",
            "coupon_discount_amount",
        ],
    )
    return {
        "users.csv": users,
        "experiment_exposures.csv": exposures,
        "web_events.csv": web_events,
        "orders.csv": orders,
        "coupon_redemptions.csv": coupon_redemptions,
    }


def write_raw_tables(canonical: pd.DataFrame, output_dir: Path = RAW_OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """Write raw tables with stable row ordering and return the in-memory tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = build_raw_tables(canonical)
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)
    return tables


def reconciliation_summary(canonical: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> dict[str, bool]:
    """Return exact reconciliation checks used by the simulation entry point."""
    events = tables["web_events.csv"]
    orders = tables["orders.csv"]
    redemptions = tables["coupon_redemptions.csv"]
    event_checks = {
        source: int((events["event_type"] == event_type).sum()) == int(canonical[source].sum())
        for source, event_type in _EVENT_COLUMNS.items()
    }
    first_purchase_events = int((events["event_type"] == "first_purchase").sum())
    checks = {
        **event_checks,
        "first_purchase_events": first_purchase_events == int(canonical["made_first_purchase_30d"].sum()),
        "experiment_ids": all(
            set(table["experiment_id"]) == set(canonical["experiment_id"])
            for table in tables.values()
            if len(table)
        ),
        "order_count": len(orders) == int(canonical["orders_180d"].sum()),
        "gross_revenue": round(orders["gross_revenue"].sum(), 2) == round(canonical["gross_revenue_180d"].sum(), 2),
        "discount_cost": round(orders["discount_cost"].sum(), 2) == round(canonical["discount_cost_180d"].sum(), 2),
        "net_revenue": round(orders["net_revenue"].sum(), 2) == round(canonical["net_revenue_180d"].sum(), 2),
        "redemption_count": len(redemptions) == int(canonical["coupon_used"].sum()),
        "post_period_order_count": int(orders["order_day"].between(31, 180).sum())
        == int(canonical["orders_31_180d"].sum()),
        "first_order_days": bool(
            orders.loc[orders.groupby("user_id").cumcount() == 0]
            .set_index("user_id")["order_day"]
            .sort_index()
            .equals(
                canonical.loc[canonical["orders_180d"] > 0]
                .set_index("user_id")["first_purchase_day_180d"]
                .astype("int64")
                .sort_index()
            )
        ),
    }
    return checks
