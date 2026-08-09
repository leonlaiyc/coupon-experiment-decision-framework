"""Tests for normalized raw tables derived from the canonical simulation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.raw_tables import RAW_FILENAMES, build_raw_tables, write_raw_tables
from src.simulate import simulate


def _by_user(table: pd.DataFrame, column: str) -> pd.Series:
    return table.groupby("user_id")[column].sum().sort_index()


def test_raw_tables_reconcile_ids_events_orders_and_redemptions() -> None:
    canonical = simulate()
    raw = build_raw_tables(canonical)
    users = raw["users.csv"]
    exposures = raw["experiment_exposures.csv"]
    events = raw["web_events.csv"]
    orders = raw["orders.csv"]
    redemptions = raw["coupon_redemptions.csv"]

    canonical_ids = set(canonical["user_id"])
    assert users["user_id"].is_unique
    assert exposures["exposure_id"].is_unique
    assert set(users["user_id"]) == canonical_ids
    assert exposures["user_id"].is_unique
    assert set(exposures["user_id"]) == canonical_ids
    assert events["event_id"].is_unique
    assert orders["order_id"].is_unique
    assert redemptions["redemption_id"].is_unique
    assert set(events["user_id"]).issubset(canonical_ids)
    assert set(orders["user_id"]).issubset(canonical_ids)
    assert set(redemptions["user_id"]).issubset(canonical_ids)

    event_sources = {
        "repeat_visits_14d": "repeat_visit",
        "browse_sessions_14d": "browse_session",
        "product_views_14d": "product_view",
        "cart_adds_14d": "cart_add",
        "discount_page_views_14d": "discount_page_view",
    }
    for canonical_column, event_type in event_sources.items():
        assert int((events["event_type"] == event_type).sum()) == int(canonical[canonical_column].sum())
    assert int((events["event_type"] == "first_purchase").sum()) == int(canonical["made_first_purchase_30d"].sum())

    expected_orders = canonical.set_index("user_id")["orders_180d"].sort_index()
    assert orders.groupby("user_id").size().sort_index().equals(expected_orders[expected_orders.gt(0)])
    for raw_column, canonical_column in (
        ("gross_revenue", "gross_revenue_180d"),
        ("discount_cost", "discount_cost_180d"),
        ("net_revenue", "net_revenue_180d"),
    ):
        observed = _by_user(orders, raw_column)
        expected = canonical.set_index("user_id")[canonical_column].loc[observed.index]
        pd.testing.assert_series_equal(observed.round(2), expected.round(2), check_names=False)

    expected_redemptions = set(canonical.loc[canonical["coupon_used"] == 1, "user_id"])
    assert set(redemptions["user_id"]) == expected_redemptions
    redemption_orders = redemptions.merge(
        orders[["order_id", "user_id"]].rename(columns={"user_id": "order_user_id"}),
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    assert redemption_orders["order_user_id"].notna().all()
    assert (redemption_orders["user_id"] == redemption_orders["order_user_id"]).all()
    coupon_faces = canonical.set_index("user_id").loc[redemptions["user_id"], "coupon_face_value"]
    assert redemptions["coupon_discount_amount"].round(2).tolist() == coupon_faces.round(2).tolist()


def test_raw_order_days_and_csv_outputs_are_deterministic(tmp_path: Path) -> None:
    canonical = simulate()
    raw = build_raw_tables(canonical)
    orders = raw["orders.csv"]

    post_period_counts = orders.loc[orders["order_day"].between(31, 180)].groupby("user_id").size()
    expected_post_period = canonical.set_index("user_id")["orders_31_180d"]
    assert post_period_counts.equals(expected_post_period[expected_post_period.gt(0)])
    assert orders["order_day"].between(1, 180).all()
    first_orders = orders.loc[orders.groupby("user_id").cumcount() == 0].set_index("user_id")
    expected_first_days = canonical.loc[canonical["orders_180d"] > 0].set_index("user_id")[
        "first_purchase_day_180d"
    ]
    pd.testing.assert_series_equal(
        first_orders["order_day"].sort_index(),
        expected_first_days.astype("int64").sort_index(),
        check_names=False,
    )

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    canonical.to_csv(first_dir.with_suffix(".csv"), index=False)
    canonical.to_csv(second_dir.with_suffix(".csv"), index=False)
    write_raw_tables(canonical, first_dir)
    write_raw_tables(simulate(), second_dir)

    assert first_dir.with_suffix(".csv").read_bytes() == second_dir.with_suffix(".csv").read_bytes()
    for filename in RAW_FILENAMES:
        assert (first_dir / filename).read_bytes() == (second_dir / filename).read_bytes()


def test_raw_tables_exclude_latent_columns() -> None:
    raw = build_raw_tables(simulate())
    for table in raw.values():
        assert not any(column.startswith("latent_") for column in table.columns)
        assert "experiment_id" in table.columns
