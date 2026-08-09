"""Execute experiment-aware DuckDB SQL and fail fast on Python parity."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DERIVED_DIR = PROJECT_ROOT / "data" / "derived"
CANONICAL_PATH = PROJECT_ROOT / "data" / "simulated_coupon_experiment.csv"
SQL_DIR = PROJECT_ROOT / "sql"
RAW_FILENAMES = {
    "users": "users.csv",
    "experiment_exposures": "experiment_exposures.csv",
    "web_events": "web_events.csv",
    "orders": "orders.csv",
    "coupon_redemptions": "coupon_redemptions.csv",
}
CONVERSION_HORIZONS = (7, 14, 21, 30, 60, 90, 180)
ECONOMICS_HORIZONS = (30, 60, 90, 180)

ANALYSIS_COLUMNS = (
    "user_id",
    "experiment_id",
    "primary_category",
    "group",
    "coupon_received",
    "signup_day",
    "exposure_day",
    "repeat_visits_14d",
    "browse_sessions_14d",
    "product_views_14d",
    "cart_adds_14d",
    "discount_page_views_14d",
    "first_purchase_day_180d",
    "days_to_first_purchase",
    *(f"purchased_d{horizon}" for horizon in CONVERSION_HORIZONS),
    "made_first_purchase_30d",
    "coupon_used",
    "coupon_face_value",
    *(f"orders_d{horizon}" for horizon in ECONOMICS_HORIZONS),
    *(f"gross_revenue_d{horizon}" for horizon in ECONOMICS_HORIZONS),
    *(f"discount_cost_d{horizon}" for horizon in ECONOMICS_HORIZONS),
    *(f"net_revenue_d{horizon}" for horizon in ECONOMICS_HORIZONS),
)
EARLY_COUNT_COLUMNS = (
    "repeat_visits_14d",
    "browse_sessions_14d",
    "product_views_14d",
    "cart_adds_14d",
    "discount_page_views_14d",
)


def _required_raw_paths() -> dict[str, Path]:
    paths = {name: RAW_DIR / filename for name, filename in RAW_FILENAMES.items()}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing raw CSV inputs: " + ", ".join(missing))
    if not CANONICAL_PATH.exists():
        raise FileNotFoundError(f"Missing canonical dataset: {CANONICAL_PATH}")
    return paths


def _load_raw_csvs(connection: duckdb.DuckDBPyConnection, raw_paths: dict[str, Path]) -> None:
    for table_name, path in raw_paths.items():
        connection.execute(
            f"CREATE OR REPLACE TABLE raw_{table_name} AS SELECT * FROM read_csv_auto(?)",
            [str(path)],
        )
    for table_name in ("users", "experiment_exposures", "web_events", "orders"):
        connection.execute(f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM raw_{table_name}")

    columns = {
        row[1] for row in connection.execute("PRAGMA table_info('raw_coupon_redemptions')").fetchall()
    }
    day_column = "redemption_day" if "redemption_day" in columns else "redeemed_day"
    amount_column = "coupon_amount" if "coupon_amount" in columns else "coupon_discount_amount"
    required = {"user_id", "experiment_id", day_column, amount_column}
    if not required.issubset(columns):
        raise ValueError("coupon_redemptions lacks required experiment-aware fields")
    connection.execute(
        "CREATE OR REPLACE VIEW coupon_redemptions AS "
        f"SELECT user_id, experiment_id, {day_column} AS redemption_day, "
        f"{amount_column} AS coupon_amount FROM raw_coupon_redemptions"
    )


def _execute_select(connection: duckdb.DuckDBPyConnection, sql_path: Path) -> pd.DataFrame:
    return connection.execute(sql_path.read_text(encoding="utf-8")).fetchdf()


def _expected_analysis(canonical: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    expected = canonical[
        [
            "user_id",
            "experiment_id",
            "primary_category",
            "group",
            "coupon_received",
            "signup_day",
            "exposure_day",
            *EARLY_COUNT_COLUMNS,
            "first_purchase_day_180d",
            "days_to_first_purchase",
            "made_first_purchase_30d",
            "coupon_used",
            "coupon_face_value",
        ]
    ].copy()
    for horizon in CONVERSION_HORIZONS:
        expected[f"purchased_d{horizon}"] = (
            expected["first_purchase_day_180d"].le(horizon).fillna(False).astype(int)
        )

    index = pd.MultiIndex.from_frame(expected[["user_id", "experiment_id"]])
    for horizon in ECONOMICS_HORIZONS:
        eligible = orders.loc[orders["order_day"] <= horizon]
        grouped = eligible.groupby(["user_id", "experiment_id"], sort=False)
        values = {
            f"orders_d{horizon}": grouped.size(),
            f"gross_revenue_d{horizon}": grouped["gross_revenue"].sum(),
            f"discount_cost_d{horizon}": grouped["discount_cost"].sum(),
            f"net_revenue_d{horizon}": grouped["net_revenue"].sum(),
        }
        for column, series in values.items():
            expected[column] = series.reindex(index, fill_value=0).to_numpy()
    return expected.loc[:, ANALYSIS_COLUMNS].sort_values(["experiment_id", "user_id"]).reset_index(drop=True)


def _assert_frame_parity(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    actual = actual.loc[:, ANALYSIS_COLUMNS].sort_values(["experiment_id", "user_id"]).reset_index(drop=True)
    if len(actual) != len(expected):
        raise AssertionError(f"assigned-user row mismatch: SQL={len(actual)}, Python={len(expected)}")
    for column in ANALYSIS_COLUMNS:
        left, right = actual[column], expected[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            if not np.allclose(left.to_numpy(float), right.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True):
                raise AssertionError(f"assigned-user mismatch in {column}")
        elif not left.fillna("<NA>").equals(right.fillna("<NA>")):
            raise AssertionError(f"assigned-user mismatch in {column}")


def _expected_category_readout(analysis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (experiment_id, category), frame in analysis.groupby(
        ["experiment_id", "primary_category"], sort=True
    ):
        row: dict[str, float | int | str] = {
            "experiment_id": experiment_id,
            "primary_category": category,
        }
        for arm in ("control", "treatment"):
            assigned = frame.loc[frame["group"] == arm]
            row[f"n_{arm}"] = len(assigned)
            row[f"{arm}_purchases_d30"] = int(assigned["purchased_d30"].sum())
            row[f"{arm}_purchase_rate_d30"] = float(assigned["purchased_d30"].mean())
            for metric in ("gross_revenue", "discount_cost", "net_revenue"):
                row[f"{arm}_{metric}_per_assigned_user_d180"] = float(
                    assigned[f"{metric}_d180"].mean()
                )
        rows.append(row)
    return pd.DataFrame(rows)


def _assert_category_parity(actual: pd.DataFrame, analysis: pd.DataFrame) -> None:
    expected = _expected_category_readout(analysis)
    keys = ["experiment_id", "primary_category"]
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    if actual[keys].to_dict("records") != expected[keys].to_dict("records"):
        raise AssertionError("experiment/category membership mismatch")
    for column in expected.columns[2:]:
        if not np.allclose(actual[column].to_numpy(float), expected[column].to_numpy(float), atol=1e-9):
            raise AssertionError(f"category readout mismatch in {column}")


def _reconciliation_table(analysis: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for experiment_id in sorted(expected["experiment_id"].unique()):
        sql = analysis.loc[analysis["experiment_id"] == experiment_id]
        python = expected.loc[expected["experiment_id"] == experiment_id]
        checks: dict[str, tuple[float | int, float | int]] = {
            "assigned_users": (len(sql), len(python)),
            "control_assigned": (int((sql["group"] == "control").sum()), int((python["group"] == "control").sum())),
            "treatment_assigned": (int((sql["group"] == "treatment").sum()), int((python["group"] == "treatment").sum())),
        }
        for horizon in CONVERSION_HORIZONS:
            checks[f"purchases_d{horizon}"] = (
                int(sql[f"purchased_d{horizon}"].sum()),
                int(python[f"purchased_d{horizon}"].sum()),
            )
        for horizon in ECONOMICS_HORIZONS:
            for metric in ("gross_revenue", "discount_cost", "net_revenue"):
                checks[f"{metric}_d{horizon}"] = (
                    float(sql[f"{metric}_d{horizon}"].sum()),
                    float(python[f"{metric}_d{horizon}"].sum()),
                )
        for check, (sql_value, python_value) in checks.items():
            if not np.isclose(sql_value, python_value, rtol=0, atol=1e-8):
                raise AssertionError(
                    f"{experiment_id} reconciliation mismatch in {check}: "
                    f"SQL={sql_value}, Python={python_value}"
                )
            rows.append({"experiment_id": experiment_id, "check": check, "status": "PASS"})
    return pd.DataFrame(rows)


def run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write SQL outputs and return analysis, category readout, reconciliation."""
    raw_paths = _required_raw_paths()
    canonical = pd.read_csv(CANONICAL_PATH)
    orders = pd.read_csv(raw_paths["orders"])
    expected = _expected_analysis(canonical, orders)
    with duckdb.connect() as connection:
        _load_raw_csvs(connection, raw_paths)
        analysis = _execute_select(connection, SQL_DIR / "build_experiment_analysis.sql")
        connection.register("experiment_analysis", analysis)
        category = _execute_select(connection, SQL_DIR / "category_experiment_readout.sql")

    if tuple(analysis.columns) != ANALYSIS_COLUMNS:
        raise AssertionError("analysis output columns do not match the declared contract")
    _assert_frame_parity(analysis, expected)
    _assert_category_parity(category, analysis)
    reconciliation = _reconciliation_table(analysis, expected)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(DERIVED_DIR / "experiment_analysis.csv", index=False)
    category.to_csv(DERIVED_DIR / "category_experiment_readout.csv", index=False)
    return analysis, category, reconciliation


def main() -> None:
    _, _, reconciliation = run_pipeline()
    print(reconciliation.groupby("experiment_id").size().rename("checks").to_string())


if __name__ == "__main__":
    main()
