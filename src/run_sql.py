"""Execute the DuckDB experiment readout and fail fast on Python parity."""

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

ANALYSIS_COLUMNS = (
    "user_id",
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
    "made_first_purchase_30d",
    "coupon_used",
    "coupon_face_value",
    "orders_180d",
    "gross_revenue_180d",
    "discount_cost_180d",
    "net_revenue_180d",
)
EARLY_COUNT_COLUMNS = ANALYSIS_COLUMNS[6:11]
REVENUE_COLUMNS = (
    "gross_revenue_180d",
    "discount_cost_180d",
    "net_revenue_180d",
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
    """Load CSVs and normalize the documented coupon-redemption field aliases."""
    for table_name, path in raw_paths.items():
        connection.execute(
            f"CREATE OR REPLACE TABLE raw_{table_name} AS SELECT * FROM read_csv_auto(?)",
            [str(path)],
        )

    for table_name in ("users", "experiment_exposures", "web_events", "orders"):
        connection.execute(f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM raw_{table_name}")

    redemption_columns = {
        row[1] for row in connection.execute("PRAGMA table_info('raw_coupon_redemptions')").fetchall()
    }
    day_column = "redemption_day" if "redemption_day" in redemption_columns else "redeemed_day"
    amount_column = "coupon_amount" if "coupon_amount" in redemption_columns else "coupon_discount_amount"
    if not {"user_id", day_column, amount_column}.issubset(redemption_columns):
        raise ValueError("coupon_redemptions must contain user_id, redemption day, and coupon amount")
    connection.execute(
        "CREATE OR REPLACE VIEW coupon_redemptions AS "
        f"SELECT user_id, {day_column} AS redemption_day, {amount_column} AS coupon_amount "
        "FROM raw_coupon_redemptions"
    )


def _execute_select(connection: duckdb.DuckDBPyConnection, sql_path: Path) -> pd.DataFrame:
    return connection.execute(sql_path.read_text(encoding="utf-8")).fetchdf()


def _assert_frame_parity(actual: pd.DataFrame, expected: pd.DataFrame, columns: tuple[str, ...]) -> None:
    actual = actual.loc[:, columns].sort_values("user_id").reset_index(drop=True)
    expected = expected.loc[:, columns].sort_values("user_id").reset_index(drop=True)
    if len(actual) != len(expected):
        raise AssertionError(f"assigned-user row count mismatch: SQL={len(actual)}, canonical={len(expected)}")
    for column in columns:
        left, right = actual[column], expected[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            if not np.allclose(left.to_numpy(float), right.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True):
                raise AssertionError(f"assigned-user mismatch in {column}")
        elif not left.equals(right):
            raise AssertionError(f"assigned-user mismatch in {column}")


def _expected_category_readout(canonical: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for category, category_frame in canonical.groupby("primary_category", sort=True):
        by_arm = {arm: category_frame.loc[category_frame["group"] == arm] for arm in ("control", "treatment")}
        row: dict[str, float | int | str] = {"primary_category": category}
        for arm, arm_frame in by_arm.items():
            prefix = arm
            count = len(arm_frame)
            row[f"n_{prefix}"] = count
            row[f"{prefix}_purchases_30d"] = int(arm_frame["made_first_purchase_30d"].sum())
            row[f"{prefix}_purchase_rate_30d"] = float(arm_frame["made_first_purchase_30d"].mean())
            row[f"{prefix}_coupon_users_30d"] = int(arm_frame["coupon_used"].sum())
            row[f"{prefix}_coupon_usage_rate_30d"] = float(arm_frame["coupon_used"].mean())
            for metric in ("gross_revenue", "discount_cost", "net_revenue"):
                row[f"{prefix}_{metric}_per_assigned_user_180d"] = float(
                    arm_frame[f"{metric}_180d"].sum() / count
                )
        for metric in (
            "purchase_rate_30d",
            "coupon_usage_rate_30d",
            "gross_revenue_per_assigned_user_180d",
            "discount_cost_per_assigned_user_180d",
            "net_revenue_per_assigned_user_180d",
        ):
            row[f"incremental_{metric}"] = float(row[f"treatment_{metric}"] - row[f"control_{metric}"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("primary_category").reset_index(drop=True)


def _assert_category_parity(actual: pd.DataFrame, canonical: pd.DataFrame) -> None:
    expected = _expected_category_readout(canonical)
    columns = tuple(expected.columns)
    actual = actual.loc[:, columns].sort_values("primary_category").reset_index(drop=True)
    if actual["primary_category"].tolist() != expected["primary_category"].tolist():
        raise AssertionError("category membership mismatch")
    for column in columns[1:]:
        if not np.allclose(actual[column].to_numpy(float), expected[column].to_numpy(float), rtol=0, atol=1e-9):
            raise AssertionError(f"category readout mismatch in {column}")


def _reconciliation_table(analysis: pd.DataFrame, canonical: pd.DataFrame) -> pd.DataFrame:
    control = analysis.loc[analysis["group"] == "control"]
    treatment = analysis.loc[analysis["group"] == "treatment"]
    expected_control = canonical.loc[canonical["group"] == "control"]
    expected_treatment = canonical.loc[canonical["group"] == "treatment"]
    checks = {
        "assigned_users": (len(analysis), len(canonical)),
        "control_assigned": (len(control), len(expected_control)),
        "treatment_assigned": (len(treatment), len(expected_treatment)),
        "purchases_30d": (int(analysis["made_first_purchase_30d"].sum()), int(canonical["made_first_purchase_30d"].sum())),
        "control_purchase_rate": (float(control["made_first_purchase_30d"].mean()), float(expected_control["made_first_purchase_30d"].mean())),
        "treatment_purchase_rate": (float(treatment["made_first_purchase_30d"].mean()), float(expected_treatment["made_first_purchase_30d"].mean())),
        "purchase_rate_lift": (float(treatment["made_first_purchase_30d"].mean() - control["made_first_purchase_30d"].mean()), float(expected_treatment["made_first_purchase_30d"].mean() - expected_control["made_first_purchase_30d"].mean())),
        "gross_revenue_180d": (float(analysis["gross_revenue_180d"].sum()), float(canonical["gross_revenue_180d"].sum())),
        "discount_cost_180d": (float(analysis["discount_cost_180d"].sum()), float(canonical["discount_cost_180d"].sum())),
        "net_revenue_180d": (float(analysis["net_revenue_180d"].sum()), float(canonical["net_revenue_180d"].sum())),
        "category_sizes": (analysis.groupby("primary_category").size().to_dict(), canonical.groupby("primary_category").size().to_dict()),
    }
    rows = []
    for check, (sql_value, python_value) in checks.items():
        matched = sql_value == python_value if isinstance(sql_value, dict) else bool(np.isclose(sql_value, python_value, rtol=0, atol=1e-9))
        if not matched:
            raise AssertionError(f"reconciliation mismatch in {check}: SQL={sql_value}, canonical={python_value}")
        rows.append({"check": check, "status": "PASS"})
    return pd.DataFrame(rows)


def run_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Write both SQL outputs and return them with the passed reconciliation table."""
    raw_paths = _required_raw_paths()
    canonical = pd.read_csv(CANONICAL_PATH)
    with duckdb.connect() as connection:
        _load_raw_csvs(connection, raw_paths)
        analysis = _execute_select(connection, SQL_DIR / "build_experiment_analysis.sql")
        connection.register("experiment_analysis", analysis)
        category_readout = _execute_select(connection, SQL_DIR / "category_experiment_readout.sql")

    if tuple(analysis.columns) != ANALYSIS_COLUMNS:
        raise AssertionError("analysis output columns do not match the declared contract")
    _assert_frame_parity(analysis, canonical, ANALYSIS_COLUMNS)
    _assert_category_parity(category_readout, canonical)
    reconciliation = _reconciliation_table(analysis, canonical)
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(DERIVED_DIR / "experiment_analysis.csv", index=False)
    category_readout.to_csv(DERIVED_DIR / "category_experiment_readout.csv", index=False)
    return analysis, category_readout, reconciliation


def main() -> None:
    _, _, reconciliation = run_pipeline()
    print("SQL/Python reconciliation")
    print(reconciliation.to_string(index=False))


if __name__ == "__main__":
    main()
