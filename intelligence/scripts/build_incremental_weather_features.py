
"""
VANDRISHTI AI
INCREMENTAL ERA5 WEATHER FEATURE BUILDER

Purpose:
    1. Preserve the original historical ERA5 daily dataset.
    2. Combine it with the separately maintained incremental ledger.
    3. Validate location, date, coordinate and observation continuity.
    4. Calculate rolling weather features across the complete sequence.
    5. Preserve existing versioned outputs instead of overwriting them.
    6. Generate a machine-readable validation report.

Important:
    ERA5 values are reanalysis/model estimates, not station observations.
    Weather screening features are historical context, not calibrated
    fire probabilities or operational fire forecasts.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "intelligence" / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "intelligence" / "reports"

HISTORICAL_FILE = (
    PROCESSED_DIR
    / "era5_uttarakhand_daily_2023-03-01_2026-11-25.csv"
)

INCREMENTAL_FILE = (
    PROCESSED_DIR
    / "era5_uttarakhand_daily_incremental.csv"
)

DAILY_OUTPUT = (
    PROCESSED_DIR
    / "era5_uttarakhand_daily_2023-03-01_2026-11-29_incremental.csv"
)

FEATURE_OUTPUT = (
    PROCESSED_DIR
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-29_incremental.csv"
)

REPORT_OUTPUT = (
    REPORT_DIR
    / "era5_incremental_weather_features_validation.json"
)


# ============================================================
# EXPECTED DATA CONTRACT
# ============================================================

EXPECTED_LOCATIONS = 78
EXPECTED_HISTORICAL_ROWS = 106548
EXPECTED_INCREMENTAL_ROWS = 312

EXPECTED_START_DATE = pd.Timestamp("2023-03-01")
EXPECTED_HISTORICAL_END = pd.Timestamp("2026-11-25")

WEATHER_VARIABLES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
]

COORDINATE_COLUMNS = [
    "requested_latitude",
    "requested_longitude",
    "returned_latitude",
    "returned_longitude",
]

REQUIRED_COLUMNS = [
    "location_id",
    "date",
    *WEATHER_VARIABLES,
]

FEATURE_COLUMNS = [
    "year",
    "month",
    "day_of_year",
    "season",
    "precipitation_7d_sum_mm",
    "precipitation_14d_sum_mm",
    "temperature_7d_mean",
    "relative_humidity_7d_mean",
    "vapour_pressure_deficit_7d_mean",
    "wind_speed_7d_mean",
    "days_since_rain_ge_1mm",
    "rainfall_day_ge_1mm",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def print_section(message: str) -> None:
    print("\n" + "=" * 65)
    print(message)
    print("=" * 65)


def season_from_month(month: int) -> str:
    """Assign the project's four meteorological seasons."""

    month = int(month)

    if month in (3, 4, 5):
        return "Pre-monsoon"

    if month in (6, 7, 8, 9):
        return "Monsoon"

    if month in (10, 11):
        return "Post-monsoon"

    return "Winter"


def atomic_csv_write(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Write a CSV through a temporary file before promotion."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        dataframe.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_json_write(data: dict, output_path: Path) -> None:
    """Write a JSON report safely, converting NumPy values."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".json.tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(
                data,
                handle,
                indent=2,
                ensure_ascii=False,
                default=lambda value: (
                    value.item()
                    if isinstance(value, np.generic)
                    else str(value)
                ),
            )

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# ============================================================
# INPUT LOADING
# ============================================================

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:

    if not HISTORICAL_FILE.exists():
        raise FileNotFoundError(
            f"Historical ERA5 file not found:\n{HISTORICAL_FILE}"
        )

    if not INCREMENTAL_FILE.exists():
        raise FileNotFoundError(
            f"Incremental ERA5 ledger not found:\n{INCREMENTAL_FILE}"
        )

    historical = pd.read_csv(HISTORICAL_FILE)
    incremental = pd.read_csv(INCREMENTAL_FILE)

    for name, dataframe in (
        ("historical", historical),
        ("incremental", incremental),
    ):
        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"{name} input is missing required columns: {missing}"
            )

        dataframe["date"] = pd.to_datetime(
            dataframe["date"],
            errors="raise",
        ).dt.normalize()

        for column in WEATHER_VARIABLES + COORDINATE_COLUMNS:
            if column in dataframe.columns:
                dataframe[column] = pd.to_numeric(
                    dataframe[column],
                    errors="coerce",
                )

        dataframe["location_id"] = (
            dataframe["location_id"].astype(str)
        )

    return historical, incremental


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_inputs(
    historical: pd.DataFrame,
    incremental: pd.DataFrame,
) -> None:

    if len(historical) != EXPECTED_HISTORICAL_ROWS:
        raise ValueError(
            "Unexpected historical row count: "
            f"{len(historical)}; expected {EXPECTED_HISTORICAL_ROWS}"
        )

    if len(incremental) != EXPECTED_INCREMENTAL_ROWS:
        raise ValueError(
            "Unexpected incremental row count: "
            f"{len(incremental)}; expected {EXPECTED_INCREMENTAL_ROWS}"
        )

    if historical["location_id"].nunique() != EXPECTED_LOCATIONS:
        raise ValueError("Historical input does not contain 78 locations.")

    if incremental["location_id"].nunique() != EXPECTED_LOCATIONS:
        raise ValueError("Incremental input does not contain 78 locations.")

    if historical.duplicated(["location_id", "date"]).any():
        raise ValueError("Historical input contains duplicate location/date keys.")

    if incremental.duplicated(["location_id", "date"]).any():
        raise ValueError("Incremental input contains duplicate location/date keys.")

    if historical[WEATHER_VARIABLES].isna().any().any():
        raise ValueError("Historical input contains missing weather values.")

    if incremental[WEATHER_VARIABLES].isna().any().any():
        raise ValueError("Incremental input contains missing weather values.")

    if historical["date"].min() != EXPECTED_START_DATE:
        raise ValueError("Unexpected historical start date.")

    if historical["date"].max() != EXPECTED_HISTORICAL_END:
        raise ValueError("Unexpected historical end date.")

    if incremental["date"].min() != (
        EXPECTED_HISTORICAL_END + pd.Timedelta(days=1)
    ):
        raise ValueError(
            "Incremental ledger does not begin immediately after history."
        )

    if set(historical["location_id"]) != set(incremental["location_id"]):
        raise ValueError(
            "Historical and incremental location IDs do not match."
        )

    # Verify requested coordinates for every location.
    for column in (
        "requested_latitude",
        "requested_longitude",
    ):
        if column in historical.columns and column in incremental.columns:

            history_coordinates = (
                historical[["location_id", column]]
                .drop_duplicates()
                .sort_values("location_id")
                .reset_index(drop=True)
            )

            incremental_coordinates = (
                incremental[["location_id", column]]
                .drop_duplicates()
                .sort_values("location_id")
                .reset_index(drop=True)
            )

            if len(history_coordinates) != EXPECTED_LOCATIONS:
                raise ValueError(
                    f"Historical {column} values are not unique per location."
                )

            if len(incremental_coordinates) != EXPECTED_LOCATIONS:
                raise ValueError(
                    f"Incremental {column} values are not unique per location."
                )

            comparison = history_coordinates.merge(
                incremental_coordinates,
                on="location_id",
                suffixes=("_history", "_incremental"),
                validate="one_to_one",
            )

            if not np.allclose(
                comparison[f"{column}_history"],
                comparison[f"{column}_incremental"],
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError(
                    f"Coordinate mismatch detected for {column}."
                )


# ============================================================
# DAILY DATASET
# ============================================================

def build_daily_dataset(
    historical: pd.DataFrame,
    incremental: pd.DataFrame,
) -> pd.DataFrame:

    combined = pd.concat(
        [historical, incremental],
        ignore_index=True,
        sort=False,
    )

    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()

    combined = combined.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    if combined.duplicated(["location_id", "date"]).any():
        raise ValueError(
            "Combined dataset contains duplicate location/date keys."
        )

    expected_dates = pd.date_range(
        EXPECTED_START_DATE,
        incremental["date"].max(),
        freq="D",
    )

    for location_id, group in combined.groupby("location_id"):

        actual_dates = pd.DatetimeIndex(
            group["date"].sort_values()
        )

        if not actual_dates.equals(expected_dates):
            raise ValueError(
                "Missing or unexpected daily observations for "
                f"location {location_id}."
            )

    return combined


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_days_since_rain(
    dates: pd.Series,
    precipitation: pd.Series,
) -> pd.Series:
    """
    Calculate days since the most recent precipitation event >= 1 mm.

    Missing precipitation resets the known reference date to unknown.
    """

    results = []
    last_rain_date = None

    for date, rainfall in zip(dates, precipitation):

        if pd.isna(rainfall):
            last_rain_date = None
            results.append(np.nan)
            continue

        if rainfall >= 1.0:
            last_rain_date = date
            results.append(0)
            continue

        if last_rain_date is None:
            results.append(np.nan)
            continue

        results.append((date - last_rain_date).days)

    return pd.Series(results, index=dates.index, dtype="float64")


def build_features(daily: pd.DataFrame) -> pd.DataFrame:

    feature_groups = []

    for location_id, source_group in daily.groupby(
        "location_id",
        sort=True,
    ):

        group = source_group.copy().sort_values("date")

        group["year"] = group["date"].dt.year
        group["month"] = group["date"].dt.month
        group["day_of_year"] = group["date"].dt.day_of_year

        group["season"] = group["month"].map(season_from_month)

        group["precipitation_7d_sum_mm"] = (
            group["precipitation_sum"]
            .rolling(window=7, min_periods=7)
            .sum()
        )

        group["precipitation_14d_sum_mm"] = (
            group["precipitation_sum"]
            .rolling(window=14, min_periods=14)
            .sum()
        )

        group["temperature_7d_mean"] = (
            group["temperature_2m_mean"]
            .rolling(window=7, min_periods=7)
            .mean()
        )

        group["relative_humidity_7d_mean"] = (
            group["relative_humidity_2m_mean"]
            .rolling(window=7, min_periods=7)
            .mean()
        )

        group["vapour_pressure_deficit_7d_mean"] = (
            group["vapour_pressure_deficit_max"]
            .rolling(window=7, min_periods=7)
            .mean()
        )

        group["wind_speed_7d_mean"] = (
            group["wind_speed_10m_max"]
            .rolling(window=7, min_periods=7)
            .mean()
        )

        group["rainfall_day_ge_1mm"] = (
            group["precipitation_sum"] >= 1.0
        ).astype("int8")

        group["days_since_rain_ge_1mm"] = calculate_days_since_rain(
            group["date"],
            group["precipitation_sum"],
        )

        feature_groups.append(group)

    features = pd.concat(
        feature_groups,
        ignore_index=True,
    )

    features = features.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    return features


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_outputs(
    historical: pd.DataFrame,
    incremental: pd.DataFrame,
    daily: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, bool]:

    expected_total = (
        EXPECTED_HISTORICAL_ROWS
        + EXPECTED_INCREMENTAL_ROWS
    )

    checks = {}

    checks["historical row count preserved"] = (
        len(historical) == EXPECTED_HISTORICAL_ROWS
    )

    checks["incremental row count"] = (
        len(incremental) == EXPECTED_INCREMENTAL_ROWS
    )

    checks["combined row count"] = (
        len(daily) == expected_total
    )

    checks["78 locations"] = (
        daily["location_id"].nunique() == EXPECTED_LOCATIONS
    )

    checks["daily sequence begins at expected date"] = (
        daily["date"].min() == EXPECTED_START_DATE
    )

    checks["daily sequence ends at incremental endpoint"] = (
        daily["date"].max() == incremental["date"].max()
    )

    checks["no duplicate location/date keys"] = (
        not daily.duplicated(["location_id", "date"]).any()
    )

    checks["no missing source weather variables"] = (
        not daily[WEATHER_VARIABLES].isna().any().any()
    )

    checks["all expected feature columns exist"] = (
        all(column in features.columns for column in FEATURE_COLUMNS)
    )

    first_location = (
        features.sort_values("date")
        .loc[
            features["location_id"]
            == sorted(features["location_id"].unique())[0]
        ]
        .reset_index(drop=True)
    )

    checks["first six 7-day temperature windows are null"] = (
        first_location["temperature_7d_mean"]
        .iloc[:6]
        .isna()
        .all()
    )

    checks["seventh 7-day temperature window is populated"] = (
        pd.notna(first_location["temperature_7d_mean"].iloc[6])
    )

    recent = features[
        features["date"] > EXPECTED_HISTORICAL_END
    ]

    recent_7d_columns = [
        "temperature_7d_mean",
        "relative_humidity_7d_mean",
        "vapour_pressure_deficit_7d_mean",
        "wind_speed_7d_mean",
        "precipitation_7d_sum_mm",
    ]

    checks["new dates have complete 7-day rolling features"] = (
        recent[recent_7d_columns]
        .notna()
        .all()
        .all()
    )

    checks["new dates have complete 14-day rainfall windows"] = (
        recent["precipitation_14d_sum_mm"]
        .notna()
        .all()
    )

    # Convert to native Python bools immediately.
    return {
        name: bool(passed)
        for name, passed in checks.items()
    }


# ============================================================
# REPORT
# ============================================================

def build_report(
    historical: pd.DataFrame,
    incremental: pd.DataFrame,
    daily: pd.DataFrame,
    features: pd.DataFrame,
    checks: dict[str, bool],
) -> dict:

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "SUCCESS",
        "historical_input": str(HISTORICAL_FILE),
        "incremental_input": str(INCREMENTAL_FILE),
        "daily_output": str(DAILY_OUTPUT),
        "feature_output": str(FEATURE_OUTPUT),
        "historical_rows": int(len(historical)),
        "incremental_rows": int(len(incremental)),
        "combined_rows": int(len(daily)),
        "locations": int(daily["location_id"].nunique()),
        "date_start": daily["date"].min().strftime("%Y-%m-%d"),
        "date_end": daily["date"].max().strftime("%Y-%m-%d"),
        "feature_rows": int(len(features)),
        "validation_checks": {
            name: bool(passed)
            for name, passed in checks.items()
        },
        "limitations": [
            "ERA5 values are reanalysis/model estimates, not station observations.",
            "Rolling features are historical context, not a calibrated fire forecast.",
            "No missing source weather values were imputed.",
            "The historical baseline input was not modified.",
            "Incremental weather dates are limited to the dates available in the ledger.",
        ],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print_section(
        "VANDRISHTI AI - INCREMENTAL WEATHER FEATURE BUILDER"
    )

    historical, incremental = load_inputs()

    print("Historical rows:", len(historical))
    print("Incremental rows:", len(incremental))

    validate_inputs(historical, incremental)

    # If both CSV outputs exist, reuse them.
    # This is important when a previous run completed CSV writing
    # but failed only during JSON report serialization.
    if DAILY_OUTPUT.exists() and FEATURE_OUTPUT.exists():

        print("\nExisting versioned CSV outputs found.")
        print("Reusing them; no CSV files will be overwritten.")

        daily = pd.read_csv(
            DAILY_OUTPUT,
            parse_dates=["date"],
        )

        features = pd.read_csv(
            FEATURE_OUTPUT,
            parse_dates=["date"],
        )

    elif DAILY_OUTPUT.exists() or FEATURE_OUTPUT.exists():

        raise FileExistsError(
            "Only one versioned CSV output exists. "
            "Refusing to overwrite or combine incomplete outputs:\n"
            f"{DAILY_OUTPUT}\n{FEATURE_OUTPUT}"
        )

    else:

        print("\nBuilding combined daily dataset...")

        daily = build_daily_dataset(
            historical,
            incremental,
        )

        print("Combined daily rows:", len(daily))
        print(
            "Date range:",
            daily["date"].min(),
            "to",
            daily["date"].max(),
        )

        print("\nCalculating rolling weather features...")

        features = build_features(daily)

        print("\nWriting versioned CSV outputs...")

        atomic_csv_write(daily, DAILY_OUTPUT)
        atomic_csv_write(features, FEATURE_OUTPUT)

    # Validate the actual files that will be represented in the report.
    checks = validate_outputs(
        historical,
        incremental,
        daily,
        features,
    )

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():
        print(
            ("PASS" if passed else "FAIL"),
            "-",
            name,
        )

    if not all(checks.values()):
        raise RuntimeError(
            "Feature validation failed. "
            "The validation report will not claim success."
        )

    report = build_report(
        historical,
        incremental,
        daily,
        features,
        checks,
    )

    atomic_json_write(
        report,
        REPORT_OUTPUT,
    )

    print_section("BUILD COMPLETE")

    print("Daily output:", DAILY_OUTPUT)
    print("Feature output:", FEATURE_OUTPUT)
    print("Validation report:", REPORT_OUTPUT)
    print("Validation checks passed:", sum(checks.values()))
    print("Validation checks failed:", len(checks) - sum(checks.values()))
    print("Overall: PASS")


if __name__ == "__main__":
    main()
