
"""
VanDrishti AI - Weather Feature Engineering

Creates descriptive weather indicators from historical ERA5 data.

Input:
    data/processed/era5_uttarakhand_daily_2026-10-01_2026-11-25.csv

Outputs:
    data/processed/era5_uttarakhand_weather_features.csv
    reports/era5_weather_features_summary.txt

These are descriptive environmental features, NOT a trained
fire-risk model or validated fire predictions.
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "era5_uttarakhand_daily_2026-10-01_2026-11-25.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "era5_uttarakhand_weather_features.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports" /
    "era5_weather_features_summary.txt"
)

WEATHER_COLUMNS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
]

RAIN_THRESHOLD_MM = 1.0


def calculate_dry_spell(rainfall):
    """
    Calculate days since the most recent day with >= 1 mm rainfall.

    Days before the first qualifying rainfall event are unknown
    and are therefore represented as missing values.
    """

    last_rain_position = None
    durations = []

    for position, value in enumerate(rainfall):
        if pd.notna(value) and value >= RAIN_THRESHOLD_MM:
            last_rain_position = position
            durations.append(0)

        elif last_rain_position is None:
            durations.append(pd.NA)

        else:
            durations.append(position - last_rain_position)

    return pd.array(durations, dtype="Int64")


def main():

    print("=" * 65)
    print("VANDRISHTI AI - WEATHER FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "location_id",
        "date",
        "returned_latitude",
        "returned_longitude",
        *WEATHER_COLUMNS,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input columns: {missing_columns}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise",
    )

    for column in WEATHER_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df[WEATHER_COLUMNS].isna().any().any():
        raise ValueError(
            "Weather input contains missing values."
        )

    if df.duplicated(
        subset=["location_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate location-date records found."
        )

    df = df.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    print(f"Input records: {len(df)}")
    print(f"Locations: {df['location_id'].nunique()}")

    # --------------------------------------------------
    # Rolling weather features, calculated per location.
    # --------------------------------------------------

    grouped = df.groupby("location_id", sort=False)

    df["precipitation_7d_sum_mm"] = grouped[
        "precipitation_sum"
    ].transform(
        lambda values: values.rolling(
            window=7,
            min_periods=7,
        ).sum()
    )

    df["precipitation_14d_sum_mm"] = grouped[
        "precipitation_sum"
    ].transform(
        lambda values: values.rolling(
            window=14,
            min_periods=14,
        ).sum()
    )

    df["temperature_7d_mean"] = grouped[
        "temperature_2m_mean"
    ].transform(
        lambda values: values.rolling(
            window=7,
            min_periods=7,
        ).mean()
    )

    df["relative_humidity_7d_mean"] = grouped[
        "relative_humidity_2m_mean"
    ].transform(
        lambda values: values.rolling(
            window=7,
            min_periods=7,
        ).mean()
    )

    df["vapour_pressure_deficit_7d_mean"] = grouped[
        "vapour_pressure_deficit_max"
    ].transform(
        lambda values: values.rolling(
            window=7,
            min_periods=7,
        ).mean()
    )

    df["wind_speed_7d_mean"] = grouped[
        "wind_speed_10m_max"
    ].transform(
        lambda values: values.rolling(
            window=7,
            min_periods=7,
        ).mean()
    )

    # --------------------------------------------------
    # Dry-spell duration without groupby.apply().
    # This preserves all original DataFrame columns.
    # --------------------------------------------------

    df["days_since_rain_ge_1mm"] = (
        df.groupby(
            "location_id",
            sort=False,
        )["precipitation_sum"]
        .transform(calculate_dry_spell)
    )

    # Daily rainfall indicator.
    df["rainfall_day_ge_1mm"] = (
        df["precipitation_sum"] >= RAIN_THRESHOLD_MM
    ).astype("int8")

    df["feature_window_definition"] = (
        "Trailing calendar days including current date"
    )

    df["rainfall_event_threshold_mm"] = RAIN_THRESHOLD_MM

    # --------------------------------------------------
    # Validate structure before saving.
    # --------------------------------------------------

    expected_records = 78 * 56

    if len(df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} records, got {len(df)}"
        )

    if df["location_id"].nunique() != 78:
        raise ValueError("Expected 78 sampling locations.")

    if df.duplicated(
        subset=["location_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate location-date rows appeared during processing."
        )

    if df["days_since_rain_ge_1mm"].dtype.name != "Int64":
        raise TypeError("Dry-spell feature has an unexpected data type.")

    # --------------------------------------------------
    # Save output.
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    feature_columns = [
        "precipitation_7d_sum_mm",
        "precipitation_14d_sum_mm",
        "temperature_7d_mean",
        "relative_humidity_7d_mean",
        "vapour_pressure_deficit_7d_mean",
        "wind_speed_7d_mean",
        "days_since_rain_ge_1mm",
    ]

    print("\nDerived features:")

    for column in feature_columns:
        print(
            f"{column}: "
            f"{df[column].notna().sum()} valid records, "
            f"{df[column].isna().sum()} missing"
        )

    print("\nFeature statistics:")

    print(
        df[feature_columns]
        .describe()
        .round(3)
        .to_string()
    )

    unique_model_coordinates = df[
        ["returned_latitude", "returned_longitude"]
    ].drop_duplicates().shape[0]

    report = [
        "VANDRISHTI AI - WEATHER FEATURE ENGINEERING REPORT",
        "=" * 65,
        f"Input file: {INPUT_FILE}",
        f"Output file: {OUTPUT_FILE}",
        f"Input/output records: {len(df)}",
        f"Sampling locations: {df['location_id'].nunique()}",
        f"Distinct ERA5 coordinates: {unique_model_coordinates}",
        f"First date: {df['date'].min().date()}",
        f"Last date: {df['date'].max().date()}",
        "",
        "Derived features:",
        *[
            (
                f"{column}: "
                f"{df[column].notna().sum()} valid, "
                f"{df[column].isna().sum()} missing"
            )
            for column in feature_columns
        ],
        "",
        "Definitions:",
        "- 7-day and 14-day rainfall sums include current date.",
        "- Rolling means include current date.",
        "- Rolling windows require all daily records in the window.",
        "- Rainfall event threshold: >= 1.0 mm/day.",
        "- Days since rain counts days after latest qualifying rainfall.",
        "- Before the first qualifying rainfall event, duration is missing.",
        "",
        "Limitations:",
        "- ERA5 is reanalysis data, not station observations.",
        "- Multiple locations may share ERA5 grid coordinates.",
        "- Features are descriptive, not fire probabilities.",
        "- No trained model or fire-risk accuracy is claimed.",
        "- No ground-truth fire labels were used.",
    ]

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nFeature engineering completed successfully.")
    print(f"CSV: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()
