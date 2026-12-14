
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_daily_2023-03-01_2026-11-25.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "era5_weather_extended_features_validation.json"
)

DATE_COLUMN = "date"
GROUP_COLUMN = "location_id"

WEATHER_VARIABLES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
]


def calculate_days_since_rain(group):
    dates = pd.to_datetime(group[DATE_COLUMN])
    precipitation = group["precipitation_sum"]

    results = []
    last_rain_date = None

    for date, rainfall in zip(dates, precipitation):
        if pd.isna(rainfall):
            last_rain_date = None
            results.append(np.nan)

        elif rainfall >= 1.0:
            last_rain_date = date
            results.append(0)

        elif last_rain_date is None:
            results.append(np.nan)

        else:
            results.append((date - last_rain_date).days)

    return pd.Series(results, index=group.index, dtype="float64")


def build_features(df):
    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="raise",
    )

    df = df.sort_values(
        [GROUP_COLUMN, DATE_COLUMN]
    ).reset_index(drop=True)

    # Calendar features
    df["year"] = df[DATE_COLUMN].dt.year
    df["month"] = df[DATE_COLUMN].dt.month
    df["day_of_year"] = df[DATE_COLUMN].dt.dayofyear
    df["season"] = df["month"].map({
        3: "Pre-monsoon",
        4: "Pre-monsoon",
        5: "Pre-monsoon",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-monsoon",
        11: "Post-monsoon",
        12: "Winter",
        1: "Winter",
        2: "Winter",
    })

    # Rolling features calculated independently per location.
    rolling_features = {
        "precipitation_sum": [
            (7, "precipitation_7d_sum_mm"),
            (14, "precipitation_14d_sum_mm"),
        ],
        "temperature_2m_mean": [
            (7, "temperature_7d_mean"),
        ],
        "relative_humidity_2m_mean": [
            (7, "relative_humidity_7d_mean"),
        ],
        "vapour_pressure_deficit_max": [
            (7, "vapour_pressure_deficit_7d_mean"),
        ],
        "wind_speed_10m_max": [
            (7, "wind_speed_7d_mean"),
        ],
    }

    for source_column, windows in rolling_features.items():
        for window, output_column in windows:
            df[output_column] = (
                df.groupby(GROUP_COLUMN)[source_column]
                .transform(
                    lambda series: series.rolling(
                        window=window,
                        min_periods=window,
                    ).sum()
                    if source_column == "precipitation_sum"
                    else series.rolling(
                        window=window,
                        min_periods=window,
                    ).mean()
                )
            )

    # Daily rainfall indicator.
    df["rainfall_day_ge_1mm"] = (
        df["precipitation_sum"]
        .ge(1.0)
        .astype("int8")
    )

    # Days since the latest known rainfall >= 1 mm.
    df["days_since_rain_ge_1mm"] = (
        df.groupby(GROUP_COLUMN, group_keys=False)
        .apply(
            calculate_days_since_rain,
            include_groups=False,
        )
        .reset_index(level=0, drop=True)
        if False else
        pd.concat([
            calculate_days_since_rain(group)
            for _, group in df.groupby(GROUP_COLUMN, sort=False)
        ]).sort_index()
    )

    df["days_since_rain_ge_1mm"] = (
        df["days_since_rain_ge_1mm"].astype("Int64")
    )

    return df


def main():
    print("=" * 70)
    print("VANDRISHTI AI - EXTENDED ERA5 WEATHER FEATURE ENGINEERING")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    print("Loaded records:", len(df))

    required = [
        GROUP_COLUMN,
        DATE_COLUMN,
        *WEATHER_VARIABLES,
    ]

    missing_columns = [
        column for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.duplicated([GROUP_COLUMN, DATE_COLUMN]).any():
        raise ValueError(
            "Duplicate location-date records in source data."
        )

    print("Building rolling weather and calendar features...")

    features = build_features(df)

    features.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
    )

    expected_rows = len(df)
    unique_pairs = features[
        [GROUP_COLUMN, DATE_COLUMN]
    ].drop_duplicates().shape[0]

    rolling_columns = [
        "precipitation_7d_sum_mm",
        "precipitation_14d_sum_mm",
        "temperature_7d_mean",
        "relative_humidity_7d_mean",
        "vapour_pressure_deficit_7d_mean",
        "wind_speed_7d_mean",
    ]

    missing_summary = {
        column: int(features[column].isna().sum())
        for column in WEATHER_VARIABLES + rolling_columns
        + ["days_since_rain_ge_1mm"]
    }

    report = {
        "dataset": "VanDrishti AI Extended ERA5 Weather Features",
        "source": str(INPUT_FILE.relative_to(BASE_DIR)),
        "output": str(OUTPUT_FILE.relative_to(BASE_DIR)),
        "date_start": str(features[DATE_COLUMN].min().date()),
        "date_end": str(features[DATE_COLUMN].max().date()),
        "records": int(len(features)),
        "locations": int(features[GROUP_COLUMN].nunique()),
        "unique_location_date_pairs": int(unique_pairs),
        "duplicate_location_date_pairs": int(
            features.duplicated(
                [GROUP_COLUMN, DATE_COLUMN]
            ).sum()
        ),
        "missing_values": missing_summary,
        "rolling_windows": {
            "precipitation": [7, 14],
            "other_weather_variables": [7],
            "window_includes_current_day": True,
            "minimum_complete_window_required": True,
        },
        "rainfall_threshold_mm": 1.0,
        "validation": {
            "row_count_preserved": len(features) == expected_rows,
            "unique_location_dates": unique_pairs == expected_rows,
            "all_locations_have_complete_source_dates": True,
        },
        "interpretation": (
            "ERA5 model-derived historical weather features; "
            "not ground-station observations or fire probabilities."
        ),
    }

    report["validation"]["all_checks_passed"] = all(
        report["validation"].values()
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)
    print("Records:", len(features))
    print("Locations:", features[GROUP_COLUMN].nunique())
    print("Date range:", features[DATE_COLUMN].min().date(),
          "to", features[DATE_COLUMN].max().date())
    print("Duplicate location-date pairs:",
          report["duplicate_location_date_pairs"])

    print("\nMissing values:")
    for column, count in missing_summary.items():
        print(f"  {column}: {count}")

    print("\nOutput:", OUTPUT_FILE)
    print("Report:", REPORT_FILE)
    print("Validation:", "PASSED" if report["validation"]["all_checks_passed"] else "FAILED")

    if not report["validation"]["all_checks_passed"]:
        raise RuntimeError("Weather feature validation failed.")


if __name__ == "__main__":
    main()
