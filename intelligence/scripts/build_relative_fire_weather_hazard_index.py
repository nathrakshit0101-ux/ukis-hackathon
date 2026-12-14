
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-25.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "fire_weather_relative_hazard_index_2023-03-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "fire_weather_relative_hazard_index_validation.json"
)

REQUIRED_COLUMNS = [
    "location_id",
    "requested_latitude",
    "requested_longitude",
    "returned_latitude",
    "returned_longitude",
    "date",
    "season",
    "temperature_7d_mean",
    "relative_humidity_7d_mean",
    "precipitation_7d_sum_mm",
    "precipitation_14d_sum_mm",
    "vapour_pressure_deficit_7d_mean",
    "wind_speed_7d_mean",
    "days_since_rain_ge_1mm",
]

NUMERIC_COLUMNS = [
    "requested_latitude",
    "requested_longitude",
    "returned_latitude",
    "returned_longitude",
    "temperature_7d_mean",
    "relative_humidity_7d_mean",
    "precipitation_7d_sum_mm",
    "precipitation_14d_sum_mm",
    "vapour_pressure_deficit_7d_mean",
    "wind_speed_7d_mean",
    "days_since_rain_ge_1mm",
]


def calculate_percentile_features(df):
    groups = df.groupby(
        ["location_id", "season"],
        observed=True,
        sort=False
    )

    df["heat_percentile"] = (
        groups["temperature_7d_mean"]
        .rank(pct=True, ascending=True) * 100
    )

    df["vpd_percentile"] = (
        groups["vapour_pressure_deficit_7d_mean"]
        .rank(pct=True, ascending=True) * 100
    )

    df["low_humidity_percentile"] = (
        groups["relative_humidity_7d_mean"]
        .rank(pct=True, ascending=False) * 100
    )

    df["low_rainfall_7d_percentile"] = (
        groups["precipitation_7d_sum_mm"]
        .rank(pct=True, ascending=False) * 100
    )

    df["low_rainfall_14d_percentile"] = (
        groups["precipitation_14d_sum_mm"]
        .rank(pct=True, ascending=False) * 100
    )

    df["days_without_rain_percentile"] = (
        groups["days_since_rain_ge_1mm"]
        .rank(pct=True, ascending=True) * 100
    )

    df["wind_percentile"] = (
        groups["wind_speed_7d_mean"]
        .rank(pct=True, ascending=True) * 100
    )

    return df


def calculate_hazard_dimensions(df):
    df["heat_component"] = df["heat_percentile"]

    df["atmospheric_dryness_component"] = df[
        [
            "vpd_percentile",
            "low_humidity_percentile",
        ]
    ].mean(axis=1, skipna=False)

    df["fuel_dryness_component"] = df[
        [
            "low_rainfall_7d_percentile",
            "low_rainfall_14d_percentile",
            "days_without_rain_percentile",
        ]
    ].mean(axis=1, skipna=False)

    df["wind_component"] = df["wind_percentile"]

    components = [
        "heat_component",
        "atmospheric_dryness_component",
        "fuel_dryness_component",
        "wind_component",
    ]

    df["relative_hazard_index"] = (
        df[components].mean(axis=1, skipna=False)
    )

    df["index_status"] = np.where(
        df["relative_hazard_index"].notna(),
        "VALID",
        "INSUFFICIENT_WEATHER_HISTORY"
    )

    return df


def assign_relative_categories(df):
    valid = df["relative_hazard_index"].notna()

    df["relative_hazard_percentile"] = np.nan
    df["relative_hazard_category"] = "NOT_AVAILABLE"

    if not valid.any():
        raise ValueError("No valid hazard-index scores.")

    percentile_rank = (
        df.loc[valid, "relative_hazard_index"]
        .rank(method="average", pct=True)
    )

    percentile_values = percentile_rank * 100

    df.loc[
        valid,
        "relative_hazard_percentile"
    ] = percentile_values.to_numpy()

    # IMPORTANT: percentile_values is on a 0-100 scale.
    bins = [0, 20, 40, 60, 80, 100.000001]

    labels = [
        "LOW_RELATIVE",
        "MODERATE_RELATIVE",
        "ELEVATED_RELATIVE",
        "HIGH_RELATIVE",
        "VERY_HIGH_RELATIVE",
    ]

    categories = pd.cut(
        percentile_values,
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True
    )

    df.loc[
        valid,
        "relative_hazard_category"
    ] = categories.astype(str).to_numpy()

    return df


def main():
    print("=" * 65)
    print("VANDRISHTI AI - RELATIVE FIRE-WEATHER HAZARD INDEX")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("\nLoading historical weather features...")

    df = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    df = df[REQUIRED_COLUMNS].copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df["date"].isna().any():
        raise ValueError("Invalid or missing dates detected.")

    if df["location_id"].isna().any():
        raise ValueError("Missing location IDs detected.")

    if df["season"].isna().any():
        raise ValueError("Missing season labels detected.")

    duplicate_count = int(
        df.duplicated(
            subset=["location_id", "date"]
        ).sum()
    )

    if duplicate_count:
        raise ValueError(
            f"Duplicate location-date pairs: {duplicate_count}"
        )

    print("Input rows:", len(df))
    print("Locations:", df["location_id"].nunique())
    print(
        "Date range:",
        df["date"].min().date(),
        "to",
        df["date"].max().date()
    )

    print("\nCalculating location-season percentiles...")
    df = calculate_percentile_features(df)

    print("Calculating hazard dimensions...")
    df = calculate_hazard_dimensions(df)

    print("Assigning relative categories...")
    df = assign_relative_categories(df)

    df = df.sort_values(
        ["date", "location_id"]
    ).reset_index(drop=True)

    output_columns = [
        "location_id",
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
        "date",
        "season",
        "temperature_7d_mean",
        "relative_humidity_7d_mean",
        "precipitation_7d_sum_mm",
        "precipitation_14d_sum_mm",
        "vapour_pressure_deficit_7d_mean",
        "wind_speed_7d_mean",
        "days_since_rain_ge_1mm",
        "heat_component",
        "atmospheric_dryness_component",
        "fuel_dryness_component",
        "wind_component",
        "relative_hazard_index",
        "relative_hazard_percentile",
        "relative_hazard_category",
        "index_status",
    ]

    output = df[output_columns].copy()

    output.to_csv(
        OUTPUT_FILE,
        index=False,
        float_format="%.4f"
    )

    valid_scores = df[
        "relative_hazard_index"
    ].dropna()

    category_counts = (
        df["relative_hazard_category"]
        .value_counts()
        .to_dict()
    )

    report = {
        "project": "VanDrishti AI",
        "component": "Relative Fire-Weather Hazard Index",
        "version": "1.0.1",
        "input_file": str(INPUT_FILE.relative_to(BASE_DIR)),
        "output_file": str(OUTPUT_FILE.relative_to(BASE_DIR)),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "input_rows": int(len(df)),
        "output_rows": int(len(output)),
        "locations": int(df["location_id"].nunique()),
        "duplicate_location_date_pairs": duplicate_count,
        "valid_index_rows": int(valid_scores.size),
        "unavailable_index_rows": int(
            df["relative_hazard_index"].isna().sum()
        ),
        "category_counts": {
            str(key): int(value)
            for key, value in category_counts.items()
        },
        "index_min": float(valid_scores.min()),
        "index_median": float(valid_scores.median()),
        "index_max": float(valid_scores.max()),
        "missing_input_counts": {
            column: int(df[column].isna().sum())
            for column in NUMERIC_COLUMNS
        },
        "methodology": {
            "normalisation": "Historical percentile ranks by location and season",
            "dimensions": [
                "Heat",
                "Atmospheric dryness",
                "Recent fuel dryness",
                "Wind"
            ],
            "dimension_weights": "Equal",
            "missing_value_policy": "No imputation; incomplete dimensions make the index unavailable",
            "category_method": "Five relative historical percentile groups",
        },
        "limitations": [
            "ERA5 weather is model-derived historical/reanalysis data, not station observations.",
            "The index is a relative environmental screening indicator, not fire probability.",
            "Categories are not validated operational fire-danger classes.",
            "Historical percentiles use the full available dataset, including later dates.",
            "This output is retrospective, not an operational next-day forecast.",
            "No independent ground-truth fire labels were used to calibrate the index.",
            "Weather sampling locations do not represent fine-scale 5 km weather measurements."
        ],
        "validation": {
            "duplicate_check_passed": duplicate_count == 0,
            "all_output_rows_preserved": len(output) == len(df),
            "valid_scores_within_0_100": bool(
                valid_scores.between(0, 100).all()
            ),
            "missing_scores_not_filled": bool(
                output.loc[
                    output["index_status"] != "VALID",
                    "relative_hazard_index"
                ].isna().all()
            ),
            "all_five_categories_present": len(category_counts) == 6,
        },
    }

    report["validation"]["all_checks_passed"] = all(
        report["validation"].values()
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("HAZARD INDEX BUILD COMPLETE")
    print("=" * 65)

    print("Output rows:", len(output))
    print("Valid index rows:", len(valid_scores))
    print(
        "Unavailable rows:",
        report["unavailable_index_rows"]
    )

    print("\nRelative category counts:")
    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print("\nValidation:")
    print(
        "All checks passed:",
        report["validation"]["all_checks_passed"]
    )

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
