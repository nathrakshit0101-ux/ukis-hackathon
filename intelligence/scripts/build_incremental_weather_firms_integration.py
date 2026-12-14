
"""
VANDRISHTI AI
EXTENDED FIRMS + ERA5 + FIXED-BASELINE WEATHER INDEX INTEGRATION

Purpose:
    1. Aggregate FIRMS thermal observations by 5 km grid and date.
    2. Assign the nearest requested ERA5 weather sampling location.
    3. Join extended ERA5 weather features by location and date.
    4. Join the frozen-baseline weather index by location and date.
    5. Attach existing historical FIRMS grid context.
    6. Preserve all provenance and unavailable values.
    7. Save separate, versioned outputs without overwriting originals.

Interpretation:
    FIRMS records are satellite thermal detections, not verified fires.
    ERA5 is reanalysis/model-derived weather, not station observation.
    The weather index is relative environmental screening, not
    fire probability, a forecast, or a grid-level fire-risk prediction.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import os

import numpy as np
import pandas as pd
from pyproj import Transformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

FIRMS_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

WEATHER_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-29_incremental.csv"
)

INDEX_FILE = (
    BASE_DIR / "data" / "processed"
    / "fire_weather_fixed_baseline_index_2023-03-01_2026-11-29_incremental.csv"
)

HISTORICAL_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_fire_intelligence.csv"
)

OUTPUT_CSV = (
    BASE_DIR / "data" / "processed"
    / "firms_era5_fixed_baseline_weather_associated_detection_days_2023-03-01_2026-11-29.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "firms_era5_fixed_baseline_integration_validation.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

START_DATE = "2023-03-01"
END_DATE = "2026-11-29"

GRID_SIZE_M = 5000

EXPECTED_WEATHER_LOCATIONS = 78

WEATHER_VARIABLES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
    "precipitation_7d_sum_mm",
    "precipitation_14d_sum_mm",
    "temperature_7d_mean",
    "relative_humidity_7d_mean",
    "vapour_pressure_deficit_7d_mean",
    "wind_speed_7d_mean",
    "days_since_rain_ge_1mm",
    "rainfall_day_ge_1mm",
]

INDEX_VARIABLES = [
    "season",
    "heat_component",
    "atmospheric_dryness_component",
    "fuel_dryness_component",
    "wind_component",
    "relative_hazard_index",
    "index_status",
    "baseline_composite_percentile",
    "relative_hazard_category",
    "baseline_period",
    "scoring_method",
    "period_role",
]

HISTORICAL_CONTEXT_COLUMNS = [
    "sp_total_observations",
    "nrt_total_observations",
    "sp_detected_month_count",
    "nrt_detected_month_count",
    "historical_sp_detection",
    "recent_nrt_detection",
    "sp_nrt_spatial_overlap",
    "evidence_category",
    "interpretation",
    "evidence_interpretation",
]


# ============================================================
# HELPERS
# ============================================================

def require_columns(df, columns, filename):
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )


def atomic_csv_write(dataframe, output_path):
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


def atomic_json_write(data, output_path):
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

def load_inputs():

    input_files = [
        FIRMS_FILE,
        WEATHER_FILE,
        INDEX_FILE,
        HISTORICAL_FILE,
    ]

    for path in input_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    firms = pd.read_csv(
        FIRMS_FILE,
        low_memory=False,
    )

    weather = pd.read_csv(WEATHER_FILE)
    index = pd.read_csv(INDEX_FILE)
    historical = pd.read_csv(HISTORICAL_FILE)

    require_columns(
        firms,
        [
            "latitude",
            "longitude",
            "acq_date",
            "frp",
            "confidence_label",
            "is_night",
            "data_source",
        ],
        FIRMS_FILE.name,
    )

    require_columns(
        weather,
        [
            "location_id",
            "requested_latitude",
            "requested_longitude",
            "returned_latitude",
            "returned_longitude",
            "elevation_m",
            "date",
            "weather_model",
            "data_source",
            *WEATHER_VARIABLES,
        ],
        WEATHER_FILE.name,
    )

    require_columns(
        index,
        [
            "date",
            "location_id",
            *INDEX_VARIABLES,
        ],
        INDEX_FILE.name,
    )

    require_columns(
        historical,
        [
            "grid_id",
            "sp_total_observations",
            "nrt_total_observations",
            "evidence_category",
            "interpretation",
        ],
        HISTORICAL_FILE.name,
    )

    return firms, weather, index, historical


# ============================================================
# FIRMS PREPARATION
# ============================================================

def prepare_firms(firms):

    firms = firms.copy()

    firms["acq_date"] = pd.to_datetime(
        firms["acq_date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    for column in [
        "latitude",
        "longitude",
        "frp",
        "is_night",
    ]:
        firms[column] = pd.to_numeric(
            firms[column],
            errors="coerce",
        )

    firms = firms.dropna(
        subset=[
            "latitude",
            "longitude",
            "acq_date",
        ]
    )

    firms = firms[
        firms["acq_date"].between(
            START_DATE,
            END_DATE,
        )
    ].copy()

    if firms.empty:
        raise ValueError(
            "No FIRMS observations in the extended weather period."
        )

    if not firms["latitude"].between(-90, 90).all():
        raise ValueError("Invalid FIRMS latitude values.")

    if not firms["longitude"].between(-180, 180).all():
        raise ValueError("Invalid FIRMS longitude values.")

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32644",
        always_xy=True,
    )

    x_m, y_m = transformer.transform(
        firms["longitude"].to_numpy(),
        firms["latitude"].to_numpy(),
    )

    firms["grid_x"] = np.floor(
        np.asarray(x_m) / GRID_SIZE_M
    ).astype(int)

    firms["grid_y"] = np.floor(
        np.asarray(y_m) / GRID_SIZE_M
    ).astype(int)

    firms["grid_id"] = (
        firms["grid_x"].astype(str)
        + "_"
        + firms["grid_y"].astype(str)
    )

    firms["frp"] = firms["frp"].clip(lower=0)
    firms["is_night"] = firms["is_night"].fillna(0)

    return firms


# ============================================================
# WEATHER PREPARATION
# ============================================================

def prepare_weather(weather):

    weather = weather.copy()

    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    weather["location_id"] = (
        weather["location_id"].astype(str)
    )

    numeric_columns = [
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
        "elevation_m",
        *WEATHER_VARIABLES,
    ]

    for column in numeric_columns:
        weather[column] = pd.to_numeric(
            weather[column],
            errors="coerce",
        )

    weather = weather.dropna(
        subset=[
            "location_id",
            "date",
            "requested_latitude",
            "requested_longitude",
            "returned_latitude",
            "returned_longitude",
        ]
    )

    weather = weather[
        weather["date"].between(
            START_DATE,
            END_DATE,
        )
    ].copy()

    if weather.empty:
        raise ValueError("No weather records in requested date range.")

    if weather.duplicated(
        ["location_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate weather location/date records found."
        )

    position_counts = (
        weather.groupby("location_id")[
            [
                "requested_latitude",
                "requested_longitude",
            ]
        ]
        .nunique()
    )

    if (position_counts > 1).any().any():
        raise ValueError(
            "A weather location has inconsistent requested coordinates."
        )

    location_count = weather["location_id"].nunique()

    if location_count != EXPECTED_WEATHER_LOCATIONS:
        raise ValueError(
            f"Expected {EXPECTED_WEATHER_LOCATIONS} weather locations; "
            f"found {location_count}."
        )

    if weather["date"].min() != START_DATE:
        raise ValueError(
            "Weather data does not start on the expected date."
        )

    if weather["date"].max() != END_DATE:
        raise ValueError(
            "Weather data does not reach the expected endpoint."
        )

    return weather


# ============================================================
# FIXED-BASELINE INDEX PREPARATION
# ============================================================

def prepare_index(index):

    index = index.copy()

    index["date"] = pd.to_datetime(
        index["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    index["location_id"] = (
        index["location_id"].astype(str)
    )

    index = index[
        index["date"].between(
            START_DATE,
            END_DATE,
        )
    ].copy()

    if index.empty:
        raise ValueError("No fixed-baseline index records found.")

    if index.duplicated(
        ["location_id", "date"]
    ).any():
        raise ValueError(
            "Duplicate fixed-baseline index location/date records."
        )

    if index["location_id"].nunique() != EXPECTED_WEATHER_LOCATIONS:
        raise ValueError(
            "Fixed-baseline index does not contain all 78 locations."
        )

    if index["date"].min() != START_DATE:
        raise ValueError("Index start date does not match weather data.")

    if index["date"].max() != END_DATE:
        raise ValueError("Index endpoint does not match weather data.")

    return index


# ============================================================
# FIRMS GRID-DAY AGGREGATION
# ============================================================

def aggregate_detection_days(firms):

    rows = []

    grouped = firms.groupby(
        [
            "grid_id",
            "grid_x",
            "grid_y",
            "acq_date",
        ],
        sort=True,
    )

    for (grid_id, grid_x, grid_y, date), group in grouped:

        confidence = (
            group["confidence_label"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.title()
        )

        rows.append({
            "grid_id": grid_id,
            "grid_x": int(grid_x),
            "grid_y": int(grid_y),
            "date": date,

            "firms_detection_observation_count": int(len(group)),
            "firms_mean_frp_mw": group["frp"].mean(),
            "firms_median_frp_mw": group["frp"].median(),
            "firms_max_frp_mw": group["frp"].max(),

            "firms_night_observation_count": int(
                group["is_night"].sum()
            ),

            "firms_high_confidence_count": int(
                (confidence == "High").sum()
            ),

            "firms_nominal_confidence_count": int(
                (confidence == "Nominal").sum()
            ),

            "firms_low_confidence_count": int(
                (confidence == "Low").sum()
            ),

            "firms_unknown_confidence_count": int(
                (confidence == "Unknown").sum()
            ),

            "firms_data_sources": ";".join(
                sorted(
                    group["data_source"]
                    .dropna()
                    .astype(str)
                    .unique()
                )
            ),

            "detection_interpretation": (
                "Satellite thermal detection evidence only; "
                "not a verified fire incident."
            ),
        })

    result = pd.DataFrame(rows)

    transformer = Transformer.from_crs(
        "EPSG:32644",
        "EPSG:4326",
        always_xy=True,
    )

    center_x = (
        result["grid_x"].to_numpy() * GRID_SIZE_M
        + GRID_SIZE_M / 2
    )

    center_y = (
        result["grid_y"].to_numpy() * GRID_SIZE_M
        + GRID_SIZE_M / 2
    )

    longitude, latitude = transformer.transform(
        center_x,
        center_y,
    )

    result["grid_center_x_m"] = center_x
    result["grid_center_y_m"] = center_y
    result["grid_center_longitude"] = longitude
    result["grid_center_latitude"] = latitude
    result["grid_size_m"] = GRID_SIZE_M
    result["grid_crs"] = "EPSG:32644"
    result["coordinate_crs"] = "EPSG:4326"

    return result


# ============================================================
# NEAREST WEATHER LOCATION ASSIGNMENT
# ============================================================

def assign_nearest_weather_location(detection_days, weather):

    locations = (
        weather[
            [
                "location_id",
                "requested_latitude",
                "requested_longitude",
                "returned_latitude",
                "returned_longitude",
                "elevation_m",
            ]
        ]
        .drop_duplicates(subset=["location_id"])
        .reset_index(drop=True)
    )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32644",
        always_xy=True,
    )

    wx, wy = transformer.transform(
        locations["requested_longitude"].to_numpy(),
        locations["requested_latitude"].to_numpy(),
    )

    gx, gy = transformer.transform(
        detection_days["grid_center_longitude"].to_numpy(),
        detection_days["grid_center_latitude"].to_numpy(),
    )

    weather_xy = np.column_stack([wx, wy])
    grid_xy = np.column_stack([gx, gy])

    differences = (
        grid_xy[:, None, :] - weather_xy[None, :, :]
    )

    distances = np.sqrt(
        np.sum(differences ** 2, axis=2)
    )

    nearest_indices = np.argmin(
        distances,
        axis=1,
    )

    assigned = detection_days.copy().reset_index(drop=True)

    nearest_locations = locations.iloc[
        nearest_indices
    ].reset_index(drop=True)

    assigned["weather_location_id"] = (
        nearest_locations["location_id"]
    )

    assigned["weather_requested_latitude"] = (
        nearest_locations["requested_latitude"]
    )

    assigned["weather_requested_longitude"] = (
        nearest_locations["requested_longitude"]
    )

    assigned["weather_returned_latitude"] = (
        nearest_locations["returned_latitude"]
    )

    assigned["weather_returned_longitude"] = (
        nearest_locations["returned_longitude"]
    )

    assigned["weather_elevation_m"] = (
        nearest_locations["elevation_m"]
    )

    assigned["nearest_weather_sampling_point_distance_km"] = (
        distances[
            np.arange(len(assigned)),
            nearest_indices,
        ] / 1000
    )

    assigned = assigned.merge(
        weather,
        left_on=["weather_location_id", "date"],
        right_on=["location_id", "date"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_weather"),
    )

    assigned = assigned.drop(
        columns=["location_id"],
        errors="ignore",
    )

    return assigned


# ============================================================
# FIXED-BASELINE INDEX JOIN
# ============================================================

def attach_fixed_baseline_index(result, index):

    index_columns = [
        "location_id",
        "date",
        *INDEX_VARIABLES,
    ]

    index_for_join = index[index_columns].copy()

    index_for_join = index_for_join.rename(
        columns={
            "location_id": "weather_index_location_id",
        }
    )

    result = result.merge(
        index_for_join,
        left_on=[
            "weather_location_id",
            "date",
        ],
        right_on=[
            "weather_index_location_id",
            "date",
        ],
        how="left",
        validate="many_to_one",
    )

    result = result.drop(
        columns=["weather_index_location_id"],
        errors="ignore",
    )

    result["weather_index_interpretation"] = (
        "Relative environmental screening at the assigned weather "
        "sampling location; not fire probability or grid-level prediction."
    )

    return result


# ============================================================
# HISTORICAL FIRMS GRID CONTEXT
# ============================================================

def attach_historical_context(result, historical):

    historical = historical.copy()

    historical["grid_id"] = (
        historical["grid_id"].astype(str)
    )

    if historical["grid_id"].duplicated().any():
        raise ValueError(
            "Historical intelligence file has duplicate grid IDs."
        )

    available_columns = [
        column
        for column in HISTORICAL_CONTEXT_COLUMNS
        if column in historical.columns
    ]

    context = historical[
        [
            "grid_id",
            *available_columns,
        ]
    ].copy()

    return result.merge(
        context,
        on="grid_id",
        how="left",
        validate="many_to_one",
    )


# ============================================================
# VALIDATION AND REPORT
# ============================================================

def validate_and_save(
    result,
    firms,
    weather,
    index,
    historical,
):

    checks = {}

    checks["output_grid_day_records"] = int(len(result))

    checks["unique_grid_days"] = int(
        result[["grid_id", "date"]]
        .drop_duplicates()
        .shape[0]
    )

    checks["duplicate_grid_days"] = int(
        result.duplicated(
            ["grid_id", "date"]
        ).sum()
    )

    checks["missing_weather_location"] = int(
        result["weather_location_id"].isna().sum()
    )

    checks["missing_weather_model"] = int(
        result["weather_model"].isna().sum()
    )

    checks["missing_daily_temperature"] = int(
        result["temperature_2m_mean"].isna().sum()
    )

    checks["missing_fixed_baseline_index_record"] = int(
        result["index_status"].isna().sum()
    )

    checks["unavailable_fixed_baseline_index"] = int(
        (result["index_status"] == "NOT_AVAILABLE").sum()
    )

    checks["missing_relative_hazard_index"] = int(
        result["relative_hazard_index"].isna().sum()
    )

    checks["missing_rolling_7d_precipitation"] = int(
        result["precipitation_7d_sum_mm"].isna().sum()
    )

    checks["missing_rolling_14d_precipitation"] = int(
        result["precipitation_14d_sum_mm"].isna().sum()
    )

    checks["input_firms_observations"] = int(len(firms))

    checks["aggregated_firms_observations"] = int(
        result["firms_detection_observation_count"].sum()
    )

    checks["weather_records"] = int(len(weather))

    checks["weather_sampling_locations"] = int(
        weather["location_id"].nunique()
    )

    checks["index_records"] = int(len(index))

    checks["index_locations"] = int(
        index["location_id"].nunique()
    )

    checks["historical_grid_cells"] = int(
        historical["grid_id"].nunique()
    )

    checks["maximum_weather_assignment_distance_km"] = float(
        result[
            "nearest_weather_sampling_point_distance_km"
        ].max()
    )

    checks["date_min"] = str(result["date"].min())
    checks["date_max"] = str(result["date"].max())

    confidence_total = result[
        [
            "firms_high_confidence_count",
            "firms_nominal_confidence_count",
            "firms_low_confidence_count",
            "firms_unknown_confidence_count",
        ]
    ].sum().sum()

    checks["confidence_observation_total"] = int(
        confidence_total
    )

    failures = []

    if checks["duplicate_grid_days"] != 0:
        failures.append("Duplicate grid/date records.")

    if checks["missing_weather_location"] != 0:
        failures.append("Missing assigned weather location.")

    if checks["missing_weather_model"] != 0:
        failures.append("Missing matching weather date.")

    if checks["missing_daily_temperature"] != 0:
        failures.append("Missing daily temperature.")

    if checks["missing_fixed_baseline_index_record"] != 0:
        failures.append("Missing fixed-baseline index join.")

    if checks["aggregated_firms_observations"] != checks[
        "input_firms_observations"
    ]:
        failures.append(
            "Aggregated detection count does not match FIRMS input."
        )

    if checks["weather_sampling_locations"] != EXPECTED_WEATHER_LOCATIONS:
        failures.append("Unexpected weather sampling location count.")

    if checks["index_locations"] != EXPECTED_WEATHER_LOCATIONS:
        failures.append("Unexpected fixed-baseline index location count.")

    if failures:
        raise ValueError(
            "Integration validation failed:\n- "
            + "\n- ".join(failures)
        )

    # Category counts are useful for reporting, but are not
    # interpreted as fire incidents or calibrated danger levels.
    category_counts = {
        str(key): int(value)
        for key, value in (
            result["relative_hazard_category"]
            .fillna("NOT_AVAILABLE")
            .value_counts()
            .items()
        )
    }

    report = {
        "dataset": (
            "VanDrishti AI FIRMS and ERA5 fixed-baseline "
            "weather-associated detection days"
        ),
        "version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "date_start": START_DATE,
        "date_end": END_DATE,
        "input_files": {
            "firms": str(FIRMS_FILE),
            "weather_features": str(WEATHER_FILE),
            "fixed_baseline_index": str(INDEX_FILE),
            "historical_grid_context": str(HISTORICAL_FILE),
        },
        "output_file": str(OUTPUT_CSV),
        "records": int(len(result)),
        "category_counts": category_counts,
        "index_status_counts": {
            str(key): int(value)
            for key, value in (
                result["index_status"]
                .fillna("MISSING")
                .value_counts()
                .items()
            )
        },
        "validation": checks,
        "all_required_checks_passed": True,
        "integration_method": [
            "FIRMS observations aggregated by 5 km grid and acquisition date.",
            "Nearest requested ERA5 weather sampling point assigned to each grid centre.",
            "Weather joined by assigned location identity and calendar date.",
            "Fixed-baseline index joined by the same location identity and calendar date.",
            "Historical FIRMS grid context joined by grid_id.",
            "Returned coordinates and elevation retained as weather provenance.",
            "No averaging of records sharing returned ERA5 coordinates.",
            "Only grid-days with actual FIRMS detections are included.",
            "Unavailable index values and rolling-window values are preserved.",
        ],
        "limitations": [
            "FIRMS records are satellite thermal detections, not verified fires.",
            "The output includes only grid-days with FIRMS detections.",
            "Nearest sampling-point assignment is a spatial approximation.",
            "ERA5-derived weather is not 5 km-resolution weather.",
            "Weather values belong to the assigned sampling location, not directly to the FIRMS grid cell.",
            "The fixed-baseline index is relative environmental screening, not calibrated fire probability.",
            "The index is not a forecast and does not establish causation.",
            "Historical grid context is observational context, not incident verification.",
            "Missing rolling-window values are not imputed.",
        ],
    }

    atomic_csv_write(result, OUTPUT_CSV)
    atomic_json_write(report, REPORT_FILE)

    print("\n" + "=" * 68)
    print("VANDRISHTI AI - EXTENDED FIRMS / ERA5 INTEGRATION")
    print("=" * 68)

    print("Output grid-day records:", len(result))
    print("FIRMS input observations:", len(firms))
    print("Aggregated FIRMS observations:", checks[
        "aggregated_firms_observations"
    ])
    print("Weather records:", len(weather))
    print("Index records:", len(index))
    print("Weather locations:", checks["weather_sampling_locations"])
    print("Date range:", checks["date_min"], "to", checks["date_max"])

    print("\nIndex status counts:")
    for status, count in report["index_status_counts"].items():
        print(f"{status}: {count}")

    print("\nRelative weather category counts:")
    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print("\nValidation checks:")
    for name, value in checks.items():
        print(f"{name}: {value}")

    print("\nSaved files:")
    print("CSV:", OUTPUT_CSV)
    print("Report:", REPORT_FILE)
    print("\nOverall: PASS")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 68)
    print("VANDRISHTI AI - EXTENDED FIRMS / ERA5 / INDEX INTEGRATION")
    print("=" * 68)

    if OUTPUT_CSV.exists():
        raise FileExistsError(
            "Refusing to overwrite existing incremental integration:\n"
            f"{OUTPUT_CSV}"
        )

    firms, weather, index, historical = load_inputs()

    print("Loaded FIRMS records:", f"{len(firms):,}")
    print("Loaded weather records:", f"{len(weather):,}")
    print("Loaded index records:", f"{len(index):,}")
    print("Historical grid records:", f"{len(historical):,}")

    firms_period = prepare_firms(firms)
    weather_period = prepare_weather(weather)
    index_period = prepare_index(index)

    print(
        "FIRMS observations in shared period:",
        f"{len(firms_period):,}",
    )

    print(
        "Weather sampling locations:",
        weather_period["location_id"].nunique(),
    )

    print(
        "Index sampling locations:",
        index_period["location_id"].nunique(),
    )

    print(
        "Distinct returned coordinate pairs:",
        weather_period[
            ["returned_latitude", "returned_longitude"]
        ].drop_duplicates().shape[0],
    )

    detection_days = aggregate_detection_days(firms_period)

    print(
        "FIRMS detection grid-days:",
        f"{len(detection_days):,}",
    )

    result = assign_nearest_weather_location(
        detection_days,
        weather_period,
    )

    result = attach_fixed_baseline_index(
        result,
        index_period,
    )

    result = attach_historical_context(
        result,
        historical,
    )

    result["dataset_type"] = (
        "FIRMS thermal detection day with ERA5 weather "
        "and fixed-baseline environmental screening context"
    )

    result["weather_assignment_method"] = (
        "Nearest requested weather sampling point to grid centre"
    )

    result["weather_spatial_resolution_note"] = (
        "ERA5 model data with location-specific returned values; "
        "not 5 km weather observations"
    )

    result["prediction_status"] = (
        "No fire-risk prediction generated"
    )

    validate_and_save(
        result,
        firms_period,
        weather_period,
        index_period,
        historical,
    )


if __name__ == "__main__":
    main()
