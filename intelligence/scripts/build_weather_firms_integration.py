
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyproj import Transformer


# ============================================================
# VANDRISHTI AI
# FIRMS + ERA5 weather-associated detection integration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

FIRMS_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

WEATHER_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features.csv"
)

HISTORICAL_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_fire_intelligence.csv"
)

OUTPUT_CSV = (
    BASE_DIR / "data" / "processed"
    / "firms_era5_weather_associated_detection_days.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "firms_era5_integration_validation.txt"
)

START_DATE = "2026-10-01"
END_DATE = "2026-11-25"

GRID_SIZE_M = 5000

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


def require_columns(df, columns, filename):
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )


def load_inputs():
    for path in [FIRMS_FILE, WEATHER_FILE, HISTORICAL_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    # Avoid mixed-type warning in the original FIRMS version column.
    firms = pd.read_csv(FIRMS_FILE, low_memory=False)
    weather = pd.read_csv(WEATHER_FILE)
    historical = pd.read_csv(HISTORICAL_FILE)

    require_columns(
        firms,
        [
            "latitude", "longitude", "acq_date",
            "frp", "confidence_label", "is_night",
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

    return firms, weather, historical


def prepare_firms(firms):
    firms = firms.copy()

    firms["acq_date"] = pd.to_datetime(
        firms["acq_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    for column in [
        "latitude", "longitude", "frp", "is_night"
    ]:
        firms[column] = pd.to_numeric(
            firms[column], errors="coerce"
        )

    firms = firms.dropna(
        subset=["latitude", "longitude", "acq_date"]
    )

    firms = firms[
        firms["acq_date"].between(START_DATE, END_DATE)
    ].copy()

    if firms.empty:
        raise ValueError(
            "No FIRMS observations in the weather date range."
        )

    if not firms["latitude"].between(-90, 90).all():
        raise ValueError("Invalid FIRMS latitude values.")

    if not firms["longitude"].between(-180, 180).all():
        raise ValueError("Invalid FIRMS longitude values.")

    # Match the original FIRMS grid definition:
    # EPSG:32644, 5 km cells, floor(x / 5000), floor(y / 5000).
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


def aggregate_detection_days(firms):
    rows = []

    grouped = firms.groupby(
        ["grid_id", "grid_x", "grid_y", "acq_date"],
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

            "firms_detection_observation_count": len(group),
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
                sorted(group["data_source"].dropna().unique())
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
        center_x, center_y
    )

    result["grid_center_x_m"] = center_x
    result["grid_center_y_m"] = center_y
    result["grid_center_longitude"] = longitude
    result["grid_center_latitude"] = latitude
    result["grid_size_m"] = GRID_SIZE_M
    result["grid_crs"] = "EPSG:32644"
    result["coordinate_crs"] = "EPSG:4326"

    return result


def prepare_weather(weather):
    weather = weather.copy()

    weather["date"] = pd.to_datetime(
        weather["date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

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
            weather[column], errors="coerce"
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
        weather["date"].between(START_DATE, END_DATE)
    ].copy()

    if weather.empty:
        raise ValueError("No weather records in requested date range.")

    # Preserve each requested sampling location.
    # Do NOT collapse by returned ERA5 coordinates:
    # elevation-adjusted values may differ at the same returned point.
    duplicate_mask = weather.duplicated(
        ["location_id", "date"],
        keep=False,
    )

    if duplicate_mask.any():
        examples = weather.loc[
            duplicate_mask,
            ["location_id", "date"],
        ].head(10)

        raise ValueError(
            "Duplicate weather location/date records found:\n"
            + examples.to_string(index=False)
        )

    # Verify that each location has one consistent requested position.
    position_counts = (
        weather.groupby("location_id")[
            ["requested_latitude", "requested_longitude"]
        ]
        .nunique()
    )

    if (position_counts > 1).any().any():
        raise ValueError(
            "A weather location_id has inconsistent requested coordinates."
        )

    return weather


def assign_nearest_weather_location(detection_days, weather):
    # One spatial point per requested sampling location.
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

    # Euclidean distance in metres.
    differences = (
        grid_xy[:, None, :] - weather_xy[None, :, :]
    )

    distances = np.sqrt(
        np.sum(differences ** 2, axis=2)
    )

    nearest_indices = np.argmin(distances, axis=1)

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

    # Join by the actual sampling-point identity and date.
    # This preserves location/elevation-specific weather values.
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


def attach_historical_context(result, historical):
    historical = historical.copy()

    historical["grid_id"] = (
        historical["grid_id"].astype(str)
    )

    if historical["grid_id"].duplicated().any():
        raise ValueError(
            "Historical intelligence file has duplicate grid IDs."
        )

    context_columns = [
        "grid_id",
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

    available = [
        column for column in context_columns
        if column in historical.columns
    ]

    return result.merge(
        historical[available],
        on="grid_id",
        how="left",
        validate="many_to_one",
    )


def validate_and_save(result, firms, weather, historical):
    checks = {}

    checks["output_grid_day_records"] = len(result)

    checks["unique_grid_days"] = (
        result[["grid_id", "date"]]
        .drop_duplicates()
        .shape[0]
    )

    checks["duplicate_grid_days"] = int(
        result.duplicated(["grid_id", "date"]).sum()
    )

    checks["missing_weather_location"] = int(
        result["weather_location_id"].isna().sum()
    )

    checks["missing_weather_model"] = int(
        result["weather_model"].isna().sum()
    )

    checks["missing_temperature"] = int(
        result["temperature_2m_mean"].isna().sum()
    )

    checks["missing_rolling_7d_precipitation"] = int(
        result["precipitation_7d_sum_mm"].isna().sum()
    )

    checks["missing_rolling_14d_precipitation"] = int(
        result["precipitation_14d_sum_mm"].isna().sum()
    )

    checks["input_firms_observations"] = len(firms)

    checks["aggregated_firms_observations"] = int(
        result["firms_detection_observation_count"].sum()
    )

    checks["weather_records"] = len(weather)

    checks["unique_weather_sampling_locations"] = (
        weather["location_id"].nunique()
    )

    checks["unique_returned_coordinate_pairs"] = (
        weather[
            ["returned_latitude", "returned_longitude"]
        ].drop_duplicates().shape[0]
    )

    checks["historical_grid_cells"] = (
        historical["grid_id"].nunique()
    )

    checks["maximum_weather_assignment_distance_km"] = float(
        result[
            "nearest_weather_sampling_point_distance_km"
        ].max()
    )

    checks["date_min"] = result["date"].min()
    checks["date_max"] = result["date"].max()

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

    if checks["missing_temperature"] != 0:
        failures.append("Missing daily temperature.")

    if (
        checks["aggregated_firms_observations"]
        != checks["input_firms_observations"]
    ):
        failures.append(
            "Aggregated detection count does not match FIRMS input."
        )

    if failures:
        raise ValueError(
            "Validation failed:\n- " + "\n- ".join(failures)
        )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_CSV, index=False)

    report = [
        "=" * 68,
        "VANDRISHTI AI - FIRMS / ERA5 INTEGRATION VALIDATION",
        "=" * 68,
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "INPUT FILES",
        str(FIRMS_FILE),
        str(WEATHER_FILE),
        str(HISTORICAL_FILE),
        "",
        "OUTPUT FILE",
        str(OUTPUT_CSV),
        "",
        "INTEGRATION METHOD",
        "FIRMS observations aggregated by 5 km grid and acquisition date.",
        "Nearest requested weather sampling point assigned to each grid centre.",
        "Weather joined by location_id and calendar date.",
        "Returned coordinates and elevation retained as provenance.",
        "No averaging of records sharing returned coordinates.",
        "Only grid-days with actual FIRMS detections are included.",
        "",
        "VALIDATION RESULTS",
    ]

    for key, value in checks.items():
        report.append(f"{key}: {value}")

    report.extend([
        "",
        "INTERPRETATION AND LIMITATIONS",
        "FIRMS records are satellite thermal detections, not verified fires.",
        "Nearest sampling-point assignment is a spatial approximation.",
        "ERA5-derived weather is not 5 km-resolution weather.",
        "Open-Meteo returned coordinates do not uniquely identify",
        "all elevation-adjusted sampling-point values.",
        "This dataset is not a trained model or fire-risk prediction.",
        "No model accuracy or predictive performance is claimed.",
        "Missing rolling-window values are preserved.",
        "",
        "STATUS: ALL REQUIRED VALIDATION CHECKS PASSED",
    ])

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n".join(report))


def main():
    print("=" * 68)
    print("VANDRISHTI AI - WEATHER / FIRMS INTEGRATION")
    print("=" * 68)

    firms, weather, historical = load_inputs()

    print(f"Loaded FIRMS records: {len(firms):,}")
    print(f"Loaded weather records: {len(weather):,}")
    print(f"Historical grid records: {len(historical):,}")

    firms_period = prepare_firms(firms)
    weather_period = prepare_weather(weather)

    print(
        "FIRMS observations in weather period: "
        f"{len(firms_period):,}"
    )

    print(
        "Weather sampling locations: "
        f"{weather_period['location_id'].nunique():,}"
    )

    print(
        "Distinct returned coordinate pairs: "
        f"{weather_period[['returned_latitude', 'returned_longitude']].drop_duplicates().shape[0]:,}"
    )

    detection_days = aggregate_detection_days(firms_period)

    print(
        f"FIRMS detection grid-days: {len(detection_days):,}"
    )

    result = assign_nearest_weather_location(
        detection_days,
        weather_period,
    )

    result = attach_historical_context(
        result,
        historical,
    )

    result["dataset_type"] = (
        "FIRMS thermal detection day with ERA5 weather context"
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
        historical,
    )


if __name__ == "__main__":
    main()
