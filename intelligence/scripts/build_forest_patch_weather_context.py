
"""
VANDRISHTI AI
FOREST PATCH - ERA5 WEATHER CONTEXT INTEGRATION

Purpose:
    Associate patch-grid intersections with available ERA5 weather
    records for FIRMS detection days.

Important:
    This is historical weather context, not a fire-risk prediction.
    Weather values are model estimates assigned to grid centres using
    the nearest requested weather sampling point.
    The output does not represent continuous weather coverage.
"""

from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PATCH_GRID_FILE = (
    BASE_DIR
    / "data/processed/integrated_intelligence/"
    / "forest_patch_historical_grid_associations.csv"
)

WEATHER_FILE = (
    BASE_DIR
    / "data/processed/"
    / "firms_era5_weather_associated_detection_days.csv"
)

PATCH_BASE_FILE = (
    BASE_DIR
    / "data/processed/integrated_intelligence/"
    / "recent_patch_forest_observation_summary.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/integrated_intelligence"
)

REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ASSOCIATION_OUTPUT = (
    OUTPUT_DIR
    / "forest_patch_weather_detection_day_associations.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "forest_patch_weather_context_summary.csv"
)

REPORT_OUTPUT = (
    REPORT_DIR
    / "forest_patch_weather_context_validation.txt"
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

PATCH_GRID_REQUIRED = [
    "tile",
    "patch_id",
    "screening_category",
    "patch_area_hectares",
    "grid_id",
    "overlap_area_hectares",
    "overlap_fraction_of_patch",
]

WEATHER_REQUIRED = [
    "grid_id",
    "date",
    "firms_detection_observation_count",
    "firms_mean_frp_mw",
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
    "nearest_weather_sampling_point_distance_km",
    "weather_model",
    "weather_assignment_method",
    "weather_spatial_resolution_note",
    "firms_data_sources",
]

PATCH_BASE_REQUIRED = [
    "tile",
    "patch_id",
]


# ============================================================
# LOAD AND VALIDATE INPUTS
# ============================================================

def load_inputs():

    print("Loading input datasets...", flush=True)

    patch_grid = pd.read_csv(PATCH_GRID_FILE)
    weather = pd.read_csv(WEATHER_FILE)
    patch_base = pd.read_csv(PATCH_BASE_FILE)

    for column in PATCH_GRID_REQUIRED:
        if column not in patch_grid.columns:
            raise RuntimeError(
                f"Missing patch-grid column: {column}"
            )

    for column in WEATHER_REQUIRED:
        if column not in weather.columns:
            raise RuntimeError(
                f"Missing weather column: {column}"
            )

    for column in PATCH_BASE_REQUIRED:
        if column not in patch_base.columns:
            raise RuntimeError(
                f"Missing patch-base column: {column}"
            )

    patch_grid["tile"] = patch_grid["tile"].astype(str)
    patch_grid["patch_id"] = (
        patch_grid["patch_id"].astype(str)
    )
    patch_grid["grid_id"] = (
        patch_grid["grid_id"].astype(str)
    )

    weather["grid_id"] = weather["grid_id"].astype(str)
    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="coerce"
    )

    patch_base["tile"] = patch_base["tile"].astype(str)
    patch_base["patch_id"] = (
        patch_base["patch_id"].astype(str)
    )

    if weather["date"].isna().any():
        raise RuntimeError(
            "Weather dataset contains invalid dates."
        )

    print("Patch-grid rows:", len(patch_grid))
    print("Weather grid-day rows:", len(weather))
    print("Patch-base rows:", len(patch_base))

    return patch_grid, weather, patch_base


# ============================================================
# BUILD PATCH-GRID-WEATHER ASSOCIATIONS
# ============================================================

def build_associations(patch_grid, weather):

    print(
        "\nChecking input uniqueness...",
        flush=True
    )

    if patch_grid.duplicated(
        ["tile", "patch_id", "grid_id"]
    ).any():
        raise RuntimeError(
            "Duplicate patch-grid association keys found."
        )

    if weather.duplicated(
        ["grid_id", "date"]
    ).any():
        raise RuntimeError(
            "Duplicate weather grid-date records found."
        )

    print(
        "Patch-grid associations are unique.",
        flush=True
    )

    print(
        "Weather grid-date records are unique.",
        flush=True
    )

    # Prefix weather fields so that their meanings remain
    # distinct from historical grid-level FIRMS fields.

    weather_columns = [
        column
        for column in WEATHER_REQUIRED
        if column != "grid_id"
    ]

    weather_selected = weather[
        ["grid_id"] + weather_columns
    ].copy()

    weather_selected = weather_selected.rename(
        columns={
            column: f"weather_{column}"
            for column in weather_columns
        }
    )

    print(
        "\nJoining patch-grid intersections "
        "with weather detection days...",
        flush=True
    )

    associations = patch_grid.merge(
        weather_selected,
        on="grid_id",
        how="inner",
        validate="many_to_many",
    )

    associations = associations.sort_values(
        [
            "tile",
            "patch_id",
            "grid_id",
            "weather_date",
        ]
    ).reset_index(drop=True)

    print(
        "Matched patch-grid-weather records:",
        len(associations),
        flush=True
    )

    return associations


# ============================================================
# BUILD PATCH-LEVEL WEATHER SUMMARY
# ============================================================

def build_patch_summary(
    associations,
    patch_base
):

    print(
        "\nBuilding patch-level weather summaries...",
        flush=True
    )

    if associations.empty:
        summary_weather = pd.DataFrame(
            columns=[
                "tile",
                "patch_id",
                "weather_grid_day_records",
                "weather_unique_grid_cells",
                "weather_unique_dates",
            ]
        )

    else:

        summary_weather = (
            associations
            .groupby(
                ["tile", "patch_id"],
                as_index=False
            )
            .agg(
                weather_grid_day_records=(
                    "grid_id",
                    "size"
                ),

                weather_unique_grid_cells=(
                    "grid_id",
                    "nunique"
                ),

                weather_unique_dates=(
                    "weather_date",
                    "nunique"
                ),

                weather_first_date=(
                    "weather_date",
                    "min"
                ),

                weather_last_date=(
                    "weather_date",
                    "max"
                ),

                weather_mean_temperature_c=(
                    "weather_temperature_2m_mean",
                    "mean"
                ),

                weather_mean_relative_humidity_percent=(
                    "weather_relative_humidity_2m_mean",
                    "mean"
                ),

                weather_mean_daily_precipitation_mm=(
                    "weather_precipitation_sum",
                    "mean"
                ),

                weather_max_daily_precipitation_mm=(
                    "weather_precipitation_sum",
                    "max"
                ),

                weather_mean_wind_speed_10m_max=(
                    "weather_wind_speed_10m_max",
                    "mean"
                ),

                weather_mean_vpd_max=(
                    "weather_vapour_pressure_deficit_max",
                    "mean"
                ),

                weather_mean_precipitation_7d_mm=(
                    "weather_precipitation_7d_sum_mm",
                    "mean"
                ),

                weather_mean_precipitation_14d_mm=(
                    "weather_precipitation_14d_sum_mm",
                    "mean"
                ),

                weather_mean_temperature_7d=(
                    "weather_temperature_7d_mean",
                    "mean"
                ),

                weather_mean_relative_humidity_7d=(
                    "weather_relative_humidity_7d_mean",
                    "mean"
                ),

                weather_mean_vpd_7d=(
                    "weather_vapour_pressure_deficit_7d_mean",
                    "mean"
                ),

                weather_mean_wind_speed_7d=(
                    "weather_wind_speed_7d_mean",
                    "mean"
                ),

                weather_mean_days_since_rain=(
                    "weather_days_since_rain_ge_1mm",
                    "mean"
                ),

                weather_mean_sampling_distance_km=(
                    "weather_nearest_weather_sampling_point_distance_km",
                    "mean"
                ),

                weather_max_sampling_distance_km=(
                    "weather_nearest_weather_sampling_point_distance_km",
                    "max"
                ),

                weather_mean_firms_observations_per_grid_day=(
                    "weather_firms_detection_observation_count",
                    "mean"
                ),

                weather_mean_frp_mw_on_detection_days=(
                    "weather_firms_mean_frp_mw",
                    "mean"
                ),
            )
        )

    # Start with the complete patch list so patches without
    # matching weather evidence are retained.

    summary = patch_base.merge(
        summary_weather,
        on=["tile", "patch_id"],
        how="left",
        validate="one_to_one",
    )

    summary["weather_grid_day_records"] = (
        summary["weather_grid_day_records"]
        .fillna(0)
        .astype(int)
    )

    summary["weather_unique_grid_cells"] = (
        summary["weather_unique_grid_cells"]
        .fillna(0)
        .astype(int)
    )

    summary["weather_unique_dates"] = (
        summary["weather_unique_dates"]
        .fillna(0)
        .astype(int)
    )

    summary["weather_context_status"] = (
        summary["weather_grid_day_records"]
        .gt(0)
        .map({
            True: "WEATHER_CONTEXT_AVAILABLE",
            False: "NO_MATCHING_WEATHER_RECORD",
        })
    )

    summary = summary.sort_values(
        ["tile", "patch_id"]
    ).reset_index(drop=True)

    return summary


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    patch_grid,
    weather,
    patch_base,
    associations,
    summary
):

    print(
        "\nRunning validation checks...",
        flush=True
    )

    checks = {}

    checks["patch_grid_input_not_empty"] = (
        len(patch_grid) > 0
    )

    checks["weather_input_not_empty"] = (
        len(weather) > 0
    )

    checks["patch_base_input_not_empty"] = (
        len(patch_base) > 0
    )

    checks["patch_grid_keys_unique"] = (
        not patch_grid.duplicated(
            ["tile", "patch_id", "grid_id"]
        ).any()
    )

    checks["weather_grid_date_keys_unique"] = (
        not weather.duplicated(
            ["grid_id", "date"]
        ).any()
    )

    checks["association_keys_unique"] = (
        not associations.duplicated(
            [
                "tile",
                "patch_id",
                "grid_id",
                "weather_date",
            ]
        ).any()
    )

    checks["all_base_patches_retained"] = (
        len(summary) == len(patch_base)
        and not summary.duplicated(
            ["tile", "patch_id"]
        ).any()
    )

    checks["association_patch_keys_valid"] = (
        associations.empty
        or associations[
            ["tile", "patch_id"]
        ].merge(
            patch_base[["tile", "patch_id"]],
            on=["tile", "patch_id"],
            how="left",
            indicator=True,
        )["_merge"].eq("both").all()
    )

    checks["weather_record_counts_nonnegative"] = (
        summary["weather_grid_day_records"]
        .ge(0)
        .all()
    )

    checks["weather_context_status_consistent"] = (
        summary["weather_context_status"].eq(
            "WEATHER_CONTEXT_AVAILABLE"
        ).equals(
            summary["weather_grid_day_records"].gt(0)
        )
    )

    return checks


# ============================================================
# REPORT
# ============================================================

def write_report(
    patch_grid,
    weather,
    associations,
    summary,
    checks
):

    lines = []

    lines.append("=" * 75)
    lines.append(
        "VANDRISHTI AI - FOREST PATCH WEATHER CONTEXT VALIDATION"
    )
    lines.append("=" * 75)

    lines.append("")
    lines.append(
        f"Patch-grid input rows: {len(patch_grid)}"
    )

    lines.append(
        "Distinct patch-grid cells: "
        f"{patch_grid['grid_id'].nunique()}"
    )

    lines.append(
        "Distinct patches in patch-grid input: "
        f"{patch_grid[['tile', 'patch_id']].drop_duplicates().shape[0]}"
    )

    lines.append(
        f"Weather grid-day records: {len(weather)}"
    )

    lines.append(
        "Distinct weather grid cells: "
        f"{weather['grid_id'].nunique()}"
    )

    lines.append(
        "Weather date coverage: "
        f"{weather['date'].min()} to {weather['date'].max()}"
    )

    lines.append(
        "Unique weather dates: "
        f"{weather['date'].nunique()}"
    )

    lines.append("")
    lines.append(
        f"Matched patch-grid-weather records: {len(associations)}"
    )

    lines.append(
        "Distinct matched patch-grid pairs: "
        f"{associations[['tile', 'patch_id', 'grid_id']].drop_duplicates().shape[0]}"
        if not associations.empty
        else "Distinct matched patch-grid pairs: 0"
    )

    lines.append(
        "Patches with weather context: "
        f"{(summary['weather_grid_day_records'] > 0).sum()}"
    )

    lines.append(
        "Patches without matching weather records: "
        f"{(summary['weather_grid_day_records'] == 0).sum()}"
    )

    if not associations.empty:

        lines.append(
            "Maximum weather sampling-point distance (km): "
            f"{associations['weather_nearest_weather_sampling_point_distance_km'].max():.3f}"
        )

    lines.append("")
    lines.append("VALIDATION CHECKS")
    lines.append("-" * 75)

    for name, passed in checks.items():

        lines.append(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    lines.append("")
    lines.append(
        f"Checks passed: {sum(checks.values())}/{len(checks)}"
    )

    lines.append("")
    lines.append("INTERPRETATION LIMITATIONS")
    lines.append("-" * 75)

    lines.append(
        "Weather summaries describe available ERA5 conditions "
        "on FIRMS detection grid-days only."
    )

    lines.append(
        "They do not represent continuous daily weather "
        "conditions across each forest patch."
    )

    lines.append(
        "ERA5 values are model estimates, not local weather "
        "station measurements or 5 km observations."
    )

    lines.append(
        "Weather sampling points may be spatially separated "
        "from the corresponding grid centres."
    )

    lines.append(
        "Spatial association does not establish fire causation."
    )

    lines.append(
        "No fire-risk prediction or probability is generated."
    )

    lines.append("=" * 75)

    REPORT_OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print(
        "VANDRISHTI AI - FOREST PATCH WEATHER CONTEXT INTEGRATION"
    )
    print("=" * 75)

    patch_grid, weather, patch_base = load_inputs()

    associations = build_associations(
        patch_grid,
        weather
    )

    summary = build_patch_summary(
        associations,
        patch_base
    )

    checks = validate_outputs(
        patch_grid,
        weather,
        patch_base,
        associations,
        summary
    )

    associations.to_csv(
        ASSOCIATION_OUTPUT,
        index=False
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    write_report(
        patch_grid,
        weather,
        associations,
        summary,
        checks
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(
        "Patch-grid-weather associations:",
        len(associations)
    )

    print(
        "Patch summary records:",
        len(summary)
    )

    print(
        "Patches with weather context:",
        (summary["weather_grid_day_records"] > 0).sum()
    )

    print(
        "Patches without weather context:",
        (summary["weather_grid_day_records"] == 0).sum()
    )

    print("\nVALIDATION RESULTS")

    for name, passed in checks.items():
        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    print(
        f"\nChecks passed: {sum(checks.values())}/{len(checks)}"
    )

    print("\nOUTPUT FILES")
    print(ASSOCIATION_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(REPORT_OUTPUT)

    if not all(checks.values()):
        raise RuntimeError(
            "Weather integration validation failed."
        )

    print(
        "\nWEATHER CONTEXT INTEGRATION COMPLETED SUCCESSFULLY."
    )


if __name__ == "__main__":
    main()
