
"""
VANDRISHTI AI
INCREMENTAL FOREST PATCH - ERA5 / FIXED-BASELINE INDEX CONTEXT

Purpose:
    Associate forest patch-grid intersections with extended ERA5
    weather and fixed-baseline relative weather screening records
    on FIRMS detection grid-days.

Important:
    This is historical contextual evidence, not a fire-risk
    prediction, calibrated fire probability, or forest-condition
    diagnosis.

    Weather values are ERA5 model estimates assigned to FIRMS
    grid centres using the nearest requested weather sampling point.
    They do not represent continuous weather coverage across a patch.
"""

from pathlib import Path
import os
import tempfile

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
    / "firms_era5_fixed_baseline_weather_associated_detection_days_"
    "2023-03-01_2026-11-29.csv"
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

VERSION = "2023-03-01_2026-11-29"

ASSOCIATION_OUTPUT = (
    OUTPUT_DIR
    / f"forest_patch_weather_index_detection_day_associations_{VERSION}.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / f"forest_patch_weather_index_context_summary_{VERSION}.csv"
)

REPORT_OUTPUT = (
    REPORT_DIR
    / f"forest_patch_weather_index_context_validation_{VERSION}.txt"
)


# ============================================================
# REQUIRED INPUT COLUMNS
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

PATCH_BASE_REQUIRED = [
    "tile",
    "patch_id",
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

# The integration output may use one of these names.
# The selected actual source column is recorded in the report.
INDEX_STATUS_CANDIDATES = [
    "index_status",
    "fixed_baseline_index_status",
]

INDEX_VALUE_CANDIDATES = [
    "relative_hazard_index",
    "fixed_baseline_relative_hazard_index",
]

INDEX_PERCENTILE_CANDIDATES = [
    "baseline_composite_percentile",
    "relative_hazard_percentile",
]

INDEX_CATEGORY_CANDIDATES = [
    "relative_hazard_category",
    "relative_weather_category",
    "fixed_baseline_category",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def require_columns(data, required, label):

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise RuntimeError(
            f"{label} is missing required columns: {missing}"
        )


def find_optional_column(data, candidates):

    for column in candidates:
        if column in data.columns:
            return column

    return None


def atomic_csv_write(data, destination):

    destination = Path(destination)

    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {destination}"
        )

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        prefix=destination.stem + "_",
        dir=destination.parent,
        delete=False,
        encoding="utf-8",
        newline="",
    )

    temporary_path = Path(handle.name)
    handle.close()

    try:
        data.to_csv(
            temporary_path,
            index=False,
        )

        # Exclusive promotion prevents replacing an existing file.
        os.link(temporary_path, destination)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def write_text_report(lines):

    if REPORT_OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT_OUTPUT}"
        )

    REPORT_OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# LOAD AND VALIDATE INPUTS
# ============================================================

def load_inputs():

    print("Loading input datasets...", flush=True)

    patch_grid = pd.read_csv(PATCH_GRID_FILE)
    weather = pd.read_csv(WEATHER_FILE)
    patch_base = pd.read_csv(PATCH_BASE_FILE)

    require_columns(
        patch_grid,
        PATCH_GRID_REQUIRED,
        "Patch-grid input",
    )

    require_columns(
        weather,
        WEATHER_REQUIRED,
        "Extended FIRMS-weather-index input",
    )

    require_columns(
        patch_base,
        PATCH_BASE_REQUIRED,
        "Patch-base input",
    )

    patch_grid["tile"] = patch_grid["tile"].astype(str)
    patch_grid["patch_id"] = patch_grid["patch_id"].astype(str)
    patch_grid["grid_id"] = patch_grid["grid_id"].astype(str)

    weather["grid_id"] = weather["grid_id"].astype(str)
    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="coerce",
    )

    patch_base["tile"] = patch_base["tile"].astype(str)
    patch_base["patch_id"] = patch_base["patch_id"].astype(str)

    if weather["date"].isna().any():
        raise RuntimeError(
            "Extended weather input contains invalid dates."
        )

    if patch_grid[
        ["tile", "patch_id", "grid_id"]
    ].isna().any().any():
        raise RuntimeError(
            "Patch-grid input contains missing key values."
        )

    if patch_base[
        ["tile", "patch_id"]
    ].isna().any().any():
        raise RuntimeError(
            "Patch-base input contains missing patch keys."
        )

    if weather[
        ["grid_id", "date"]
    ].isna().any().any():
        raise RuntimeError(
            "Weather input contains missing grid/date keys."
        )

    index_columns = {
        "status": find_optional_column(
            weather,
            INDEX_STATUS_CANDIDATES,
        ),
        "value": find_optional_column(
            weather,
            INDEX_VALUE_CANDIDATES,
        ),
        "percentile": find_optional_column(
            weather,
            INDEX_PERCENTILE_CANDIDATES,
        ),
        "category": find_optional_column(
            weather,
            INDEX_CATEGORY_CANDIDATES,
        ),
    }

    if index_columns["status"] is None:
        raise RuntimeError(
            "Could not identify the fixed-baseline index status column. "
            f"Available columns: {list(weather.columns)}"
        )

    if index_columns["category"] is None:
        raise RuntimeError(
            "Could not identify the fixed-baseline category column. "
            f"Available columns: {list(weather.columns)}"
        )

    if index_columns["value"] is None:
        raise RuntimeError(
            "Could not identify the relative hazard index value column."
        )

    print("Patch-grid rows:", len(patch_grid))
    print("Weather/index grid-day rows:", len(weather))
    print("Patch-base rows:", len(patch_base))

    print("Detected index columns:", index_columns)

    print(
        "Weather/index date range:",
        weather["date"].min().date(),
        "to",
        weather["date"].max().date(),
    )

    return (
        patch_grid,
        weather,
        patch_base,
        index_columns,
    )


# ============================================================
# BUILD PATCH-GRID-WEATHER-INDEX ASSOCIATIONS
# ============================================================

def build_associations(
    patch_grid,
    weather,
):

    print("\nChecking input uniqueness...", flush=True)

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

    print("Patch-grid associations are unique.")
    print("Weather grid-date records are unique.")

    weather_columns = [
        column
        for column in weather.columns
        if column != "grid_id"
    ]

    weather_selected = weather[
        ["grid_id"] + weather_columns
    ].copy()

    rename_map = {
        column: f"weather_{column}"
        for column in weather_columns
    }

    weather_selected = weather_selected.rename(
        columns=rename_map
    )

    print(
        "\nJoining patch-grid intersections with "
        "extended weather and fixed-baseline index...",
        flush=True,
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
        "Matched patch-grid-weather-index records:",
        len(associations),
        flush=True,
    )

    return associations


# ============================================================
# BUILD PATCH-LEVEL SUMMARY
# ============================================================

def build_patch_summary(
    associations,
    patch_base,
    index_columns,
):

    print(
        "\nBuilding patch-level weather/index summaries...",
        flush=True,
    )

    if associations.empty:

        summary_weather = pd.DataFrame(
            columns=[
                "tile",
                "patch_id",
                "weather_grid_day_records",
                "weather_unique_grid_cells",
                "weather_unique_dates",
                "weather_index_valid_records",
                "weather_index_unavailable_records",
            ]
        )

    else:

        aggregations = {
            "weather_grid_day_records": (
                "grid_id",
                "size",
            ),
            "weather_unique_grid_cells": (
                "grid_id",
                "nunique",
            ),
            "weather_unique_dates": (
                "weather_date",
                "nunique",
            ),
            "weather_first_date": (
                "weather_date",
                "min",
            ),
            "weather_last_date": (
                "weather_date",
                "max",
            ),
            "weather_mean_temperature_c": (
                "weather_temperature_2m_mean",
                "mean",
            ),
            "weather_mean_relative_humidity_percent": (
                "weather_relative_humidity_2m_mean",
                "mean",
            ),
            "weather_mean_daily_precipitation_mm": (
                "weather_precipitation_sum",
                "mean",
            ),
            "weather_max_daily_precipitation_mm": (
                "weather_precipitation_sum",
                "max",
            ),
            "weather_mean_wind_speed_10m_max": (
                "weather_wind_speed_10m_max",
                "mean",
            ),
            "weather_mean_vpd_max": (
                "weather_vapour_pressure_deficit_max",
                "mean",
            ),
            "weather_mean_precipitation_7d_mm": (
                "weather_precipitation_7d_sum_mm",
                "mean",
            ),
            "weather_mean_precipitation_14d_mm": (
                "weather_precipitation_14d_sum_mm",
                "mean",
            ),
            "weather_mean_temperature_7d": (
                "weather_temperature_7d_mean",
                "mean",
            ),
            "weather_mean_relative_humidity_7d": (
                "weather_relative_humidity_7d_mean",
                "mean",
            ),
            "weather_mean_vpd_7d": (
                "weather_vapour_pressure_deficit_7d_mean",
                "mean",
            ),
            "weather_mean_wind_speed_7d": (
                "weather_wind_speed_7d_mean",
                "mean",
            ),
            "weather_mean_days_since_rain": (
                "weather_days_since_rain_ge_1mm",
                "mean",
            ),
            "weather_mean_sampling_distance_km": (
                "weather_nearest_weather_sampling_point_distance_km",
                "mean",
            ),
            "weather_max_sampling_distance_km": (
                "weather_nearest_weather_sampling_point_distance_km",
                "max",
            ),
            "weather_mean_firms_observations_per_grid_day": (
                "weather_firms_detection_observation_count",
                "mean",
            ),
            "weather_mean_frp_mw_on_detection_days": (
                "weather_firms_mean_frp_mw",
                "mean",
            ),
        }

        status_column = (
            f"weather_{index_columns['status']}"
        )

        value_column = (
            f"weather_{index_columns['value']}"
        )

        category_column = (
            f"weather_{index_columns['category']}"
        )

        percentile_column = (
            f"weather_{index_columns['percentile']}"
            if index_columns["percentile"]
            else None
        )

        associations["_index_is_valid"] = (
            associations[status_column]
            .astype(str)
            .str.upper()
            .eq("VALID")
        )

        associations["_index_is_unavailable"] = (
            associations[status_column]
            .astype(str)
            .str.upper()
            .eq("NOT_AVAILABLE")
        )

        aggregations[
            "weather_index_valid_records"
        ] = (
            "_index_is_valid",
            "sum",
        )

        aggregations[
            "weather_index_unavailable_records"
        ] = (
            "_index_is_unavailable",
            "sum",
        )

        aggregations[
            "weather_mean_relative_hazard_index"
        ] = (
            value_column,
            "mean",
        )

        if percentile_column:
            aggregations[
                "weather_mean_baseline_composite_percentile"
            ] = (
                percentile_column,
                "mean",
            )

        summary_weather = (
            associations
            .groupby(
                ["tile", "patch_id"],
                as_index=False,
            )
            .agg(**aggregations)
        )

        # Preserve category evidence as counts rather than
        # assigning a single category to the entire patch.
        category_counts = (
            associations
            .groupby(
                ["tile", "patch_id", category_column],
                dropna=False,
            )
            .size()
            .unstack(fill_value=0)
        )

        category_counts.columns = [
            "weather_index_category_records_"
            + str(column).strip().upper().replace(" ", "_")
            for column in category_counts.columns
        ]

        category_counts = category_counts.reset_index()

        summary_weather = summary_weather.merge(
            category_counts,
            on=["tile", "patch_id"],
            how="left",
            validate="one_to_one",
        )

    # Start with the complete patch list so that patches without
    # matching FIRMS detection-day weather context are retained.

    if patch_base.duplicated(["tile", "patch_id"]).any():
        raise RuntimeError(
            "Patch-base input contains duplicate tile/patch keys."
        )

    summary = patch_base.merge(
        summary_weather,
        on=["tile", "patch_id"],
        how="left",
        validate="one_to_one",
    )

    count_columns = [
        "weather_grid_day_records",
        "weather_unique_grid_cells",
        "weather_unique_dates",
        "weather_index_valid_records",
        "weather_index_unavailable_records",
    ]

    for column in count_columns:
        if column not in summary.columns:
            summary[column] = 0

        summary[column] = (
            summary[column]
            .fillna(0)
            .astype(int)
        )

    category_count_columns = [
        column
        for column in summary.columns
        if column.startswith(
            "weather_index_category_records_"
        )
    ]

    for column in category_count_columns:
        summary[column] = (
            summary[column]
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

    summary["weather_index_context_status"] = "NO_INDEX_CONTEXT"

    has_weather = summary["weather_grid_day_records"].gt(0)
    has_valid_index = summary["weather_index_valid_records"].gt(0)
    has_unavailable_index = (
        summary["weather_index_unavailable_records"].gt(0)
    )

    summary.loc[
        has_weather & has_valid_index,
        "weather_index_context_status",
    ] = "VALID_INDEX_CONTEXT_PRESENT"

    summary.loc[
        has_weather & ~has_valid_index & has_unavailable_index,
        "weather_index_context_status",
    ] = "INDEX_UNAVAILABLE_FOR_MATCHED_DATES"

    summary.loc[
        has_weather & has_valid_index & has_unavailable_index,
        "weather_index_context_status",
    ] = "MIXED_VALID_AND_UNAVAILABLE_INDEX_CONTEXT"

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
    summary,
    index_columns,
):

    print("\nRunning validation checks...", flush=True)

    checks = {}

    checks["patch_grid_input_not_empty"] = len(patch_grid) > 0
    checks["weather_input_not_empty"] = len(weather) > 0
    checks["patch_base_input_not_empty"] = len(patch_base) > 0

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

    checks["patch_base_keys_unique"] = (
        not patch_base.duplicated(
            ["tile", "patch_id"]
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
        summary["weather_grid_day_records"].ge(0).all()
    )

    checks["valid_index_counts_nonnegative"] = (
        summary["weather_index_valid_records"].ge(0).all()
    )

    checks["unavailable_index_counts_nonnegative"] = (
        summary["weather_index_unavailable_records"].ge(0).all()
    )

    checks["weather_context_status_consistent"] = (
        summary["weather_context_status"].eq(
            "WEATHER_CONTEXT_AVAILABLE"
        ).equals(
            summary["weather_grid_day_records"].gt(0)
        )
    )

    status_column = f"weather_{index_columns['status']}"

    if associations.empty:
        checks["index_status_values_recognised"] = True
    else:
        observed_statuses = set(
            associations[status_column]
            .dropna()
            .astype(str)
            .str.upper()
            .unique()
        )

        checks["index_status_values_recognised"] = (
            observed_statuses.issubset(
                {"VALID", "NOT_AVAILABLE"}
            )
        )

    checks["index_valid_and_unavailable_counts_reconcile"] = (
        summary["weather_index_valid_records"].sum()
        + summary["weather_index_unavailable_records"].sum()
        == len(associations)
    )

    checks["association_weather_dates_within_input_range"] = (
        associations.empty
        or (
            associations["weather_date"].min()
            >= weather["date"].min()
            and associations["weather_date"].max()
            <= weather["date"].max()
        )
    )

    return checks


# ============================================================
# VALIDATION REPORT
# ============================================================

def write_report(
    patch_grid,
    weather,
    patch_base,
    associations,
    summary,
    checks,
    index_columns,
):

    lines = []

    lines.append("=" * 78)
    lines.append(
        "VANDRISHTI AI - FOREST PATCH WEATHER / INDEX CONTEXT VALIDATION"
    )
    lines.append("=" * 78)

    lines.append("")
    lines.append(f"Patch-grid input rows: {len(patch_grid)}")

    lines.append(
        "Distinct patch-grid cells: "
        f"{patch_grid['grid_id'].nunique()}"
    )

    lines.append(
        "Distinct patches in patch-grid input: "
        f"{patch_grid[['tile', 'patch_id']].drop_duplicates().shape[0]}"
    )

    lines.append(f"Weather/index grid-day records: {len(weather)}")

    lines.append(
        "Distinct weather grid cells: "
        f"{weather['grid_id'].nunique()}"
    )

    lines.append(
        "Weather/index date coverage: "
        f"{weather['date'].min()} to {weather['date'].max()}"
    )

    lines.append(
        "Unique weather/index dates: "
        f"{weather['date'].nunique()}"
    )

    lines.append("")
    lines.append("INDEX COLUMN MAPPING")
    lines.append("-" * 78)

    for key, value in index_columns.items():
        lines.append(f"{key}: {value}")

    status_column = index_columns["status"]
    category_column = index_columns["category"]

    lines.append("")
    lines.append("SOURCE INDEX STATUS COUNTS")
    lines.append("-" * 78)

    for name, count in (
        weather[status_column]
        .astype(str)
        .str.upper()
        .value_counts(dropna=False)
        .items()
    ):
        lines.append(f"{name}: {count}")

    lines.append("")
    lines.append("SOURCE RELATIVE WEATHER CATEGORY COUNTS")
    lines.append("-" * 78)

    for name, count in (
        weather[category_column]
        .astype(str)
        .value_counts(dropna=False)
        .items()
    ):
        lines.append(f"{name}: {count}")

    lines.append("")
    lines.append(
        f"Matched patch-grid-weather-index records: {len(associations)}"
    )

    if not associations.empty:
        matched_pairs = (
            associations[
                ["tile", "patch_id", "grid_id"]
            ]
            .drop_duplicates()
            .shape[0]
        )
    else:
        matched_pairs = 0

    lines.append(
        f"Distinct matched patch-grid pairs: {matched_pairs}"
    )

    lines.append(
        "Patches with weather context: "
        f"{(summary['weather_grid_day_records'] > 0).sum()}"
    )

    lines.append(
        "Patches without matching weather records: "
        f"{(summary['weather_grid_day_records'] == 0).sum()}"
    )

    lines.append(
        "Patches with at least one valid relative index record: "
        f"{(summary['weather_index_valid_records'] > 0).sum()}"
    )

    lines.append(
        "Patches with unavailable index dates: "
        f"{(summary['weather_index_unavailable_records'] > 0).sum()}"
    )

    if not associations.empty:

        distance_column = (
            "weather_nearest_weather_sampling_point_distance_km"
        )

        lines.append(
            "Maximum weather sampling-point distance (km): "
            f"{associations[distance_column].max():.3f}"
        )

    lines.append("")
    lines.append("VALIDATION CHECKS")
    lines.append("-" * 78)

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
    lines.append("-" * 78)

    lines.append(
        "Weather summaries describe available ERA5 conditions "
        "on FIRMS detection grid-days only."
    )

    lines.append(
        "They do not represent continuous daily weather conditions "
        "across each forest patch."
    )

    lines.append(
        "ERA5 values are model estimates, not local weather-station "
        "measurements or 5 km observations."
    )

    lines.append(
        "Weather sampling points may be spatially separated from "
        "the corresponding FIRMS grid centres."
    )

    lines.append(
        "The fixed-baseline index is relative weather screening, "
        "not calibrated fire probability or a fire forecast."
    )

    lines.append(
        "NOT_AVAILABLE index records are retained and are not imputed."
    )

    lines.append(
        "A patch-level category count describes matched detection-day "
        "context; it is not a single permanent risk label for the patch."
    )

    lines.append(
        "Spatial association does not establish fire causation."
    )

    lines.append(
        "FIRMS thermal observations remain unverified candidates, "
        "not confirmed fire incidents."
    )

    lines.append(
        "Spectral patch screening is not ground-verified forest "
        "degradation or tree mortality."
    )

    lines.append("=" * 78)

    write_text_report(lines)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "VANDRISHTI AI - INCREMENTAL FOREST PATCH WEATHER / INDEX CONTEXT"
    )
    print("=" * 78)

    (
        patch_grid,
        weather,
        patch_base,
        index_columns,
    ) = load_inputs()

    associations = build_associations(
        patch_grid,
        weather,
    )

    summary = build_patch_summary(
        associations,
        patch_base,
        index_columns,
    )

    checks = validate_outputs(
        patch_grid,
        weather,
        patch_base,
        associations,
        summary,
        index_columns,
    )

    print("\nVALIDATION RESULTS")

    for name, passed in checks.items():
        print(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    passed_count = sum(checks.values())

    print(
        f"\nChecks passed: {passed_count}/{len(checks)}"
    )

    if not all(checks.values()):
        raise RuntimeError(
            "Validation failed. No output files were written."
        )

    # Outputs are written only after every validation succeeds.
    atomic_csv_write(
        associations,
        ASSOCIATION_OUTPUT,
    )

    atomic_csv_write(
        summary,
        SUMMARY_OUTPUT,
    )

    write_report(
        patch_grid,
        weather,
        patch_base,
        associations,
        summary,
        checks,
        index_columns,
    )

    print("\n" + "=" * 78)
    print("FINAL SUMMARY")
    print("=" * 78)

    print(
        "Patch-grid-weather-index associations:",
        len(associations),
    )

    print(
        "Patch summary records:",
        len(summary),
    )

    print(
        "Patches with weather context:",
        (summary["weather_grid_day_records"] > 0).sum(),
    )

    print(
        "Patches without weather context:",
        (summary["weather_grid_day_records"] == 0).sum(),
    )

    print(
        "Patches with valid index context:",
        (summary["weather_index_valid_records"] > 0).sum(),
    )

    print(
        "Patches with unavailable index dates:",
        (summary["weather_index_unavailable_records"] > 0).sum(),
    )

    print("\nOUTPUT FILES")
    print(ASSOCIATION_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(REPORT_OUTPUT)

    print(
        "\nFOREST PATCH WEATHER / INDEX CONTEXT "
        "INTEGRATION COMPLETED SUCCESSFULLY."
    )


if __name__ == "__main__":
    main()
