
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = ROOT / "data/processed/fire_weather_fixed_baseline_index_2023-03-01_2026-11-25.csv"
POINTS_PATH = ROOT / "data/interim/weather_sampling_points.csv"
WEATHER_PATH = ROOT / "data/processed/era5_uttarakhand_daily_2023-03-01_2026-11-25.csv"

OUTPUT_PATH = ROOT / "data/processed/location_fire_weather_screening_2026_v2.csv"
REPORT_PATH = ROOT / "reports/location_fire_weather_screening_2026_v2_validation.json"

CATEGORIES = [
    "LOW_RELATIVE",
    "MODERATE_RELATIVE",
    "ELEVATED_RELATIVE",
    "HIGH_RELATIVE",
    "VERY_HIGH_RELATIVE",
]

COMPONENTS = [
    "heat_component",
    "atmospheric_dryness_component",
    "fuel_dryness_component",
    "wind_component",
]


def main():
    print("BUILDING 2026 LOCATION SCREENING SUMMARY V2")

    for path in [INDEX_PATH, POINTS_PATH, WEATHER_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    index = pd.read_csv(INDEX_PATH)
    points = pd.read_csv(POINTS_PATH)
    weather = pd.read_csv(WEATHER_PATH)

    required_weather = {
        "location_id",
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
    }

    missing = required_weather - set(weather.columns)
    if missing:
        raise ValueError(
            f"Missing weather mapping columns: {sorted(missing)}"
        )

    mapping = weather[
        [
            "location_id",
            "returned_latitude",
            "returned_longitude",
        ]
    ].drop_duplicates()

    if mapping["location_id"].duplicated().any():
        raise ValueError(
            "A location has more than one returned ERA5 coordinate."
        )

    mapping["returned_latitude"] = pd.to_numeric(
        mapping["returned_latitude"], errors="coerce"
    )
    mapping["returned_longitude"] = pd.to_numeric(
        mapping["returned_longitude"], errors="coerce"
    )

    if mapping[
        ["returned_latitude", "returned_longitude"]
    ].isna().any().any():
        raise ValueError("Missing returned ERA5 coordinates.")

    # Assign stable IDs based on sorted unique returned coordinates.
    grid_points = (
        mapping[
            ["returned_latitude", "returned_longitude"]
        ]
        .drop_duplicates()
        .sort_values(
            ["returned_latitude", "returned_longitude"]
        )
        .reset_index(drop=True)
    )

    grid_points["era5_grid_cell_id"] = [
        f"ERA5_GRID_{i:03d}"
        for i in range(1, len(grid_points) + 1)
    ]

    mapping = mapping.merge(
        grid_points,
        on=["returned_latitude", "returned_longitude"],
        how="left",
        validate="many_to_one",
    )

    points = points[
        ["location_id", "latitude", "longitude"]
    ].copy()

    points = points.rename(
        columns={
            "latitude": "requested_latitude",
            "longitude": "requested_longitude",
        }
    )

    if points["location_id"].duplicated().any():
        raise ValueError("Duplicate requested sampling-point IDs.")

    if mapping["location_id"].duplicated().any():
        raise ValueError("Duplicate ERA5 location mappings.")

    if len(points) != 78 or len(mapping) != 78:
        raise ValueError("Expected exactly 78 sampling locations.")

    evaluation = index[
        (index["period_role"] == "POST_BASELINE_EVALUATION")
        & (index["index_status"] == "VALID")
    ].copy()

    if evaluation.empty:
        raise ValueError("No valid evaluation records.")

    evaluation["date"] = pd.to_datetime(
        evaluation["date"], errors="coerce"
    )

    if evaluation["date"].isna().any():
        raise ValueError("Invalid evaluation dates.")

    for column in ["relative_hazard_index", *COMPONENTS]:
        evaluation[column] = pd.to_numeric(
            evaluation[column], errors="coerce"
        )

    if evaluation[
        ["relative_hazard_index", *COMPONENTS]
    ].isna().any().any():
        raise ValueError("Missing numeric values in valid records.")

    if not evaluation["relative_hazard_category"].isin(
        CATEGORIES
    ).all():
        raise ValueError("Unexpected relative category.")

    if evaluation.duplicated(
        ["location_id", "date"]
    ).any():
        raise ValueError("Duplicate location-date records.")

    summary = (
        evaluation.groupby("location_id")
        .agg(
            valid_days=("relative_hazard_index", "size"),
            first_evaluation_date=("date", "min"),
            last_evaluation_date=("date", "max"),
            mean_index=("relative_hazard_index", "mean"),
            median_index=("relative_hazard_index", "median"),
            mean_heat=("heat_component", "mean"),
            mean_atmospheric_dryness=(
                "atmospheric_dryness_component", "mean"
            ),
            mean_fuel_dryness=("fuel_dryness_component", "mean"),
            mean_wind=("wind_component", "mean"),
        )
        .reset_index()
    )

    counts = pd.crosstab(
        evaluation["location_id"],
        evaluation["relative_hazard_category"],
    ).reindex(columns=CATEGORIES, fill_value=0)

    counts = counts.rename(
        columns={
            category: f"{category.lower()}_days"
            for category in CATEGORIES
        }
    ).reset_index()

    summary = summary.merge(
        counts,
        on="location_id",
        how="left",
        validate="one_to_one",
    )

    summary = summary.merge(
        points,
        on="location_id",
        how="left",
        validate="one_to_one",
    )

    summary = summary.merge(
        mapping,
        on="location_id",
        how="left",
        validate="one_to_one",
    )

    coordinate_columns = [
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
        "era5_grid_cell_id",
    ]

    if summary[coordinate_columns].isna().any().any():
        raise ValueError("Missing requested or returned coordinates.")

    summary["very_high_relative_days"] = (
        summary["very_high_relative_days"].astype(int)
    )

    summary["very_high_relative_pct"] = (
        summary["very_high_relative_days"]
        / summary["valid_days"]
        * 100
    )

    summary["screening_method"] = (
        "Fixed location-season baseline, 2023-03-01 to 2025-12-31"
    )
    summary["evaluation_period"] = "2026-01-01 to 2026-11-25"
    summary["interpretation"] = (
        "Relative environmental screening; not calibrated fire probability"
    )

    summary = summary.sort_values(
        "mean_index",
        ascending=False,
    ).reset_index(drop=True)

    summary.insert(
        0, "screening_rank", range(1, len(summary) + 1)
    )

    round_columns = [
        "mean_index",
        "median_index",
        "mean_heat",
        "mean_atmospheric_dryness",
        "mean_fuel_dryness",
        "mean_wind",
        "very_high_relative_pct",
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
    ]

    summary[round_columns] = summary[round_columns].round(4)

    category_columns = [
        f"{category.lower()}_days"
        for category in CATEGORIES
    ]

    checks = {
        "exactly_78_locations": bool(len(summary) == 78),
        "unique_location_ids": bool(summary["location_id"].is_unique),
        "all_requested_coordinates_present": bool(
            summary[
                ["requested_latitude", "requested_longitude"]
            ].notna().all().all()
        ),
        "all_returned_coordinates_present": bool(
            summary[
                ["returned_latitude", "returned_longitude"]
            ].notna().all().all()
        ),
        "exactly_65_returned_grid_cells": bool(
            summary["era5_grid_cell_id"].nunique() == 65
        ),
        "12_shared_grid_cells": bool(
            (
                summary.groupby("era5_grid_cell_id")["location_id"]
                .nunique().gt(1).sum()
            ) == 12
        ),
        "329_valid_days_per_location": bool(
            summary["valid_days"].eq(329).all()
        ),
        "category_counts_match_valid_days": bool(
            summary[category_columns]
            .sum(axis=1)
            .eq(summary["valid_days"])
            .all()
        ),
        "index_means_within_0_100": bool(
            summary["mean_index"].between(0, 100).all()
        ),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(OUTPUT_PATH, index=False)

    report = {
        "dataset": "VanDrishti AI 2026 Location Fire-Weather Screening V2",
        "status": "PASSED" if all(checks.values()) else "FAILED",
        "locations": int(len(summary)),
        "distinct_era5_grid_cells": int(
            summary["era5_grid_cell_id"].nunique()
        ),
        "shared_grid_cells": int(
            summary.groupby("era5_grid_cell_id")["location_id"]
            .nunique().gt(1).sum()
        ),
        "evaluation_records": int(summary["valid_days"].sum()),
        "baseline_period": "2023-03-01 to 2025-12-31",
        "evaluation_period": "2026-01-01 to 2026-11-25",
        "checks": checks,
        "limitations": [
            "ERA5 weather is model-derived, not station observations.",
            "78 requested locations map to 65 distinct returned ERA5 grid cells.",
            "Some location IDs share the same underlying weather grid cell.",
            "The index is relative environmental screening, not calibrated fire probability.",
            "Sampling locations are not exact fire locations.",
        ],
        "output": str(OUTPUT_PATH),
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nVALIDATION RESULTS")
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print("\nSUMMARY")
    print("Sampling locations:", len(summary))
    print(
        "Distinct ERA5 grid cells:",
        summary["era5_grid_cell_id"].nunique(),
    )
    print(
        "Shared grid cells:",
        int(
            summary.groupby("era5_grid_cell_id")["location_id"]
            .nunique().gt(1).sum()
        ),
    )
    print("Evaluation records:", int(summary["valid_days"].sum()))
    print("CSV:", OUTPUT_PATH)
    print("Report:", REPORT_PATH)

    if not all(checks.values()):
        raise RuntimeError("V2 location screening validation failed.")

    print("\nLOCATION SCREENING V2 BUILD PASSED")


if __name__ == "__main__":
    main()
