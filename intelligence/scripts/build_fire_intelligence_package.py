"""
Build backend-ready, source-aware FIRMS grid intelligence for VanDrishti AI.

Inputs (existing processed outputs):
- firms_uttarakhand_grid_intelligence.csv
- firms_uttarakhand_monthly_grid_source_summary.csv
- firms_uttarakhand_source_aware_recurrence.csv

Outputs:
- firms_uttarakhand_fire_intelligence.csv
- firms_uttarakhand_fire_intelligence.json
- firms_uttarakhand_fire_intelligence.geojson
- firms_uttarakhand_fire_intelligence_validation.txt

Important:
VIIRS thermal detections are satellite observations, not verified fire incidents.
This script does not calculate a fire probability or predict future fires.
Grid-centre coordinates and polygons describe 5 km analytical cells, not
individual detection locations.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pyproj import Transformer


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

GRID_FILE = PROCESSED_DIR / "firms_uttarakhand_grid_intelligence.csv"
MONTHLY_FILE = PROCESSED_DIR / "firms_uttarakhand_monthly_grid_source_summary.csv"
RECURRENCE_FILE = PROCESSED_DIR / "firms_uttarakhand_source_aware_recurrence.csv"

OUT_CSV = PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.csv"
OUT_JSON = PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.json"
OUT_GEOJSON = PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.geojson"
OUT_VALIDATION = REPORTS_DIR / "firms_fire_intelligence_validation.txt"

GRID_SIZE_M = 5000
SOURCE_SP = "VIIRS_NOAA21_SP"
SOURCE_NRT = "VIIRS_NOAA21_NRT"
SOURCE_CRS = "EPSG:32644"
OUTPUT_CRS = "EPSG:4326"

TO_WGS84 = Transformer.from_crs(SOURCE_CRS, OUTPUT_CRS, always_xy=True)


def safe_int(value):
    if pd.isna(value):
        return 0
    return int(value)


def safe_float(value):
    if pd.isna(value):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def json_clean(value):
    """Convert pandas/numpy values to strict JSON-compatible Python values."""
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_clean(v) for v in value]
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def project_grid_point(grid_x: int, grid_y: int):
    x = grid_x * GRID_SIZE_M + GRID_SIZE_M / 2
    y = grid_y * GRID_SIZE_M + GRID_SIZE_M / 2
    lon, lat = TO_WGS84.transform(x, y)
    return x, y, lon, lat


def project_grid_polygon(grid_x: int, grid_y: int):
    """Return a closed 5 km cell ring transformed to longitude/latitude."""
    x0 = grid_x * GRID_SIZE_M
    y0 = grid_y * GRID_SIZE_M
    x1 = x0 + GRID_SIZE_M
    y1 = y0 + GRID_SIZE_M

    # Densify each edge so the projected cell boundary is represented more
    # faithfully after transformation to geographic coordinates.
    projected_ring = []
    steps = 10
    for i in range(steps):
        t = i / steps
        projected_ring.append((x0 + (x1 - x0) * t, y0))
    for i in range(steps):
        t = i / steps
        projected_ring.append((x1, y0 + (y1 - y0) * t))
    for i in range(steps):
        t = i / steps
        projected_ring.append((x1 - (x1 - x0) * t, y1))
    for i in range(steps):
        t = i / steps
        projected_ring.append((x0, y1 - (y1 - y0) * t))
    projected_ring.append(projected_ring[0])

    return [list(TO_WGS84.transform(x, y)) for x, y in projected_ring]


def main():
    for path in (GRID_FILE, MONTHLY_FILE, RECURRENCE_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required input file is missing: {path}")

    grid = pd.read_csv(GRID_FILE, low_memory=False)
    monthly = pd.read_csv(MONTHLY_FILE, low_memory=False)
    recurrence = pd.read_csv(RECURRENCE_FILE, low_memory=False)

    required_grid = {
        "grid_id", "sp_total_observations", "nrt_total_observations",
        "sp_detected_month_count", "nrt_detected_month_count",
        "sp_mean_monthly_frp_mw", "nrt_mean_monthly_frp_mw",
        "sp_maximum_recorded_frp_mw", "nrt_maximum_recorded_frp_mw",
        "sp_high_confidence_observations", "nrt_high_confidence_observations",
        "sp_night_observations", "nrt_night_observations",
        "historical_sp_detection", "recent_nrt_detection",
        "sp_nrt_spatial_overlap", "evidence_category",
    }
    required_monthly = {
        "grid_id", "month_period", "data_source", "observation_count",
        "mean_frp_mw", "max_frp_mw", "high_confidence_count",
        "nominal_confidence_count", "low_confidence_count",
        "night_observation_count",
    }
    required_recurrence = {
        "grid_id", "data_source", "detected_month_count",
        "first_detection_month", "last_detection_month",
        "total_observations", "maximum_monthly_observations",
    }

    for label, frame, required in (
        ("grid intelligence", grid, required_grid),
        ("monthly source summary", monthly, required_monthly),
        ("source-aware recurrence", recurrence, required_recurrence),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{label} is missing required columns: {missing}")

    if grid["grid_id"].duplicated().any():
        raise ValueError("Grid intelligence contains duplicate grid_id values.")

    # Validate source totals across the monthly summary against the combined
    # grid intelligence. This uses observed file contents, not hard-coded totals.
    monthly_totals = (
        monthly.groupby("data_source")["observation_count"].sum().to_dict()
    )
    grid_sp_total = int(pd.to_numeric(grid["sp_total_observations"]).sum())
    grid_nrt_total = int(pd.to_numeric(grid["nrt_total_observations"]).sum())
    monthly_sp_total = int(monthly_totals.get(SOURCE_SP, 0))
    monthly_nrt_total = int(monthly_totals.get(SOURCE_NRT, 0))

    if grid_sp_total != monthly_sp_total:
        raise ValueError(
            f"SP totals disagree: grid={grid_sp_total}, monthly={monthly_sp_total}"
        )
    if grid_nrt_total != monthly_nrt_total:
        raise ValueError(
            f"NRT totals disagree: grid={grid_nrt_total}, monthly={monthly_nrt_total}"
        )

    # Source-specific time bounds and monthly activity are retained separately.
    monthly["month_period"] = monthly["month_period"].astype(str)
    source_months = (
        monthly.groupby("data_source")["month_period"]
        .agg(["min", "max", "nunique"])
        .to_dict(orient="index")
    )

    # Parse the grid_id using the documented construction:
    # floor(projected_x / 5000) + "_" + floor(projected_y / 5000).
    parts = grid["grid_id"].astype(str).str.split("_", expand=True)
    if parts.shape[1] != 2:
        raise ValueError("Unexpected grid_id format; expected 'grid_x_grid_y'.")
    try:
        grid["grid_x"] = parts[0].astype("int64")
        grid["grid_y"] = parts[1].astype("int64")
    except ValueError as exc:
        raise ValueError("Could not parse grid_x/grid_y from grid_id.") from exc

    coords = grid.apply(
        lambda row: project_grid_point(int(row["grid_x"]), int(row["grid_y"])),
        axis=1,
        result_type="expand",
    )
    coords.columns = ["grid_center_x_m", "grid_center_y_m",
                      "grid_center_longitude", "grid_center_latitude"]
    grid = pd.concat([grid.reset_index(drop=True), coords], axis=1)

    # Add explicit semantics and provenance fields for downstream consumers.
    grid["grid_size_m"] = GRID_SIZE_M
    grid["grid_crs"] = SOURCE_CRS
    grid["coordinate_crs"] = OUTPUT_CRS
    grid["sp_data_source"] = SOURCE_SP
    grid["nrt_data_source"] = SOURCE_NRT
    grid["sp_first_month_available"] = source_months.get(SOURCE_SP, {}).get("min")
    grid["sp_last_month_available"] = source_months.get(SOURCE_SP, {}).get("max")
    grid["nrt_first_month_available"] = source_months.get(SOURCE_NRT, {}).get("min")
    grid["nrt_last_month_available"] = source_months.get(SOURCE_NRT, {}).get("max")

    grid["evidence_interpretation"] = (
        "VIIRS NOAA-21 satellite thermal detection evidence in this 5 km grid cell; "
        "not a verified fire incident, active-fire confirmation, or fire-risk prediction."
    )
    grid["coordinate_interpretation"] = (
        "Coordinates identify the analytical grid-cell centre, not an individual detection."
    )

    # Stable, explicit boolean types for JSON consumers.
    for col in (
        "historical_sp_detection", "recent_nrt_detection",
        "sp_nrt_spatial_overlap",
    ):
        grid[col] = grid[col].astype(bool)

    # Sort for predictable API consumption.
    grid = grid.sort_values(
        ["sp_nrt_spatial_overlap", "nrt_total_observations",
         "sp_detected_month_count"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Save flat table.
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(OUT_CSV, index=False)

    # JSON envelope includes metadata, source periods, definitions and records.
    metadata = {
        "product": "VanDrishti AI - Uttarakhand Fire Detection Evidence Grid",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "observation_platform": "VIIRS NOAA-21",
        "grid_size_m": GRID_SIZE_M,
        "grid_crs": SOURCE_CRS,
        "coordinate_crs": OUTPUT_CRS,
        "source_periods": {
            SOURCE_SP: source_months.get(SOURCE_SP, {}),
            SOURCE_NRT: source_months.get(SOURCE_NRT, {}),
        },
        "record_count": int(len(grid)),
        "source_observation_totals": {
            SOURCE_SP: grid_sp_total,
            SOURCE_NRT: grid_nrt_total,
        },
        "definitions": {
            "observation": "A satellite thermal-anomaly detection record.",
            "FRP": "Fire Radiative Power in megawatts; not a probability or risk score.",
            "high_confidence_observations": "Count of source records assigned the high confidence category.",
            "sp_nrt_spatial_overlap": "The grid cell has at least one SP record and at least one NRT record.",
            "grid_coordinates": "Centre of the 5 km analytical cell; not the precise location of a detection.",
        },
        "limitations": [
            "Satellite thermal detections are not individually verified fire incidents.",
            "NRT means near-real-time source processing, not a guarantee of live or current status.",
            "Absence of detections does not establish absence of fire.",
            "Detection counts depend on satellite coverage, observation conditions and source processing.",
            "SP and NRT periods and processing characteristics are not directly equivalent.",
            "This product is evidence aggregation, not a trained ML model or a future-fire prediction.",
        ],
    }
    records = [
        json_clean(record)
        for record in grid.to_dict(orient="records")
    ]
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            {"metadata": metadata, "records": records},
            f, ensure_ascii=False, allow_nan=False,
        )

    # GeoJSON uses analytical 5 km cell polygons, not point detections.
    features = []
    for row in grid.to_dict(orient="records"):
        properties = {
            key: json_clean(value)
            for key, value in row.items()
            if key not in {
                "grid_center_x_m", "grid_center_y_m",
                "grid_center_longitude", "grid_center_latitude",
            }
        }
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    project_grid_polygon(int(row["grid_x"]), int(row["grid_y"]))
                ],
            },
            "properties": properties,
        })

    geojson = {
        "type": "FeatureCollection",
        "name": "VanDrishti_Uttarakhand_FIRMS_5km_Grid_Evidence",
        "crs": {"type": "name", "properties": {"name": OUTPUT_CRS}},
        "metadata": metadata,
        "features": features,
    }
    with OUT_GEOJSON.open("w", encoding="utf-8") as f:
        json.dump(geojson, f, ensure_ascii=False, allow_nan=False)

    # Validation report records measured values from the actual inputs.
    checks = {
        "grid_ids_unique": bool(grid["grid_id"].is_unique),
        "grid_records_match_unique_ids": len(grid) == grid["grid_id"].nunique(),
        "sp_totals_match_monthly_summary": grid_sp_total == monthly_sp_total,
        "nrt_totals_match_monthly_summary": grid_nrt_total == monthly_nrt_total,
        "coordinates_finite": bool(
            __import__("numpy").isfinite(
                grid[["grid_center_longitude", "grid_center_latitude"]].to_numpy(dtype=float)
            ).all()
        ),
        "coordinate_longitude_range_valid": bool(
            grid["grid_center_longitude"].between(-180, 180).all()
        ),
        "coordinate_latitude_range_valid": bool(
            grid["grid_center_latitude"].between(-90, 90).all()
        ),
        "geojson_feature_count_matches_grid": len(features) == len(grid),
        "recurrence_sources_recognized": set(recurrence["data_source"].unique())
            .issubset({SOURCE_SP, SOURCE_NRT}),
    }

    if not all(checks.values()):
        raise RuntimeError(f"One or more validation checks failed: {checks}")

    lines = [
        "VANDRISHTI AI - FIRMS FIRE INTELLIGENCE OUTPUT VALIDATION",
        "=" * 68,
        f"Generated UTC: {metadata['generated_utc']}",
        f"Grid records: {len(grid)}",
        f"Grid size: {GRID_SIZE_M} m",
        f"Grid CRS: {SOURCE_CRS}",
        f"Coordinate CRS: {OUTPUT_CRS}",
        f"SP observation total: {grid_sp_total}",
        f"NRT observation total: {grid_nrt_total}",
        f"Monthly summary SP total: {monthly_sp_total}",
        f"Monthly summary NRT total: {monthly_nrt_total}",
        "",
        "Source month coverage:",
        json.dumps(metadata["source_periods"], indent=2),
        "",
        "Evidence categories:",
        grid["evidence_category"].value_counts(dropna=False).to_string(),
        "",
        "Validation checks:",
    ]
    lines.extend(f"{name}: {'PASS' if passed else 'FAIL'}"
                 for name, passed in checks.items())
    lines.extend([
        "",
        "Interpretation warning:",
        "VIIRS thermal detections are not verified fire incidents or fire-risk predictions.",
        "Grid coordinates/polygons represent 5 km analytical cells, not detection points.",
        "",
        "Outputs:",
        str(OUT_CSV),
        str(OUT_JSON),
        str(OUT_GEOJSON),
        str(OUT_VALIDATION),
    ])
    OUT_VALIDATION.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
