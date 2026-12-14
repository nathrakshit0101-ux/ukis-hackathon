
"""
VANDRISHTI AI
PATCH-TO-GRID HISTORICAL FIRE EVIDENCE ASSOCIATION

Associates Sentinel-2 forest-change candidate patches with
historical and recent FIRMS evidence in 5 km grid cells.

Dependencies:
    pandas
    shapely
    pyproj

This is spatial evidence association, not fire-risk prediction.
"""

import csv
import json
import os

import pandas as pd
from pyproj import Transformer
from shapely.geometry import shape, box
from shapely.ops import transform


BASE = "intelligence/data"

GRID_FILE = os.path.join(
    BASE, "processed",
    "firms_uttarakhand_fire_intelligence.csv"
)

PATCH_FILE = os.path.join(
    BASE, "processed", "forest_health",
    "connected_patches",
    "forest_change_large_patches_4_neighbour.geojson"
)

OUTPUT_DIR = os.path.join(
    BASE, "processed", "integrated_intelligence"
)

REPORT_DIR = "intelligence/reports"

PAIR_OUTPUT = os.path.join(
    OUTPUT_DIR, "forest_patch_historical_grid_associations.csv"
)

SUMMARY_OUTPUT = os.path.join(
    OUTPUT_DIR, "forest_patch_historical_evidence_summary.csv"
)

REPORT_OUTPUT = os.path.join(
    REPORT_DIR, "patch_grid_evidence_association_validation.txt"
)

GRID_CRS = "EPSG:32644"
GRID_SIZE = 5000


def ensure_directories():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)


def load_grid():
    df = pd.read_csv(GRID_FILE)

    required = {
        "grid_id",
        "grid_x",
        "grid_y",
        "grid_center_x_m",
        "grid_center_y_m",
        "grid_size_m",
        "grid_crs",
        "sp_total_observations",
        "nrt_total_observations",
        "sp_detected_month_count",
        "nrt_detected_month_count",
        "sp_high_confidence_observations",
        "nrt_high_confidence_observations",
        "sp_night_observations",
        "nrt_night_observations",
        "historical_sp_detection",
        "recent_nrt_detection",
        "evidence_category",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required grid columns: {sorted(missing)}"
        )

    if df["grid_id"].duplicated().any():
        raise ValueError("Duplicate grid IDs found.")

    if set(df["grid_crs"].dropna()) != {GRID_CRS}:
        raise ValueError("Unexpected grid CRS.")

    if set(df["grid_size_m"].dropna().astype(float)) != {
        float(GRID_SIZE)
    }:
        raise ValueError("Unexpected grid size.")

    return df


def reconstruct_grid_geometries(df):
    records = []

    for row in df.to_dict("records"):
        x = int(row["grid_x"])
        y = int(row["grid_y"])

        min_x = x * GRID_SIZE
        min_y = y * GRID_SIZE

        max_x = min_x + GRID_SIZE
        max_y = min_y + GRID_SIZE

        expected_center_x = min_x + GRID_SIZE / 2
        expected_center_y = min_y + GRID_SIZE / 2

        if (
            abs(expected_center_x - float(row["grid_center_x_m"])) > 0.01
            or abs(expected_center_y - float(row["grid_center_y_m"])) > 0.01
        ):
            raise ValueError(
                f"Grid geometry mismatch: {row['grid_id']}"
            )

        records.append({
            **row,
            "geometry": box(min_x, min_y, max_x, max_y)
        })

    return records


def load_patches():
    with open(PATCH_FILE, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    if geojson.get("type") != "FeatureCollection":
        raise ValueError("Patch input is not a GeoJSON FeatureCollection.")

    features = geojson.get("features", [])

    if not features:
        raise ValueError("Patch GeoJSON is empty.")

    to_utm44 = Transformer.from_crs(
        "EPSG:4326",
        GRID_CRS,
        always_xy=True
    )

    patches = []
    seen_ids = set()

    for feature in features:
        properties = feature.get("properties") or {}

        required = {
            "tile",
            "patch_id",
            "area_hectares",
            "screening_category"
        }

        missing = required - set(properties)

        if missing:
            raise ValueError(
                f"Missing patch properties: {sorted(missing)}"
            )

        tile = str(properties["tile"])
        patch_id = str(properties["patch_id"])

        key = (tile, patch_id)

        if key in seen_ids:
            raise ValueError(f"Duplicate patch identifier: {key}")

        seen_ids.add(key)

        geometry = shape(feature["geometry"])

        if geometry.is_empty:
            raise ValueError(f"Empty geometry: {key}")

        if not geometry.is_valid:
            raise ValueError(f"Invalid geometry: {key}")

        geometry_utm44 = transform(
            to_utm44.transform,
            geometry
        )

        patches.append({
            "tile": tile,
            "patch_id": patch_id,
            "area_hectares": float(properties["area_hectares"]),
            "screening_category": properties["screening_category"],
            "geometry": geometry_utm44
        })

    return patches


def associate_patches_with_grids(patches, grids):
    results = []

    # Build a simple spatial index using grid bounding boxes.
    # Only nearby cells are tested against each patch.
    grid_by_id = {
        str(grid["grid_id"]): grid
        for grid in grids
    }

    for patch_number, patch in enumerate(patches, start=1):
        geometry = patch["geometry"]
        min_x, min_y, max_x, max_y = geometry.bounds

        min_grid_x = int(min_x // GRID_SIZE)
        max_grid_x = int(max_x // GRID_SIZE)
        min_grid_y = int(min_y // GRID_SIZE)
        max_grid_y = int(max_y // GRID_SIZE)

        for grid_x in range(min_grid_x, max_grid_x + 1):
            for grid_y in range(min_grid_y, max_grid_y + 1):
                grid_id = f"{grid_x}_{grid_y}"
                grid = grid_by_id.get(grid_id)

                if grid is None:
                    continue

                grid_geometry = grid["geometry"]

                if not geometry.intersects(grid_geometry):
                    continue

                intersection = geometry.intersection(grid_geometry)

                if intersection.is_empty:
                    continue

                overlap_area_m2 = intersection.area

                if overlap_area_m2 <= 0:
                    continue

                patch_area_m2 = geometry.area

                results.append({
                    "tile": patch["tile"],
                    "patch_id": patch["patch_id"],
                    "screening_category": patch["screening_category"],
                    "patch_area_hectares": patch["area_hectares"],
                    "grid_id": grid_id,
                    "overlap_area_hectares": overlap_area_m2 / 10000,
                    "overlap_fraction_of_patch":
                        overlap_area_m2 / patch_area_m2
                        if patch_area_m2 > 0 else 0,
                    "sp_total_observations":
                        grid["sp_total_observations"],
                    "nrt_total_observations":
                        grid["nrt_total_observations"],
                    "sp_detected_month_count":
                        grid["sp_detected_month_count"],
                    "nrt_detected_month_count":
                        grid["nrt_detected_month_count"],
                    "sp_high_confidence_observations":
                        grid["sp_high_confidence_observations"],
                    "nrt_high_confidence_observations":
                        grid["nrt_high_confidence_observations"],
                    "sp_night_observations":
                        grid["sp_night_observations"],
                    "nrt_night_observations":
                        grid["nrt_night_observations"],
                    "historical_sp_detection":
                        grid["historical_sp_detection"],
                    "recent_nrt_detection":
                        grid["recent_nrt_detection"],
                    "evidence_category":
                        grid["evidence_category"],
                    "interpretation":
                        "Spatially overlapping grid-level satellite thermal evidence; "
                        "not a verified fire incident or confirmed forest damage."
                })

        if patch_number % 25 == 0:
            print(
                f"Processed patches: {patch_number}/{len(patches)}"
            )

    return pd.DataFrame(results)


def build_patch_summary(patches, associations):
    rows = []

    grouped = {}

    if not associations.empty:
        grouped = {
            key: group
            for key, group in associations.groupby(
                ["tile", "patch_id"]
            )
        }

    for patch in patches:
        key = (patch["tile"], patch["patch_id"])
        group = grouped.get(key)

        if group is None or group.empty:
            rows.append({
                "tile": patch["tile"],
                "patch_id": patch["patch_id"],
                "area_hectares": patch["area_hectares"],
                "screening_category": patch["screening_category"],
                "overlapping_grid_cells": 0,
                "sp_grid_observations": 0,
                "nrt_grid_observations": 0,
                "sp_grid_months_sum": 0,
                "nrt_grid_months_sum": 0,
                "overlap_area_hectares": 0,
                "historical_sp_overlap": False,
                "recent_nrt_overlap": False,
                "evidence_interpretation":
                    "No positive-area overlap with an available FIRMS grid cell."
            })
            continue

        rows.append({
            "tile": patch["tile"],
            "patch_id": patch["patch_id"],
            "area_hectares": patch["area_hectares"],
            "screening_category": patch["screening_category"],
            "overlapping_grid_cells": group["grid_id"].nunique(),
            "sp_grid_observations":
                pd.to_numeric(
                    group["sp_total_observations"],
                    errors="coerce"
                ).fillna(0).sum(),
            "nrt_grid_observations":
                pd.to_numeric(
                    group["nrt_total_observations"],
                    errors="coerce"
                ).fillna(0).sum(),
            "sp_grid_months_sum":
                pd.to_numeric(
                    group["sp_detected_month_count"],
                    errors="coerce"
                ).fillna(0).sum(),
            "nrt_grid_months_sum":
                pd.to_numeric(
                    group["nrt_detected_month_count"],
                    errors="coerce"
                ).fillna(0).sum(),
            "overlap_area_hectares":
                group["overlap_area_hectares"].sum(),
            "historical_sp_overlap":
                group["historical_sp_detection"].astype(str)
                .str.lower().eq("true").any(),
            "recent_nrt_overlap":
                group["recent_nrt_detection"].astype(str)
                .str.lower().eq("true").any(),
            "evidence_interpretation":
                "Overlapping 5 km grid-cell thermal evidence; "
                "grid counts are contextual and are not patch-specific "
                "detection counts."
        })

    return pd.DataFrame(rows)


def write_report(grid, patches, associations, summary):
    checks = {
        "All grid cells have unique IDs":
            pd.Series([g["grid_id"] for g in grid]).is_unique,
        "All grid cells use EPSG:32644":
            all(g["grid_crs"] == GRID_CRS for g in grid),
        "All 216 candidate patches loaded":
            len(patches) == 216,
        "Patch identifiers are unique":
            len({
                (p["tile"], p["patch_id"])
                for p in patches
            }) == len(patches),
        "Every patch appears in summary":
            len(summary) == len(patches),
        "All association grid IDs are known":
            set(associations["grid_id"]).issubset(
                {str(g["grid_id"]) for g in grid}
            ) if not associations.empty else True,
        "All overlap areas are positive":
            (associations["overlap_area_hectares"] > 0).all()
            if not associations.empty else True,
        "All overlap fractions are within valid range":
            (
                (associations["overlap_fraction_of_patch"] > 0)
                & (associations["overlap_fraction_of_patch"] <= 1.000001)
            ).all() if not associations.empty else True,
    }

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("PATCH-TO-GRID HISTORICAL EVIDENCE ASSOCIATION\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Grid cells: {len(grid):,}\n")
        f.write(f"Candidate patches: {len(patches):,}\n")
        f.write(f"Patch-grid associations: {len(associations):,}\n")

        f.write(
            "Patches with positive-area grid overlap: "
            f"{(summary['overlapping_grid_cells'] > 0).sum():,}\n"
        )

        f.write(
            "Patches overlapping historical SP evidence: "
            f"{summary['historical_sp_overlap'].sum():,}\n"
        )

        f.write(
            "Patches overlapping recent NRT evidence: "
            f"{summary['recent_nrt_overlap'].sum():,}\n\n"
        )

        f.write("VALIDATION CHECKS\n")
        f.write("-" * 70 + "\n")

        for name, passed in checks.items():
            f.write(
                f"{name}: {'PASS' if passed else 'FAIL'}\n"
            )

        f.write(
            "\nINTERPRETATION LIMITATIONS\n"
            "- Grid-cell counts are contextual, not patch-specific.\n"
            "- Spatial overlap does not establish fire causation.\n"
            "- FIRMS detections are not independently verified fires.\n"
            "- Sentinel-2 spectral changes are not confirmed damage.\n"
            "- This output is not a fire-risk prediction.\n"
        )

    if not all(checks.values()):
        raise RuntimeError(
            "Validation failed. Inspect the validation report."
        )

    return checks


def main():
    ensure_directories()

    print("Loading historical FIRMS grid evidence...")
    grid_data = load_grid()
    grids = reconstruct_grid_geometries(grid_data)

    print("Loading and projecting forest-change patches...")
    patches = load_patches()

    print("Calculating patch-grid spatial intersections...")
    associations = associate_patches_with_grids(
        patches, grids
    )

    print("Building patch-level historical evidence summary...")
    summary = build_patch_summary(
        patches, associations
    )

    associations.to_csv(
        PAIR_OUTPUT, index=False
    )

    summary.to_csv(
        SUMMARY_OUTPUT, index=False
    )

    checks = write_report(
        grids, patches, associations, summary
    )

    print("\n" + "=" * 70)
    print("PATCH-TO-GRID ASSOCIATION COMPLETE")
    print("=" * 70)

    print("Grid cells:", len(grids))
    print("Candidate patches:", len(patches))
    print("Patch-grid associations:", len(associations))

    print(
        "Patches with overlapping grid evidence:",
        int((summary["overlapping_grid_cells"] > 0).sum())
    )

    print(
        "Patches with historical SP overlap:",
        int(summary["historical_sp_overlap"].sum())
    )

    print(
        "Patches with recent NRT overlap:",
        int(summary["recent_nrt_overlap"].sum())
    )

    print("\nValidation:")
    for name, passed in checks.items():
        print(("PASS" if passed else "FAIL") + ":", name)

    print("\nOutputs:")
    print(PAIR_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(REPORT_OUTPUT)


if __name__ == "__main__":
    main()
