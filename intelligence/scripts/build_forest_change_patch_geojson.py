
from pathlib import Path
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping


BASE_DIR = Path(__file__).resolve().parents[1]

PATCH_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "forest_health"
    / "connected_patches"
)

REPORT_DIR = BASE_DIR / "reports"

SCREENING = (
    PATCH_DIR / "four_neighbour_patch_screening.csv"
)

OUTPUT = (
    PATCH_DIR
    / "forest_change_large_patches_4_neighbour.geojson"
)

MIN_AREA_HA = 100.0

SELECTED_CATEGORIES = {
    "LARGE_COMPACT",
    "LARGE_IRREGULAR",
}


def discover_selected_tiles(selected):
    tiles = sorted(
        selected["tile"].dropna().astype(str).unique()
    )

    return tiles


def validate_geometry(geometry, tile, patch_id):
    if geometry is None:
        raise RuntimeError(
            f"{tile}/{patch_id}: missing geometry"
        )

    geom = shape(geometry)

    if geom.is_empty:
        raise RuntimeError(
            f"{tile}/{patch_id}: empty geometry"
        )

    if not geom.is_valid:
        raise RuntimeError(
            f"{tile}/{patch_id}: invalid geometry"
        )

    if geom.geom_type not in {
        "Polygon",
        "MultiPolygon",
    }:
        raise RuntimeError(
            f"{tile}/{patch_id}: unexpected geometry type "
            f"{geom.geom_type}"
        )

    return geom


def process_tile(tile, tile_df):
    print(f"\nProcessing {tile}...")

    raster_path = (
        PATCH_DIR
        / f"FourNeighbour_ThreeIndexDecline_PatchLabels_{tile}_20m.tif"
    )

    if not raster_path.exists():
        raise FileNotFoundError(
            f"Patch label raster missing: {raster_path}"
        )

    expected = {}

    for row in tile_df.itertuples(index=False):

        patch_id = int(row.patch_id)

        if patch_id in expected:
            raise RuntimeError(
                f"{tile}: duplicate selected patch ID {patch_id}"
            )

        expected[patch_id] = row

    expected_ids = set(expected)

    if not expected_ids:
        raise RuntimeError(
            f"{tile}: no selected patch IDs supplied"
        )

    features = []
    found_ids = set()

    with rasterio.open(raster_path) as src:

        if src.count != 1:
            raise RuntimeError(
                f"{tile}: expected a one-band patch-label raster"
            )

        if src.crs is None:
            raise RuntimeError(
                f"{tile}: raster CRS is missing"
            )

        labels = src.read(1)

        selected_ids = np.array(
            sorted(expected_ids),
            dtype=labels.dtype,
        )

        mask = np.isin(
            labels,
            selected_ids,
        )

        if not mask.any():
            raise RuntimeError(
                f"{tile}: no selected labels found in raster"
            )

        for geom, value in shapes(
            labels,
            mask=mask,
            transform=src.transform,
            connectivity=4,
        ):

            patch_id = int(value)

            if patch_id not in expected:
                raise RuntimeError(
                    f"{tile}: unexpected patch ID {patch_id}"
                )

            if patch_id in found_ids:
                raise RuntimeError(
                    f"{tile}: patch {patch_id} produced multiple polygons"
                )

            row = expected[patch_id]

            geom_4326 = transform_geom(
                src.crs,
                "EPSG:4326",
                geom,
                precision=7,
            )

            validated_geom = validate_geometry(
                geom_4326,
                tile,
                patch_id,
            )

            properties = {
                "patch_id": patch_id,
                "tile": tile,
                "area_hectares": float(row.area_hectares),
                "pixel_count": int(row.pixel_count),
                "screening_category": str(
                    row.screening_category
                ),
                "bbox_fill_ratio": float(
                    row.bbox_fill_ratio
                ),
                "aspect_ratio": float(
                    row.aspect_ratio
                ),
                "worldcover_reference_status": str(
                    row.worldcover_reference_status
                ),
                "connectivity": "4_NEIGHBOUR",
                "signal": "THREE_INDEX_SIMULTANEOUS_DECLINE",
                "interpretation": (
                    "SPECTRAL_CHANGE_CANDIDATE_NOT_CONFIRMED_DAMAGE"
                ),
            }

            features.append({
                "type": "Feature",
                "geometry": mapping(validated_geom),
                "properties": properties,
            })

            found_ids.add(patch_id)

        if found_ids != expected_ids:

            missing = expected_ids - found_ids
            unexpected = found_ids - expected_ids

            raise RuntimeError(
                f"{tile}: polygon ID mismatch; "
                f"missing={len(missing)}, "
                f"unexpected={len(unexpected)}"
            )

        expected_pixels = int(
            tile_df["pixel_count"].sum()
        )

        polygon_pixels = sum(
            feature["properties"]["pixel_count"]
            for feature in features
        )

        if polygon_pixels != expected_pixels:
            raise RuntimeError(
                f"{tile}: pixel accounting mismatch; "
                f"expected={expected_pixels}, "
                f"generated={polygon_pixels}"
            )

        raster_pixel_counts = np.bincount(
            labels.ravel().astype(np.int64),
            minlength=int(labels.max()) + 1,
        )

        for patch_id, row in expected.items():

            if patch_id >= len(raster_pixel_counts):
                raise RuntimeError(
                    f"{tile}: patch {patch_id} exceeds raster label range"
                )

            actual_pixels = int(
                raster_pixel_counts[patch_id]
            )

            expected_patch_pixels = int(
                row.pixel_count
            )

            if actual_pixels != expected_patch_pixels:
                raise RuntimeError(
                    f"{tile}: patch {patch_id} pixel mismatch; "
                    f"raster={actual_pixels}, "
                    f"CSV={expected_patch_pixels}"
                )

    expected_area = float(
        tile_df["area_hectares"].sum()
    )

    polygon_area = sum(
        feature["properties"]["area_hectares"]
        for feature in features
    )

    if not np.isclose(
        polygon_area,
        expected_area,
        rtol=0,
        atol=0.01,
    ):
        raise RuntimeError(
            f"{tile}: area attribute accounting mismatch"
        )

    summary = {
        "tile": tile,
        "expected_patches": len(expected_ids),
        "generated_polygons": len(features),
        "pixel_count": polygon_pixels,
        "area_hectares": polygon_area,
        "status": "PASS",
    }

    print(
        f"  Polygons: {len(features):,} | "
        f"Pixels: {polygon_pixels:,} | "
        f"Area: {polygon_area:,.2f} ha | PASS"
    )

    return features, summary


def main():

    print("=" * 68)
    print("VANDRISHTI AI - FOUR-NEIGHBOUR PATCH GEOJSON")
    print("=" * 68)

    if not SCREENING.exists():
        raise FileNotFoundError(SCREENING)

    df = pd.read_csv(SCREENING)

    required_columns = {
        "tile",
        "patch_id",
        "area_hectares",
        "pixel_count",
        "screening_category",
        "bbox_fill_ratio",
        "aspect_ratio",
        "worldcover_reference_status",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Screening CSV missing columns: {sorted(missing)}"
        )

    selected = df[
        (df["area_hectares"] >= MIN_AREA_HA)
        & df["screening_category"].isin(
            SELECTED_CATEGORIES
        )
    ].copy()

    if selected.empty:
        raise RuntimeError(
            "No qualifying patches found."
        )

    if selected[
        ["tile", "patch_id"]
    ].duplicated().any():
        raise RuntimeError(
            "Duplicate tile/patch ID pairs found in screening CSV."
        )

    if not np.isfinite(
        selected[
            [
                "area_hectares",
                "pixel_count",
                "bbox_fill_ratio",
                "aspect_ratio",
            ]
        ].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(
            "Non-finite selected patch attributes detected."
        )

    if (selected["pixel_count"] <= 0).any():
        raise RuntimeError(
            "Non-positive selected patch pixel count detected."
        )

    tiles = discover_selected_tiles(selected)

    print(
        f"Selected large candidate patches: {len(selected):,}"
    )

    print(
        f"Tiles containing selected patches: {len(tiles)}"
    )

    print(
        "Tiles:",
        ", ".join(tiles),
    )

    features = []
    validation = []
    failures = []

    for tile in tiles:

        tile_df = selected[
            selected["tile"] == tile
        ].copy()

        try:

            tile_features, tile_summary = process_tile(
                tile,
                tile_df,
            )

            features.extend(tile_features)
            validation.append(tile_summary)

        except Exception as exc:

            failures.append(
                f"{tile}: {type(exc).__name__}: {exc}"
            )

            print(
                f"  FAILED: {type(exc).__name__}: {exc}"
            )

    if failures:

        raise RuntimeError(
            "At least one tile failed. "
            "No GeoJSON exported.\n"
            + "\n".join(failures)
        )

    expected_total = len(selected)
    generated_total = len(features)

    if generated_total != expected_total:
        raise RuntimeError(
            f"Global polygon count mismatch: "
            f"expected={expected_total}, "
            f"generated={generated_total}"
        )

    expected_pixels = int(
        selected["pixel_count"].sum()
    )

    generated_pixels = sum(
        feature["properties"]["pixel_count"]
        for feature in features
    )

    if generated_pixels != expected_pixels:
        raise RuntimeError(
            "Global pixel accounting mismatch."
        )

    expected_area = float(
        selected["area_hectares"].sum()
    )

    generated_area = sum(
        feature["properties"]["area_hectares"]
        for feature in features
    )

    if not np.isclose(
        generated_area,
        expected_area,
        rtol=0,
        atol=0.01,
    ):
        raise RuntimeError(
            "Global area attribute accounting mismatch."
        )

    geojson = {
        "type": "FeatureCollection",
        "name": (
            "VanDrishti_FourNeighbour_Large_"
            "Forest_Change_Candidates"
        ),
        "crs": {
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:OGC:1.3:CRS84"
            },
        },
        "features": features,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            geojson,
            separators=(",", ":"),
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    report = [
        "=" * 68,
        "FOUR-NEIGHBOUR PATCH GEOJSON VALIDATION",
        "=" * 68,
        f"Selected candidate patches: {expected_total:,}",
        f"Generated polygons: {generated_total:,}",
        f"Successful tiles: {len(validation)}",
        f"Failed tiles: {len(failures)}",
        f"Total pixels: {generated_pixels:,}",
        f"Total candidate area: {generated_area:,.2f} ha",
        "",
        "TILE VALIDATION",
    ]

    for item in validation:

        report.append(
            f"{item['tile']}: "
            f"{item['generated_polygons']:,} polygons; "
            f"{item['pixel_count']:,} pixels; "
            f"{item['area_hectares']:,.2f} ha; PASS"
        )

    report.extend([
        "",
        f"Output: {OUTPUT}",
        "Geometry CRS: EPSG:4326",
        "Connectivity: 4-neighbour",
        "Geometry validation: PASS",
        "Patch ID validation: PASS",
        "Pixel accounting: PASS",
        "Area attribute accounting: PASS",
        "",
        "INTERPRETATION",
        "Polygons represent candidate spectral-change patches.",
        "They do not establish confirmed forest damage,",
        "deforestation, fire damage or tree mortality.",
        "Only patches inside the available WorldCover 2021",
        "tree-cover reference are represented.",
        "WorldCover 2021 is historical reference data,",
        "not 2026 ground truth.",
        "",
        "STATUS: PASS",
    ])

    report_path = (
        REPORT_DIR
        / "four_neighbour_patch_geojson_validation.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
