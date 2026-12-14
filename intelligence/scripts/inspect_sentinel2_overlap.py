
import json
from collections import Counter

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import intersection
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from pystac_client import Client
import planetary_computer


SCENE_ID = "S2B_MSIL2A_20261201T052159_R062_T43RGN_20261201T090052"
CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"
BANDS = ["B04", "B08", "B11", "B12", "SCL"]


def main():
    with open(BOUNDARY_FILE, encoding="utf-8") as f:
        boundary_data = json.load(f)

    geometries = [
        shape(feature["geometry"])
        for feature in boundary_data["features"]
        if feature.get("geometry")
    ]
    boundary = unary_union(geometries)

    catalog = Client.open(CATALOG_URL)
    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            ids=[SCENE_ID],
        ).items()
    )

    if len(items) != 1:
        raise RuntimeError(f"Expected one scene, found {len(items)}")

    item = planetary_computer.sign(items[0])

    results = {
        "scene_id": item.id,
        "boundary_file": BOUNDARY_FILE,
        "bands": {},
    }

    print("=" * 70)
    print("SENTINEL-2 UTTARAKHAND OVERLAP INSPECTION")
    print("=" * 70)
    print("Scene:", item.id)

    for band in BANDS:
        print(f"\nInspecting {band}...")

        asset = item.assets[band]

        with rasterio.open(asset.href) as src:
            projected_geometry = transform_geom(
                "EPSG:4326",
                src.crs,
                mapping(boundary),
            )

            from rasterio.features import bounds as geometry_bounds
            from rasterio.windows import from_bounds

            geom_bounds = geometry_bounds(projected_geometry)
            requested_window = from_bounds(
                *geom_bounds,
                transform=src.transform,
            )

            window = intersection(
                requested_window,
                rasterio.windows.Window(
                    0, 0, src.width, src.height
                ),
            )

            window = window.round_offsets().round_lengths()

            data = src.read(1, window=window, masked=True)
            inside = geometry_mask(
                [projected_geometry],
                out_shape=data.shape,
                transform=src.window_transform(window),
                invert=True,
                all_touched=False,
            )

            values = np.asarray(data.data)
            valid = inside & ~np.ma.getmaskarray(data) & (values != 0)

            inside_count = int(inside.sum())
            valid_count = int(valid.sum())

            record = {
                "crs": str(src.crs),
                "overlap_window": [
                    int(window.col_off),
                    int(window.row_off),
                    int(window.width),
                    int(window.height),
                ],
                "pixels_inside_boundary": inside_count,
                "valid_nonzero_pixels_inside_boundary": valid_count,
                "valid_percentage_inside_boundary": (
                    100.0 * valid_count / inside_count
                    if inside_count else None
                ),
                "valid_value_min": (
                    float(values[valid].min()) if valid_count else None
                ),
                "valid_value_max": (
                    float(values[valid].max()) if valid_count else None
                ),
            }

            if band == "SCL" and inside_count:
                record["scl_histogram_inside_boundary"] = {
                    str(int(k)): int(v)
                    for k, v in Counter(values[inside]).items()
                }

            results["bands"][band] = record
            print(json.dumps(record, indent=2))

    output = (
        "intelligence/reports/"
        "sentinel2_43RGN_overlap_inspection.json"
    )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nSaved:", output)
    print("No production outputs modified.")


if __name__ == "__main__":
    main()
