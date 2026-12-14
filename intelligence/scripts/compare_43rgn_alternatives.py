
import json
from collections import Counter

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds, intersection
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from pystac_client import Client
import planetary_computer


SCENE_IDS = [
    "S2A_MSIL2A_20261201T053231_R105_T43RGN_20261201T102105",
    "S2B_MSIL2A_20261204T053219_R105_T43RGN_20261204T073420",
]

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"

INVALID_SCL = [0, 1, 3, 7, 8, 9, 10, 11]


def inspect_scene(item, boundary):
    item = planetary_computer.sign(item)

    result = {
        "scene_id": item.id,
        "datetime": item.datetime.isoformat() if item.datetime else None,
        "cloud_cover_percent": item.properties.get("eo:cloud_cover"),
        "bands": {},
    }

    band_data = {}

    for band in ["B04", "B08", "B11", "B12", "SCL"]:
        with rasterio.open(item.assets[band].href) as src:
            projected = transform_geom(
                "EPSG:4326",
                src.crs,
                mapping(boundary),
            )

            requested = from_bounds(
                *rasterio.features.bounds(projected),
                transform=src.transform,
            )

            window = intersection(
                requested,
                rasterio.windows.Window(
                    0, 0, src.width, src.height
                ),
            ).round_offsets().round_lengths()

            data = src.read(1, window=window, masked=True)
            inside = geometry_mask(
                [projected],
                out_shape=data.shape,
                transform=src.window_transform(window),
                invert=True,
            )

            values = np.asarray(data.data)
            valid = (
                inside
                & ~np.ma.getmaskarray(data)
                & (values != 0)
            )

            band_data[band] = {
                "values": values,
                "inside": inside,
                "valid": valid,
                "inside_count": int(inside.sum()),
                "valid_count": int(valid.sum()),
            }

            record = {
                "pixels_inside_boundary": int(inside.sum()),
                "valid_nonzero_pixels": int(valid.sum()),
                "valid_percent": (
                    round(100 * valid.sum() / inside.sum(), 4)
                    if inside.sum() else None
                ),
            }

            if band == "SCL":
                histogram = Counter(values[inside].tolist())
                record["scl_histogram"] = {
                    str(int(k)): int(v)
                    for k, v in sorted(histogram.items())
                }

            result["bands"][band] = record

    # All bands are on the same 20 m grid after the 10 m bands
    # are aggregated by pairs of pixels in each direction.
    # For this initial screening, assess the 20 m bands and SCL.
    common = (
        band_data["B11"]["valid"]
        & band_data["B12"]["valid"]
        & band_data["SCL"]["valid"]
        & ~np.isin(
            band_data["SCL"]["values"],
            INVALID_SCL,
        )
    )

    scl = band_data["SCL"]["values"]
    inside = band_data["SCL"]["inside"]

    result["20m_screening"] = {
        "pixels_inside_boundary": int(inside.sum()),
        "valid_b11_b12_and_clear_scl_pixels": int(common.sum()),
        "clear_valid_percent": (
            round(100 * common.sum() / inside.sum(), 4)
            if inside.sum() else None
        ),
        "clear_scl_class_histogram": {
            str(int(k)): int(v)
            for k, v in sorted(
                Counter(scl[common].tolist()).items()
            )
        },
    }

    return result


def main():
    with open(BOUNDARY_FILE, encoding="utf-8") as f:
        boundary_data = json.load(f)

    boundary = unary_union([
        shape(feature["geometry"])
        for feature in boundary_data["features"]
        if feature.get("geometry")
    ])

    catalog = Client.open(CATALOG_URL)
    results = []

    for scene_id in SCENE_IDS:
        print("\nInspecting:", scene_id)

        items = list(
            catalog.search(
                collections=["sentinel-2-l2a"],
                ids=[scene_id],
            ).items()
        )

        if len(items) != 1:
            raise RuntimeError(
                f"{scene_id}: expected one STAC item, found {len(items)}"
            )

        result = inspect_scene(items[0], boundary)
        results.append(result)
        print(json.dumps(result, indent=2))

    output = {
        "purpose": "Alternative scene screening; not production processing",
        "results": results,
        "production_outputs_modified": False,
    }

    path = (
        "intelligence/reports/"
        "sentinel2_43rgn_alternative_overlap_comparison.json"
    )

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
