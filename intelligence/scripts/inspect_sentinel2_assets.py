
import json
import traceback

import numpy as np
import rasterio
from pystac_client import Client
import planetary_computer


SCENE_ID = "S2B_MSIL2A_20261201T052159_R062_T43RGN_20261201T090052"
COLLECTION = "sentinel-2-l2a"
ASSET_KEYS = ["B04", "B08", "B11", "B12", "SCL"]

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def inspect_asset(key, asset):
    result = {
        "asset_key": key,
        "href": asset.href.split("?")[0],
    }

    try:
        with rasterio.open(asset.href) as src:
            result["raster"] = {
                "driver": src.driver,
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "dtype": str(src.dtypes[0]),
                "crs": str(src.crs),
                "nodata": src.nodata,
                "block_shapes": [list(x) for x in src.block_shapes],
                "bounds": list(src.bounds),
            }

            # Sample the complete raster at reduced resolution.
            sample = src.read(
                1,
                out_shape=(256, 256),
                masked=True,
                resampling=rasterio.enums.Resampling.nearest,
            )

            values = sample.compressed()

            result["sample"] = {
                "sample_pixels": int(sample.size),
                "valid_pixels": int(values.size),
                "minimum": (
                    float(values.min()) if values.size else None
                ),
                "maximum": (
                    float(values.max()) if values.size else None
                ),
                "unique_values_first_30": (
                    np.unique(values)[:30].tolist()
                    if values.size else []
                ),
                "zero_pixels": int(np.count_nonzero(values == 0)),
            }

            # Also inspect a small native-resolution window.
            window = rasterio.windows.Window(
                0, 0, min(256, src.width), min(256, src.height)
            )
            native = src.read(1, window=window, masked=True)
            native_values = native.compressed()

            result["native_window"] = {
                "valid_pixels": int(native_values.size),
                "minimum": (
                    float(native_values.min())
                    if native_values.size else None
                ),
                "maximum": (
                    float(native_values.max())
                    if native_values.size else None
                ),
            }

    except Exception as exc:
        result["open_or_read_error"] = repr(exc)
        result["traceback"] = traceback.format_exc()

    return result


def main():
    print("=" * 70)
    print("SENTINEL-2 ORIGINAL ASSET INSPECTION")
    print("=" * 70)

    catalog = Client.open(CATALOG_URL)

    matches = list(
        catalog.search(
            collections=[COLLECTION],
            ids=[SCENE_ID],
        ).items()
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one STAC item; found {len(matches)}"
        )

    item = planetary_computer.sign(matches[0])

    print("Scene:", item.id)
    print("Datetime:", item.datetime)
    print("Asset keys:", sorted(item.assets.keys()))

    results = {
        "scene_id": item.id,
        "datetime": item.datetime.isoformat() if item.datetime else None,
        "assets": {},
    }

    for key in ASSET_KEYS:
        print(f"\nInspecting {key}...")

        if key not in item.assets:
            results["assets"][key] = {
                "error": "Asset key not present in STAC item",
                "available_keys": sorted(item.assets.keys()),
            }
            print("ASSET KEY MISSING")
            continue

        asset = item.assets[key]
        results["assets"][key] = inspect_asset(key, asset)

        print(json.dumps(results["assets"][key], indent=2))

    output = (
        "intelligence/reports/"
        "sentinel2_43RGN_original_asset_inspection.json"
    )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print("\nSaved:", output)
    print("Inspection only; production outputs were not modified.")


if __name__ == "__main__":
    main()
