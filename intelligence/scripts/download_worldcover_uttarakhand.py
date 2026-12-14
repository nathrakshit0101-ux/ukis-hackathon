
import json
from pathlib import Path
from collections import Counter

import numpy as np
import rasterio

from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window, transform as window_transform

from shapely.geometry import shape, mapping, box
from shapely.ops import unary_union


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = BASE_DIR / "data/raw/uttarakhand_boundary.geojson"

OUTPUT_DIR = BASE_DIR / "data/processed/worldcover"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/"
)

TILES = [
    ("N27E075", 75, 27),
    ("N27E078", 78, 27),
    ("N30E075", 75, 30),
    ("N30E078", 78, 30),
]

NODATA = 0
BLOCK_ROWS = 512


# ---------------------------------------------------------
# LOAD STATE BOUNDARY
# ---------------------------------------------------------

print("=" * 60)
print("ESA WORLDCOVER 2021 - BLOCK-WISE EXTRACTION")
print("=" * 60)

with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
    boundary_data = json.load(file)

boundary = unary_union([
    shape(feature["geometry"])
    for feature in boundary_data["features"]
])

boundary = boundary.buffer(0)

if boundary.is_empty:
    raise RuntimeError("Uttarakhand boundary is empty.")

print("Boundary loaded.")
print("Boundary bounds:", boundary.bounds)


# ---------------------------------------------------------
# PROCESS TILES IN SMALL ROW BLOCKS
# ---------------------------------------------------------

total_class_counts = Counter()
total_valid_pixels = 0
processed_tiles = 0

for tile_name, west, south in TILES:

    east = west + 3
    north = south + 3

    tile_geometry = box(west, south, east, north)
    intersection = boundary.intersection(tile_geometry)

    if intersection.is_empty:
        print(f"\nSkipping {tile_name}: no boundary intersection.")
        continue

    filename = (
        f"ESA_WorldCover_10m_2021_v200_"
        f"{tile_name}_Map.tif"
    )

    url = BASE_URL + filename

    output_path = OUTPUT_DIR / (
        f"WorldCover_2021_{tile_name}_Uttarakhand.tif"
    )

    print("\n" + "-" * 55)
    print("Processing:", tile_name)
    print("Opening remote COG...")

    tile_class_counts = Counter()
    tile_valid_pixels = 0

    with rasterio.open(url) as src:

        if src.crs.to_epsg() != 4326:
            raise RuntimeError(
                f"Unexpected CRS for {tile_name}: {src.crs}"
            )

        if src.count != 1 or src.dtypes[0] != "uint8":
            raise RuntimeError(
                f"Unexpected raster structure for {tile_name}."
            )

        window = geometry_window(
            src,
            [mapping(intersection)]
        )

        window = window.intersection(
            Window(0, 0, src.width, src.height)
        )

        window = window.round_offsets().round_lengths()

        width = int(window.width)
        height = int(window.height)

        output_transform = window_transform(
            window,
            src.transform
        )

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "uint8",
            "crs": src.crs,
            "transform": output_transform,
            "nodata": NODATA,
            "compress": "deflate",
            "tiled": True
        }

        print("Source window:", window)
        print("Output dimensions:", width, "x", height)
        print("Processing in blocks of", BLOCK_ROWS, "rows...")

        # Write the output incrementally so the entire tile
        # does not need to remain in memory.
        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            for row_start in range(0, height, BLOCK_ROWS):

                block_height = min(
                    BLOCK_ROWS,
                    height - row_start
                )

                block_window = Window(
                    window.col_off,
                    window.row_off + row_start,
                    width,
                    block_height
                )

                data = src.read(
                    1,
                    window=block_window
                )

                block_transform = window_transform(
                    block_window,
                    src.transform
                )

                inside_boundary = geometry_mask(
                    [mapping(intersection)],
                    out_shape=data.shape,
                    transform=block_transform,
                    invert=True
                )

                # Exclude pixels outside the state boundary.
                data[~inside_boundary] = NODATA

                valid = data != NODATA

                if valid.any():

                    class_values = data[valid]

                    if class_values.max() > 100:
                        raise RuntimeError(
                            f"Unexpected class value in {tile_name}."
                        )

                    # Count classes without converting pixels
                    # into a large Python list.
                    counts = np.bincount(
                        class_values,
                        minlength=101
                    )

                    for class_code in np.flatnonzero(counts):
                        tile_class_counts[int(class_code)] += int(
                            counts[class_code]
                        )

                    tile_valid_pixels += int(valid.sum())

                dst.write(
                    data,
                    1,
                    window=Window(
                        0,
                        row_start,
                        width,
                        block_height
                    )
                )

            dst.set_band_description(
                1,
                "ESA WorldCover 2021 land-cover class"
            )

            dst.update_tags(
                source="ESA WorldCover 2021 v200",
                tile=tile_name,
                resolution="10 m nominal",
                original_class_values="Preserved",
                forest_mask_applied="false"
            )

    total_class_counts.update(tile_class_counts)
    total_valid_pixels += tile_valid_pixels
    processed_tiles += 1

    print("Valid pixels inside boundary:", f"{tile_valid_pixels:,}")
    print("Class counts:")

    for class_code, count in sorted(tile_class_counts.items()):
        print(f"  Class {class_code}: {count:,}")

    print("Saved:", output_path)


# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("WORLDCOVER EXTRACTION SUMMARY")
print("=" * 60)

print("Tiles processed:", processed_tiles)
print("Total valid pixels:", f"{total_valid_pixels:,}")

print("\nCombined class counts:")

for class_code, count in sorted(total_class_counts.items()):
    print(f"Class {class_code}: {count:,}")

print("\nESA WorldCover extraction complete.")
print("Output directory:", OUTPUT_DIR)
print("Source year: 2021")
print("Forest mask applied: NO")
