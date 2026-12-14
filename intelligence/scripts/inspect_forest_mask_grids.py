
from pathlib import Path

import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]

WORLDCOVER_DIR = BASE_DIR / "data" / "processed" / "worldcover"
SENTINEL_DIR = BASE_DIR / "data" / "processed" / "sentinel2"

SENTINEL_FILE = (
    SENTINEL_DIR /
    "S2_2026-10_43RGN_indices_20m_validated.tif"
)

TILES = [
    "N27E075",
    "N27E078",
    "N30E075",
    "N30E078",
]

print("=" * 65)
print("FOREST MASK GRID ALIGNMENT INSPECTION")
print("=" * 65)

print("\nWORLD COVER SOURCE RASTERS")

for tile in TILES:
    path = (
        WORLDCOVER_DIR /
        f"WorldCover_2021_{tile}_Uttarakhand.tif"
    )

    with rasterio.open(path) as src:
        print(f"\n{tile}")
        print(f"  CRS: {src.crs}")
        print(f"  Dimensions: {src.width} x {src.height}")
        print(f"  Resolution: {src.res}")
        print(f"  Bounds: {src.bounds}")
        print(f"  Transform: {src.transform}")

print("\n" + "-" * 65)
print("SENTINEL-2 TARGET RASTER")

if not SENTINEL_FILE.exists():
    raise FileNotFoundError(
        f"Sentinel-2 output not found: {SENTINEL_FILE}"
    )

with rasterio.open(SENTINEL_FILE) as src:
    print(f"  File: {SENTINEL_FILE.name}")
    print(f"  CRS: {src.crs}")
    print(f"  Dimensions: {src.width} x {src.height}")
    print(f"  Resolution: {src.res}")
    print(f"  Bounds: {src.bounds}")
    print(f"  Transform: {src.transform}")
    print(f"  NoData: {src.nodata}")
    print(f"  Bands: {src.count}")
    print(f"  Descriptions: {src.descriptions}")

print("\nGRID INSPECTION COMPLETE.")
