
import json
from pathlib import Path

import rasterio
from shapely.geometry import shape, box
from shapely.ops import unary_union

BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = BASE_DIR / "data/raw/uttarakhand_boundary.geojson"

BASE_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/"
)

CANDIDATE_TILES = [
    ("N27E075", 75, 27),
    ("N27E078", 78, 27),
    ("N30E075", 75, 30),
    ("N30E078", 78, 30),
]

print("=" * 60)
print("ESA WORLDCOVER 2021 TILE METADATA CHECK")
print("=" * 60)

with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
    boundary_data = json.load(file)

boundary = unary_union([
    shape(feature["geometry"])
    for feature in boundary_data["features"]
])

print("Boundary loaded.")
print("Boundary bounds:", boundary.bounds)

for tile_name, west, south in CANDIDATE_TILES:

    east = west + 3
    north = south + 3

    tile_geometry = box(west, south, east, north)

    if not boundary.intersects(tile_geometry):
        print(f"\n{tile_name}: Does not intersect boundary.")
        continue

    filename = (
        f"ESA_WorldCover_10m_2021_v200_"
        f"{tile_name}_Map.tif"
    )

    url = BASE_URL + filename

    print("\n" + "-" * 50)
    print("Tile:", tile_name)
    print("Expected bounds:", (west, south, east, north))
    print("URL:", url)

    try:
        with rasterio.open(url) as src:

            print("CRS:", src.crs)
            print("Dimensions:", src.width, "x", src.height)
            print("Resolution:", src.res)
            print("Bounds:", src.bounds)
            print("Band count:", src.count)
            print("Data type:", src.dtypes)
            print("NoData:", src.nodata)

            if src.crs.to_epsg() != 4326:
                raise RuntimeError(
                    "Unexpected CRS. Expected EPSG:4326."
                )

            if src.count != 1:
                raise RuntimeError(
                    "Unexpected band count for Map layer."
                )

            print("METADATA CHECK: PASSED")

    except Exception as error:
        print("METADATA CHECK: FAILED")
        print("Reason:", error)

print("\nTile metadata inspection complete.")
