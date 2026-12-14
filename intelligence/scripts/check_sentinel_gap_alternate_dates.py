
import json

from pystac_client import Client
from shapely.geometry import shape
from shapely.ops import transform, unary_union
from pyproj import Transformer

BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"
GAP_FILE = "intelligence/data/interim/sentinel2_coverage_gaps.geojson"

with open(BOUNDARY_FILE, encoding="utf-8") as f:
    boundary = shape(json.load(f)["features"][0]["geometry"])

with open(GAP_FILE, encoding="utf-8") as f:
    gap_data = json.load(f)

gaps = [shape(feature["geometry"]) for feature in gap_data["features"]]
gap_union = unary_union(gaps)

client = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

search = client.search(
    collections=["sentinel-2-l2a"],
    bbox=[77.5, 28.4, 81.1, 31.5],
    datetime="2026-09-01/2026-12-01",
    max_items=5000,
)

tile_footprints = {}
scene_count = 0

for item in search.items():
    footprint = shape(item.geometry)

    if not footprint.intersects(boundary):
        continue

    scene_count += 1
    tile = item.properties.get("s2:mgrs_tile")

    if tile:
        tile_footprints.setdefault(tile, []).append(footprint)

if not tile_footprints:
    raise RuntimeError("No intersecting Sentinel-2 scenes found.")

to_utm = Transformer.from_crs(
    "EPSG:4326", "EPSG:32644", always_xy=True
).transform

gap_m = transform(to_utm, gap_union)

all_footprints = unary_union([
    footprint
    for footprints in tile_footprints.values()
    for footprint in footprints
])

all_footprints_m = transform(to_utm, all_footprints)

additional_coverage = gap_m.intersection(all_footprints_m)

print("Search period: September 1 – December 1, 2026")
print("Intersecting scenes:", scene_count)
print("Distinct tiles:", len(tile_footprints))
print("Tile IDs:", sorted(tile_footprints))

print(
    "Original gap area (sq km):",
    round(gap_m.area / 1e6, 2)
)

print(
    "Gap area intersected by these scenes (sq km):",
    round(additional_coverage.area / 1e6, 2)
)

print(
    "Remaining gap area (sq km):",
    round(
        (gap_m.difference(all_footprints_m)).area / 1e6,
        2
    )
)
