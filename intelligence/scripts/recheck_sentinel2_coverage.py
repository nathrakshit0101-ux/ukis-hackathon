
import json
from pathlib import Path

from pystac_client import Client
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union
from pyproj import Transformer

BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"
OUTPUT_FILE = "intelligence/data/interim/sentinel2_corrected_gaps.geojson"

with open(BOUNDARY_FILE, encoding="utf-8") as f:
    boundary = shape(json.load(f)["features"][0]["geometry"])

client = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

search = client.search(
    collections=["sentinel-2-l2a"],
    bbox=[77.5, 28.4, 81.1, 31.5],
    datetime="2026-10-01/2026-11-30",
    max_items=5000,
)

footprints = []
tiles = set()
scene_count = 0

for item in search.items():
    footprint = shape(item.geometry)

    if footprint.intersects(boundary):
        footprints.append(footprint)
        tiles.add(item.properties.get("s2:mgrs_tile"))
        scene_count += 1

if not footprints:
    raise RuntimeError("No intersecting scenes found.")

to_utm = Transformer.from_crs(
    "EPSG:4326", "EPSG:32644", always_xy=True
).transform

to_wgs84 = Transformer.from_crs(
    "EPSG:32644", "EPSG:4326", always_xy=True
).transform

boundary_m = transform(to_utm, boundary)
all_scenes = transform(to_utm, unary_union(footprints))

covered = boundary_m.intersection(all_scenes)
gap = boundary_m.difference(all_scenes)

print("October-November intersecting scenes:", scene_count)
print("Distinct MGRS tiles:", len(tiles))
print("Uttarakhand area (sq km):", round(boundary_m.area / 1e6, 2))
print("Covered area (sq km):", round(covered.area / 1e6, 2))
print("Corrected geometric coverage (%):", round(
    covered.area / boundary_m.area * 100, 2
))
print("Remaining gap area (sq km):", round(gap.area / 1e6, 2))

features = []

if not gap.is_empty:
    parts = list(gap.geoms) if gap.geom_type == "MultiPolygon" else [gap]

    for index, part in enumerate(parts, start=1):
        features.append({
            "type": "Feature",
            "properties": {
                "gap_id": index,
                "area_sq_km": round(part.area / 1e6, 4),
            },
            "geometry": mapping(transform(to_wgs84, part)),
        })

Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump({
        "type": "FeatureCollection",
        "features": features,
    }, f, indent=2)

print("Corrected gap file:", OUTPUT_FILE)
