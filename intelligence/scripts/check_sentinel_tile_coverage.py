
import json
from pathlib import Path

from pystac_client import Client
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union
from pyproj import Transformer

BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"
OUTPUT_FILE = "intelligence/data/interim/sentinel2_coverage_gaps.geojson"

with open(BOUNDARY_FILE, encoding="utf-8") as f:
    boundary = shape(json.load(f)["features"][0]["geometry"])

client = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

search = client.search(
    collections=["sentinel-2-l2a"],
    bbox=[77.5, 28.4, 81.1, 31.5],
    datetime="2026-10-01/2026-11-30",
    query={"eo:cloud_cover": {"lt": 30}},
    max_items=5000,
)

tiles = {}

for item in search.items():
    tile = item.properties.get("s2:mgrs_tile")
    footprint = shape(item.geometry)

    if tile and footprint.intersects(boundary):
        tiles[tile] = footprint

if not tiles:
    raise RuntimeError("No intersecting Sentinel-2 tiles found.")

to_utm = Transformer.from_crs(
    "EPSG:4326", "EPSG:32644", always_xy=True
).transform

to_wgs84 = Transformer.from_crs(
    "EPSG:32644", "EPSG:4326", always_xy=True
).transform

boundary_m = transform(to_utm, boundary)
tile_union_m = transform(to_utm, unary_union(list(tiles.values())))

covered = boundary_m.intersection(tile_union_m)
gap = boundary_m.difference(tile_union_m)

coverage = covered.area / boundary_m.area * 100

print("Distinct intersecting tiles:", len(tiles))
print("Tiles:", sorted(tiles))
print("Uttarakhand area (sq km):", round(boundary_m.area / 1e6, 2))
print("Covered area (sq km):", round(covered.area / 1e6, 2))
print("Combined coverage (%):", round(coverage, 2))
print("Uncovered area (%):", round(100 - coverage, 2))

if gap.is_empty:
    print("No geometric coverage gaps found.")
else:
    components = (
        list(gap.geoms)
        if gap.geom_type == "MultiPolygon"
        else [gap]
    )

    components = [
        part for part in components
        if part.geom_type == "Polygon" and part.area > 0
    ]

    features = []

    for index, part in enumerate(components, start=1):
        centroid = transform(to_wgs84, part.centroid)

        features.append({
            "type": "Feature",
            "properties": {
                "gap_id": index,
                "area_sq_km": round(part.area / 1e6, 4),
                "centroid_longitude": round(centroid.x, 6),
                "centroid_latitude": round(centroid.y, 6),
            },
            "geometry": mapping(transform(to_wgs84, part)),
        })

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "type": "FeatureCollection",
            "features": features,
        }, f, indent=2)

    print("\nCoverage-gap components:", len(features))
    print("Largest gap components:")

    for feature in sorted(
        features,
        key=lambda x: x["properties"]["area_sq_km"],
        reverse=True
    )[:10]:
        p = feature["properties"]
        print(
            f"Gap {p['gap_id']}: {p['area_sq_km']} sq km | "
            f"Centroid: ({p['centroid_latitude']}, "
            f"{p['centroid_longitude']})"
        )

    print("\nSaved gap geometry:", OUTPUT_FILE)
