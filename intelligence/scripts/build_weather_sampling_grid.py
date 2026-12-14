
"""
Generate weather sampling coordinates inside Uttarakhand.

Input:
    data/raw/uttarakhand_boundary.geojson

Output:
    data/interim/weather_sampling_points.csv

These are ERA5 sampling coordinates, NOT weather stations.
"""

import csv
import json
import math
from pathlib import Path

from shapely.geometry import Point, shape
from shapely.ops import unary_union


BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = (
    BASE_DIR / "data" / "raw" / "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "interim" / "weather_sampling_points.csv"
)

# Approximately ERA5's 0.25-degree grid spacing.
GRID_SPACING = 0.25
GRID_OFFSET = GRID_SPACING / 2


def load_boundary(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data["type"] == "FeatureCollection":
        geometries = [
            shape(feature["geometry"])
            for feature in data["features"]
            if feature.get("geometry")
        ]

    elif data["type"] == "Feature":
        geometries = [shape(data["geometry"])]

    else:
        geometries = [shape(data)]

    if not geometries:
        raise ValueError("No boundary geometry found.")

    boundary = unary_union(geometries)

    if not boundary.is_valid:
        boundary = boundary.buffer(0)

    if boundary.is_empty:
        raise ValueError("Boundary geometry is empty.")

    return boundary


def generate_sampling_points(boundary):
    min_lon, min_lat, max_lon, max_lat = boundary.bounds

    first_lon = (
        math.floor((min_lon - GRID_OFFSET) / GRID_SPACING)
        * GRID_SPACING
        + GRID_OFFSET
    )

    first_lat = (
        math.floor((min_lat - GRID_OFFSET) / GRID_SPACING)
        * GRID_SPACING
        + GRID_OFFSET
    )

    points = []

    lat = first_lat

    while lat <= max_lat:
        lon = first_lon

        while lon <= max_lon:
            point = Point(lon, lat)

            if boundary.covers(point):
                points.append((lon, lat))

            lon = round(lon + GRID_SPACING, 8)

        lat = round(lat + GRID_SPACING, 8)

    return points


def save_points(points):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "location_id",
                "longitude",
                "latitude",
                "grid_spacing_degrees",
            ],
        )

        writer.writeheader()

        for index, (lon, lat) in enumerate(points, start=1):
            writer.writerow({
                "location_id": f"UK_WX_{index:03d}",
                "longitude": round(lon, 5),
                "latitude": round(lat, 5),
                "grid_spacing_degrees": GRID_SPACING,
            })


def main():
    print("=" * 60)
    print("VANDRISHTI AI - WEATHER SAMPLING GRID")
    print("=" * 60)

    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(
            f"Boundary file not found: {BOUNDARY_FILE}"
        )

    boundary = load_boundary(BOUNDARY_FILE)

    points = generate_sampling_points(boundary)

    if not points:
        raise RuntimeError(
            "No sampling points found inside Uttarakhand."
        )

    save_points(points)

    print(f"Grid spacing: {GRID_SPACING} degrees")
    print(f"Sampling points: {len(points)}")
    print(f"Output: {OUTPUT_FILE}")

    print(
        "Longitude range:",
        min(p[0] for p in points),
        "to",
        max(p[0] for p in points),
    )

    print(
        "Latitude range:",
        min(p[1] for p in points),
        "to",
        max(p[1] for p in points),
    )

    print()
    print("IMPORTANT:")
    print("These are model sampling coordinates, not weather stations.")
    print("Nearby points may map to the same ERA5 grid cell.")
    print("Sampling grid generation completed.")


if __name__ == "__main__":
    main()

