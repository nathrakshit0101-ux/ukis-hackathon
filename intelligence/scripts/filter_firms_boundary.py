
from pathlib import Path
import json

import pandas as pd
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely import make_valid


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

FIRMS_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_viirs_noaa21_last_5_days.csv"
)

BOUNDARY_FILE = (
    BASE_DIR / "data" / "raw" /
    "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_filtered.csv"
)


def main():
    print("Loading NASA FIRMS observations...")

    df = pd.read_csv(FIRMS_FILE)
    original_count = len(df)

    print("Loading Uttarakhand boundary...")

    with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
        boundary_data = json.load(file)

    geometries = [
        shape(feature["geometry"])
        for feature in boundary_data["features"]
        if feature.get("geometry")
    ]

    if not geometries:
        raise ValueError("No boundary geometry found.")

    geometries = [
        make_valid(geometry)
        for geometry in geometries
    ]

    uttarakhand_boundary = unary_union(geometries)

    print("Checking satellite detections against boundary...")

    inside_state = df.apply(
        lambda row: uttarakhand_boundary.covers(
            Point(row["longitude"], row["latitude"])
        ),
        axis=1
    )

    filtered_df = df[inside_state].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    filtered_df.to_csv(OUTPUT_FILE, index=False)

    print("\nBoundary filtering completed!")
    print(f"Original detections: {original_count}")
    print(f"Inside Uttarakhand: {len(filtered_df)}")
    print(f"Outside Uttarakhand: {original_count - len(filtered_df)}")
    print(f"Saved filtered data to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
