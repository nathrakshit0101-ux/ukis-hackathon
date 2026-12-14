
from pathlib import Path
import json

import pandas as pd
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely import make_valid


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_sp_test.csv"
)

BOUNDARY_FILE = (
    BASE_DIR / "data" / "raw" /
    "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_sp_test_filtered.csv"
)


def main():
    print("Loading historical satellite observations...")
    df = pd.read_csv(INPUT_FILE)

    print("Loading Uttarakhand boundary...")
    with open(BOUNDARY_FILE, encoding="utf-8") as file:
        boundary_data = json.load(file)

    geometries = [
        make_valid(shape(feature["geometry"]))
        for feature in boundary_data["features"]
        if feature.get("geometry")
    ]

    if not geometries:
        raise ValueError("No valid boundary geometry found.")

    boundary = unary_union(geometries)

    print("Filtering observations...")

    inside = df.apply(
        lambda row: boundary.covers(
            Point(row["longitude"], row["latitude"])
        ),
        axis=1
    )

    filtered = df[inside].copy()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(OUTPUT_FILE, index=False)

    print("\nHistorical boundary filtering completed!")
    print(f"Original detections: {len(df)}")
    print(f"Inside Uttarakhand: {len(filtered)}")
    print(f"Outside Uttarakhand: {len(df) - len(filtered)}")

    if not filtered.empty:
        print("\nConfidence distribution:")
        print(filtered["confidence"].value_counts())

        print("\nDate range:")
        print(filtered["acq_date"].min(), "to", filtered["acq_date"].max())

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
