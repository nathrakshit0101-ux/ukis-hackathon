from pathlib import Path
import json

import pandas as pd
from shapely.geometry import shape, Point
from shapely.ops import unary_union
from shapely.validation import make_valid


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_archive_bbox.csv"
)

BOUNDARY_FILE = (
    BASE_DIR / "data" / "raw" /
    "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_archive.csv"
)


def main():

    print("=" * 60)
    print("VANDRISHTI AI - UTTARAKHAND BOUNDARY FILTER")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(BOUNDARY_FILE)

    print("\nLoading satellite archive...")
    df = pd.read_csv(INPUT_FILE)

    required = {"latitude", "longitude", "acq_date"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing required columns: {required - set(df.columns)}"
        )

    print("Total downloaded detections:", len(df))

    # Validate coordinate values.
    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )

    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    valid_coordinates = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    invalid_count = int((~valid_coordinates).sum())

    df = df.loc[valid_coordinates].copy()

    print("Invalid coordinates excluded:", invalid_count)

    # Load Uttarakhand's administrative boundary.
    print("\nLoading Uttarakhand boundary...")

    with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson.get("features", [])

    if not features:
        raise ValueError("No boundary features found.")

    geometries = []

    for feature in features:
        geometry = shape(feature["geometry"])

        if not geometry.is_valid:
            geometry = make_valid(geometry)

        geometries.append(geometry)

    uttarakhand_boundary = unary_union(geometries)

    if uttarakhand_boundary.is_empty:
        raise ValueError("Uttarakhand boundary geometry is empty.")

    # Keep points inside or exactly on the boundary.
    print("\nFiltering detections...")

    inside_mask = df.apply(
        lambda row: uttarakhand_boundary.covers(
            Point(row["longitude"], row["latitude"])
        ),
        axis=1,
    )

    filtered = df.loc[inside_mask].copy()

    filtered["state"] = "Uttarakhand"

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    filtered.to_csv(OUTPUT_FILE, index=False)

    print("\nFILTERING COMPLETE")
    print("-" * 45)
    print("Valid-coordinate detections:", len(df))
    print("Inside Uttarakhand:", len(filtered))
    print("Outside Uttarakhand:", len(df) - len(filtered))
    print("Output:", OUTPUT_FILE)

    if not filtered.empty:
        print("\nDate coverage:")
        print("From:", filtered["acq_date"].min())
        print("To:  ", filtered["acq_date"].max())

        print("\nSatellite distribution:")
        print(filtered["satellite"].value_counts().to_string())

    print("\nNote: These are satellite thermal detections,")
    print("not individually verified forest-fire incidents.")


if __name__ == "__main__":
    main()
    