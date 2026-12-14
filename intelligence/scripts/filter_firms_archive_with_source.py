from pathlib import Path
import json

import pandas as pd
from shapely.geometry import shape, Point
from shapely.ops import unary_union
from shapely.validation import make_valid


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_archive_with_source.csv"
)

BOUNDARY_FILE = (
    BASE_DIR / "data" / "raw" /
    "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_archive_with_source.csv"
)


def main():

    print("=" * 60)
    print("VANDRISHTI AI - PROVENANCE-AWARE STATE FILTER")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    required = {
        "latitude",
        "longitude",
        "acq_date",
        "data_source",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing columns: {required - set(df.columns)}"
        )

    print("Total archive observations:", len(df))

    df["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )
    df["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    valid = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    invalid_count = int((~valid).sum())
    df = df.loc[valid].copy()

    with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
        geojson = json.load(file)

    geometries = []

    for feature in geojson["features"]:
        geometry = shape(feature["geometry"])

        if not geometry.is_valid:
            geometry = make_valid(geometry)

        geometries.append(geometry)

    boundary = unary_union(geometries)

    inside = df.apply(
        lambda row: boundary.covers(
            Point(row["longitude"], row["latitude"])
        ),
        axis=1,
    )

    filtered = df.loc[inside].copy()
    filtered["state"] = "Uttarakhand"

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(OUTPUT_FILE, index=False)

    print("\nFILTERING COMPLETE")
    print("-" * 45)
    print("Invalid coordinates:", invalid_count)
    print("Inside Uttarakhand:", len(filtered))
    print("Outside Uttarakhand:", len(df) - len(filtered))

    print("\nData source distribution:")
    print(filtered["data_source"].value_counts().to_string())

    print("\nDate coverage:")
    print("Start:", filtered["acq_date"].min())
    print("End:  ", filtered["acq_date"].max())

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()