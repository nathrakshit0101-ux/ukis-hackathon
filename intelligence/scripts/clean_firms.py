
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_filtered.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_cleaned.csv"
)


def main():
    print("Loading boundary-filtered observations...")

    df = pd.read_csv(INPUT_FILE)
    initial_count = len(df)

    required_columns = [
        "latitude", "longitude", "acq_date",
        "confidence", "frp"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Remove records missing essential information.
    df = df.dropna(subset=required_columns).copy()

    # Keep only geographically valid coordinates.
    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ].copy()

    # FRP must be non-negative.
    df = df[df["frp"] >= 0].copy()

    # Remove exact duplicate records.
    df = df.drop_duplicates().copy()

    # Standardize confidence values.
    confidence_labels = {
        "l": "Low",
        "n": "Nominal",
        "h": "High"
    }

    df["confidence"] = (
        df["confidence"].astype(str).str.lower().str.strip()
    )

    df = df[
        df["confidence"].isin(confidence_labels)
    ].copy()

    df["confidence_label"] = df["confidence"].map(
        confidence_labels
    )

    # Identify what the observations represent.
    df["observation_type"] = "Satellite thermal detection"

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nData cleaning completed!")
    print(f"Initial records: {initial_count}")
    print(f"Final records: {len(df)}")
    print(f"Records removed: {initial_count - len(df)}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nConfidence labels:")
    print(df["confidence_label"].value_counts())


if __name__ == "__main__":
    main()
