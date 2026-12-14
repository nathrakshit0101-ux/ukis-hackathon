from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_archive_with_source.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_cleaned.csv"
)

CONFIDENCE_LABELS = {
    "l": "Low",
    "n": "Nominal",
    "h": "High",
}


def main():

    print("=" * 60)
    print("VANDRISHTI AI - HISTORICAL DATA CLEANING")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    initial_count = len(df)
    print("Initial records:", initial_count)

    # Validate essential columns.
    required = [
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "instrument",
        "confidence",
        "frp",
        "data_source",
    ]

    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert numerical fields safely.
    for column in [
        "latitude",
        "longitude",
        "frp",
        "acq_time",
        "bright_ti4",
        "bright_ti5",
        "scan",
        "track",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    # Parse acquisition dates.
    df["acq_date"] = pd.to_datetime(
        df["acq_date"], errors="coerce"
    )

    # Remove records with invalid essential values.
    valid = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & df["acq_date"].notna()
        & df["acq_time"].between(0, 2359)
        & df["frp"].notna()
        & (df["frp"] >= 0)
        & df["confidence"].isin(["l", "n", "h"])
        & df["satellite"].notna()
        & df["instrument"].notna()
        & df["data_source"].isin([
            "VIIRS_NOAA21_SP",
            "VIIRS_NOAA21_NRT",
        ])
    )

    invalid_count = int((~valid).sum())
    df = df.loc[valid].copy()

    # Standardize confidence values.
    df["confidence"] = df["confidence"].str.lower()
    df["confidence_label"] = (
        df["confidence"].map(CONFIDENCE_LABELS)
    )

    # Keep missing optional type values as missing.
    df["observation_type"] = "Satellite thermal detection"

    # Remove exact duplicate rows.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Retain acquisition time as the original FIRMS HHMM value.
    # Timezone conversion will be handled explicitly during
    # feature engineering.

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nCLEANING COMPLETE")
    print("-" * 45)
    print("Initial records:", initial_count)
    print("Invalid records removed:", invalid_count)
    print("Exact duplicates removed:", duplicate_count)
    print("Final records:", len(df))

    print("\nConfidence distribution:")
    print(df["confidence_label"].value_counts().to_string())

    print("\nSource distribution:")
    print(df["data_source"].value_counts().to_string())

    print("\nMissing values:")
    missing = df.isna().sum()
    print(
        missing[missing > 0].to_string()
        if missing.any()
        else "None"
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()