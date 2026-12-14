
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_cleaned.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_features.csv"
)

ALLOWED_SOURCES = {
    "VIIRS_NOAA21_SP",
    "VIIRS_NOAA21_NRT",
}

REQUIRED_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "frp",
    "daynight",
    "data_source",
    "state",
}


def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Pre-monsoon"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    return "Post-monsoon"


def main():
    print("=" * 65)
    print("VANDRISHTI AI - SOURCE-AWARE FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    if df.empty:
        raise ValueError(
            "Cleaned input dataset is empty. "
            "Existing feature output will not be replaced."
        )

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Required fields contain missing values."
        )

    unexpected_sources = (
        set(df["data_source"].unique())
        - ALLOWED_SOURCES
    )

    if unexpected_sources:
        raise ValueError(
            f"Unexpected data sources: {sorted(unexpected_sources)}"
        )

    for column in [
        "latitude",
        "longitude",
        "frp",
        "acq_time",
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    numeric_values = df[
        ["latitude", "longitude", "frp", "acq_time"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Non-finite numeric values found in required fields."
        )

    if not df["latitude"].between(-90, 90).all():
        raise ValueError("Invalid latitude values.")

    if not df["longitude"].between(-180, 180).all():
        raise ValueError("Invalid longitude values.")

    if (df["frp"] < 0).any():
        raise ValueError("Negative FRP values found.")

    if not df["acq_time"].between(0, 2359).all():
        raise ValueError("Acquisition time outside HHMM range.")

    df["confidence"] = (
        df["confidence"].astype(str).str.lower()
    )

    if not df["confidence"].isin(["l", "n", "h"]).all():
        raise ValueError("Unexpected confidence labels.")

    df["daynight"] = (
        df["daynight"].astype(str).str.upper()
    )

    if not df["daynight"].isin(["D", "N"]).all():
        raise ValueError(
            "Unexpected daynight values. Expected D or N."
        )

    df["acq_date"] = pd.to_datetime(
        df["acq_date"], errors="coerce"
    )

    if df["acq_date"].isna().any():
        raise ValueError("Invalid acquisition dates found.")

    # Convert acquisition time into four-digit HHMM.
    acquisition_time = (
        df["acq_time"]
        .astype("int64")
        .astype(str)
        .str.zfill(4)
    )

    hours = pd.to_numeric(
        acquisition_time.str[:2],
        errors="coerce",
    )

    minutes = pd.to_numeric(
        acquisition_time.str[2:],
        errors="coerce",
    )

    valid_time = (
        hours.between(0, 23)
        & minutes.between(0, 59)
    )

    if not valid_time.all():
        raise ValueError(
            f"{int((~valid_time).sum())} invalid HHMM values found."
        )

    # FIRMS acquisition date and time are UTC.
    timestamp_text = (
        df["acq_date"].dt.strftime("%Y-%m-%d")
        + " "
        + acquisition_time
    )

    df["acquisition_datetime_utc"] = pd.to_datetime(
        timestamp_text,
        format="%Y-%m-%d %H%M",
        utc=True,
        errors="raise",
    )

    df["acquisition_datetime_ist"] = (
        df["acquisition_datetime_utc"]
        .dt.tz_convert("Asia/Kolkata")
    )

    # Temporal features.
    df["acquisition_hour_utc"] = (
        df["acquisition_datetime_utc"].dt.hour
    )

    df["acquisition_hour_ist"] = (
        df["acquisition_datetime_ist"].dt.hour
    )

    df["day_of_year"] = (
        df["acquisition_datetime_ist"].dt.day_of_year
    )

    df["month"] = (
        df["acquisition_datetime_ist"].dt.month
    )

    df["year"] = (
        df["acquisition_datetime_ist"].dt.year
    )

    df["season"] = df["month"].apply(get_season)

    # Observation characteristics.
    df["is_night"] = (
        df["daynight"] == "N"
    ).astype(int)

    df["frp_log1p"] = np.log1p(df["frp"])

    df["confidence_label"] = df["confidence"].map({
        "l": "Low",
        "n": "Nominal",
        "h": "High",
    })

    df["observation_type"] = (
        "Satellite thermal detection"
    )

    df["observation_class"] = (
        "Satellite thermal detection"
    )

    # Final validation before writing.
    if df["confidence_label"].isna().any():
        raise ValueError(
            "Confidence label mapping produced missing values."
        )

    if not np.isfinite(df["frp_log1p"].to_numpy()).all():
        raise ValueError(
            "FRP transformation produced non-finite values."
        )

    input_count = len(df)

    if int(df["data_source"].value_counts().sum()) != input_count:
        raise AssertionError("Source totals do not match input rows.")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nFEATURE ENGINEERING COMPLETE")
    print("-" * 50)

    print("Total observations:", input_count)

    print("\nSource distribution:")
    print(df["data_source"].value_counts().to_string())

    print("\nSeason distribution:")
    print(df["season"].value_counts().to_string())

    print("\nDay/night distribution:")
    print(
        df["is_night"].value_counts()
        .rename({0: "Day", 1: "Night"})
        .to_string()
    )

    print("\nAcquisition time coverage:")
    print(
        "UTC:",
        df["acquisition_datetime_utc"].min(),
        "to",
        df["acquisition_datetime_utc"].max(),
    )

    print(
        "IST:",
        df["acquisition_datetime_ist"].min(),
        "to",
        df["acquisition_datetime_ist"].max(),
    )

    print("\nFRP log-transformed range:")
    print(df["frp_log1p"].describe().to_string())

    print("\nValidation:")
    print("All required fields present:", True)
    print("All source labels valid:", True)
    print("All confidence labels valid:", True)
    print("All time values valid:", True)
    print("Observation count preserved:", len(df) == input_count)

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
