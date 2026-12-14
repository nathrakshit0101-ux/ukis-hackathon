
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_cleaned.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_features.csv"
)


def main():
    print("Loading cleaned observations...")

    df = pd.read_csv(INPUT_FILE)

    # Convert satellite acquisition time into HHMM format.
    time_string = (
        pd.to_numeric(df["acq_time"], errors="coerce")
        .astype("Int64")
        .astype(str)
        .str.zfill(4)
    )

    # Combine date and time into a datetime value.
    df["acquisition_datetime"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " + time_string,
        format="%Y-%m-%d %H%M",
        errors="coerce"
    )

    # Extract time-based features.
    df["acquisition_hour"] = (
        df["acquisition_datetime"].dt.hour
    )

    df["day_of_year"] = (
        df["acquisition_datetime"].dt.day_of_year
    )

    # Encode day/night as a binary descriptive feature.
    df["is_night"] = (
        df["daynight"].astype(str).str.upper() == "N"
    ).astype(int)

    # Transform FRP to reduce skewness.
    df["frp_log1p"] = np.log1p(df["frp"])

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nFeature engineering completed!")
    print(f"Total observations: {len(df)}")

    print("\nNew features:")
    print([
        "acquisition_datetime",
        "acquisition_hour",
        "day_of_year",
        "is_night",
        "frp_log1p"
    ])

    print("\nFeature preview:")
    print(
        df[
            [
                "acq_date",
                "acq_time",
                "acquisition_hour",
                "day_of_year",
                "is_night",
                "frp",
                "frp_log1p"
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
