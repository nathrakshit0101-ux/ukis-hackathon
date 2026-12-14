
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_filtered.csv"
)


def main():
    df = pd.read_csv(FILE)

    print("FILTERED UTTARAKHAND DATASET")
    print("-" * 40)

    print(f"Total observations: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\nSatellite detections:")
    print(
        df[
            ["latitude", "longitude", "acq_date",
             "confidence", "frp", "daynight"]
        ].to_string(index=False)
    )

    print("\nConfidence distribution:")
    print(df["confidence"].value_counts(dropna=False))

    print("\nFRP statistics:")
    print(df["frp"].describe())


if __name__ == "__main__":
    main()
