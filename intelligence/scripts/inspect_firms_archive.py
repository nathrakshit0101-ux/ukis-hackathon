from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_archive.csv"
)


def main():

    print("=" * 65)
    print("VANDRISHTI AI - HISTORICAL FIRMS DATA INSPECTION")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print("\n1. DATASET OVERVIEW")
    print("-" * 45)
    print("Total records:", len(df))
    print("Total columns:", len(df.columns))
    print("Columns:", list(df.columns))

    print("\n2. DATE COVERAGE")
    print("-" * 45)

    df["acq_date"] = pd.to_datetime(
        df["acq_date"], errors="coerce"
    )

    print("First observation:", df["acq_date"].min())
    print("Last observation:", df["acq_date"].max())

    print("\n3. OBSERVATIONS BY YEAR")
    print("-" * 45)
    print(df["acq_date"].dt.year.value_counts().sort_index())

    print("\n4. CONFIDENCE DISTRIBUTION")
    print("-" * 45)

    if "confidence" in df.columns:
        print(df["confidence"].value_counts(dropna=False))

    print("\n5. FIRE RADIATIVE POWER (FRP)")
    print("-" * 45)

    if "frp" in df.columns:
        df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
        print(df["frp"].describe())

    print("\n6. MISSING VALUES")
    print("-" * 45)

    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any()
          else "No missing values.")

    print("\n7. DUPLICATE RECORDS")
    print("-" * 45)
    print("Exact duplicate rows:", df.duplicated().sum())

    print("\n8. DAY / NIGHT DISTRIBUTION")
    print("-" * 45)

    if "daynight" in df.columns:
        print(df["daynight"].value_counts(dropna=False))

    print("\n9. SATELLITE AND INSTRUMENT")
    print("-" * 45)

    for column in ["satellite", "instrument"]:
        if column in df.columns:
            print(f"\n{column}:")
            print(df[column].value_counts(dropna=False))

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()