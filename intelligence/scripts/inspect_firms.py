
from pathlib import Path
import pandas as pd

# Locate the downloaded dataset
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_viirs_noaa21_last_5_days.csv"
)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("\nColumn names:")
print(df.columns.tolist())

print("\n========== FIRST FIVE RECORDS ==========")
print(df.head().to_string())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

print("\n========== GEOGRAPHIC COVERAGE ==========")
print("Latitude range:", df["latitude"].min(),
      "to", df["latitude"].max())
print("Longitude range:", df["longitude"].min(),
      "to", df["longitude"].max())

if "confidence" in df.columns:
    print("\n========== CONFIDENCE DISTRIBUTION ==========")
    print(df["confidence"].value_counts(dropna=False))

if "frp" in df.columns:
    print("\n========== FIRE RADIATIVE POWER ==========")
    print(df["frp"].describe())

print("\nDataset inspection completed.")
