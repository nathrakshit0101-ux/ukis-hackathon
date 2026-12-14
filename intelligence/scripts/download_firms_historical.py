
from pathlib import Path
from datetime import date
from io import StringIO
import os

import pandas as pd
import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY")

SOURCE = "VIIRS_NOAA21_SP"
BBOX = "77.5,28.4,81.1,31.5"

START_DATE = "2023-03-01"
DAY_RANGE = 5

OUTPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_sp_test.csv"
)


def main():
    if not MAP_KEY:
        raise ValueError("NASA FIRMS MAP_KEY not found.")

    print("Downloading historical NASA FIRMS data...")
    print(f"Satellite product: {SOURCE}")
    print(f"Start date: {START_DATE}")
    print(f"Number of days: {DAY_RANGE}")

    url = (
        "https://firms.modaps.eosdis.nasa.gov/"
        f"api/area/csv/{MAP_KEY}/{SOURCE}/"
        f"{BBOX}/{DAY_RANGE}/{START_DATE}"
    )

    response = requests.get(url, timeout=120)
    response.raise_for_status()

    if "Invalid MAP_KEY" in response.text:
        raise ValueError("NASA rejected the MAP_KEY.")

    df = pd.read_csv(StringIO(response.text))

    if "latitude" not in df.columns:
        raise ValueError(
            "Unexpected NASA response. Check the downloaded response."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nHistorical download successful!")
    print(f"Total detections: {len(df)}")
    print(f"Saved to: {OUTPUT_FILE}")

    if not df.empty:
        print("\nFirst five observations:")
        print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
