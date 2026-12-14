
from pathlib import Path
import os
import requests
import pandas as pd
from io import StringIO
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY")

if not MAP_KEY:
    raise ValueError("NASA_FIRMS_MAP_KEY not found in intelligence/.env")

URL = (
    "https://firms.modaps.eosdis.nasa.gov/"
    f"api/data_availability/csv/{MAP_KEY}/all"
)


def main():
    print("Checking NASA FIRMS historical data availability...")

    response = requests.get(URL, timeout=60)
    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text))

    print("\nAvailable satellite products:")
    print(data.to_string(index=False))

    print("\nNOAA-21 products:")
    noaa21 = data[
        data["data_id"].astype(str).str.contains(
            "NOAA21", case=False, na=False
        )
    ]

    if noaa21.empty:
        print("No NOAA-21 products found.")
    else:
        print(noaa21.to_string(index=False))


if __name__ == "__main__":
    main()
