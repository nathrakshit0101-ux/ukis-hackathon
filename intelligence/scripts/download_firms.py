
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
import os


# Locate the intelligence directory
INTELLIGENCE_DIR = Path(__file__).resolve().parents[1]

# Load the private NASA API key
load_dotenv(INTELLIGENCE_DIR / ".env")

MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY")

# Approximate Uttarakhand bounding box:
# west, south, east, north
UTTARAKHAND_BBOX = "77.5,28.4,81.1,31.5"

# NASA FIRMS data source
SOURCE = "VIIRS_NOAA21_NRT"
DAY_RANGE = 5


def download_firms_data():
    if not MAP_KEY:
        raise ValueError(
            "NASA_FIRMS_MAP_KEY is missing. Check intelligence/.env"
        )

    url = (
        "https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{MAP_KEY}/{SOURCE}/{UTTARAKHAND_BBOX}/{DAY_RANGE}"
    )

    print("Connecting to NASA FIRMS...")
    print("Region: Uttarakhand")
    print("Satellite source:", SOURCE)

    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        # Read the returned CSV
        from io import StringIO
        data = pd.read_csv(StringIO(response.text))

        if "latitude" not in data.columns or "longitude" not in data.columns:
            raise ValueError("Unexpected NASA FIRMS CSV format.")

        # Save the original downloaded observations
        output_dir = INTELLIGENCE_DIR / "data" / "raw"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = (
            output_dir / "firms_uttarakhand_viirs_noaa21_last_5_days.csv"
        )

        data.to_csv(output_file, index=False)

        print("\nDownload successful!")
        print("Total satellite detections:", len(data))
        print("Saved file:", output_file)

        if not data.empty:
            print("\nFirst five observations:")
            print(data.head())

        else:
            print(
                "\nNo detections were returned for this period. "
                "This does not prove that no fires occurred."
            )

    except requests.exceptions.RequestException as error:
        print("\nNASA API request failed:", error)

    except Exception as error:
        print("\nData processing failed:", error)


if __name__ == "__main__":
    download_firms_data()
