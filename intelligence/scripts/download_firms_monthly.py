
from pathlib import Path
from datetime import date, timedelta
from io import StringIO
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY")

SOURCE = "VIIRS_NOAA21_SP"
BBOX = "77.5,28.4,81.1,31.5"

START_DATE = date(2023, 3, 1)
END_DATE = date(2023, 3, 31)

OUTPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_sp_march_2023.csv"
)


def download_batch(session, batch_start, day_range):
    url = (
        "https://firms.modaps.eosdis.nasa.gov/"
        f"api/area/csv/{MAP_KEY}/{SOURCE}/"
        f"{BBOX}/{day_range}/{batch_start.isoformat()}"
    )

    for attempt in range(3):
        try:
            response = session.get(url, timeout=120)
            response.raise_for_status()

            df = pd.read_csv(StringIO(response.text))

            if "latitude" not in df.columns:
                raise ValueError(
                    f"Unexpected response for {batch_start}"
                )

            return df

        except (requests.RequestException, ValueError) as error:
            if attempt == 2:
                raise

            print(f"Attempt {attempt + 1} failed: {error}")
            time.sleep(2 ** (attempt + 1))


def main():
    if not MAP_KEY:
        raise ValueError("NASA MAP_KEY not found in .env")

    all_batches = []
    current_date = START_DATE
    batch_number = 1

    with requests.Session() as session:
        while current_date <= END_DATE:
            remaining_days = (END_DATE - current_date).days + 1
            day_range = min(5, remaining_days)

            print(
                f"Batch {batch_number}: "
                f"{current_date} ({day_range} days)"
            )

            batch_df = download_batch(
                session, current_date, day_range
            )

            print(f"Detections received: {len(batch_df)}")

            all_batches.append(batch_df)

            current_date += timedelta(days=day_range)
            batch_number += 1

            time.sleep(1)

    if all_batches:
        combined = pd.concat(all_batches, ignore_index=True)
    else:
        combined = pd.DataFrame()

    if not combined.empty:
        combined = combined.drop_duplicates()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nMonthly historical download completed!")
    print(f"Total unique detections: {len(combined)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
