from pathlib import Path
from datetime import date, timedelta
from io import StringIO
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")

MAP_KEY = os.getenv("NASA_FIRMS_MAP_KEY")

BBOX = "77.5,28.4,81.1,31.5"

BATCH_SIZE = 5

# First run: download only two batches to test.
# After the test succeeds, change this to None for the full archive.
MAX_BATCHES = None

CHECKPOINT_DIR = BASE_DIR / "data" / "interim" / "firms_archive_batches"
FINAL_OUTPUT = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_archive_bbox.csv"
)

DATE_RANGES = [
    {
        "source": "VIIRS_NOAA21_SP",
        "start": date(2023, 3, 1),
        "end": date(2026, 8, 31),
    },
    {
        "source": "VIIRS_NOAA21_NRT",
        "start": date(2026, 9, 1),
        "end": date(2026, 12, 1),
    },
]

REQUIRED_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
    "satellite",
    "instrument",
}


# --------------------------------------------------
# Download one batch
# --------------------------------------------------

def download_batch(session, source, batch_start, day_range):

    url = (
        "https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{MAP_KEY}/{source}/{BBOX}/{day_range}/"
        f"{batch_start.isoformat()}"
    )

    for attempt in range(1, 4):

        try:
            response = session.get(url, timeout=120)
            response.raise_for_status()

            data = pd.read_csv(StringIO(response.text))

            if not REQUIRED_COLUMNS.issubset(data.columns):
                raise ValueError(
                    "Unexpected API response. Required FIRMS columns "
                    "were not found. Check the API response and MAP key."
                )

            return data

        except Exception as error:

            print(
                f"Attempt {attempt}/3 failed for "
                f"{source}, {batch_start}: {error}"
            )

            if attempt < 3:
                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Could not download batch beginning {batch_start}. "
        "The script stopped so this batch can be retried later."
    )


# --------------------------------------------------
# Build the list of five-day batches
# --------------------------------------------------

def build_batches():

    batches = []

    for period in DATE_RANGES:

        current_date = period["start"]
        end_date = period["end"]

        while current_date <= end_date:

            remaining_days = (end_date - current_date).days + 1
            day_range = min(BATCH_SIZE, remaining_days)

            batch_end = current_date + timedelta(days=day_range - 1)

            batches.append({
                "source": period["source"],
                "start": current_date,
                "end": batch_end,
                "days": day_range,
            })

            current_date += timedelta(days=day_range)

    return batches


# --------------------------------------------------
# Validate existing checkpoint
# --------------------------------------------------

def valid_checkpoint(path):

    if not path.exists():
        return False

    try:
        columns = set(pd.read_csv(path, nrows=0).columns)
        return REQUIRED_COLUMNS.issubset(columns)

    except Exception:
        return False


# --------------------------------------------------
# Main process
# --------------------------------------------------

def main():

    if not MAP_KEY:
        raise RuntimeError(
            "NASA_FIRMS_MAP_KEY was not found. "
            "Check intelligence/.env."
        )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    batches = build_batches()

    print("=" * 60)
    print("VANDRISHTI AI - FIRMS HISTORICAL ARCHIVE DOWNLOADER")
    print("=" * 60)

    print(f"Total planned batches: {len(batches)}")
    print(f"Checkpoint folder: {CHECKPOINT_DIR}")

    if MAX_BATCHES is not None:
        print(f"TEST MODE: processing at most {MAX_BATCHES} batches")
    else:
        print("FULL ARCHIVE MODE")

    completed_this_run = 0
    downloaded_this_run = 0

    with requests.Session() as session:

        for batch in batches:

            source = batch["source"]
            start = batch["start"]
            end = batch["end"]
            days = batch["days"]

            filename = (
                f"{source}_{start.isoformat()}_"
                f"{end.isoformat()}.csv"
            )

            checkpoint_path = CHECKPOINT_DIR / filename

            if valid_checkpoint(checkpoint_path):

                print(f"Already saved, skipping: {filename}")
                completed_this_run += 1

            else:

                print(
                    f"\nDownloading {source}: "
                    f"{start} to {end} ({days} days)"
                )

                data = download_batch(
                    session,
                    source,
                    start,
                    days,
                )

                data.to_csv(checkpoint_path, index=False)

                print(f"Detections received: {len(data)}")
                print(f"Checkpoint saved: {filename}")

                completed_this_run += 1
                downloaded_this_run += 1

                time.sleep(1.5)

            if (
                MAX_BATCHES is not None
                and completed_this_run >= MAX_BATCHES
            ):
                break

    print("\nBatches processed this run:", completed_this_run)
    print("New batches downloaded:", downloaded_this_run)

    if MAX_BATCHES is not None:
        print(
            "\nTest run finished. The complete archive has NOT "
            "been assembled. Checkpoints are preserved."
        )
        print(
            "After checking the test, set MAX_BATCHES = None "
            "to continue with the full archive."
        )
        return

    # Assemble the final archive only after the full batch loop.
    checkpoint_files = sorted(CHECKPOINT_DIR.glob("*.csv"))

    if len(checkpoint_files) != len(batches):
        raise RuntimeError(
            "Not all archive batches are present. "
            "The final archive was not assembled."
        )

    print("\nAssembling the complete raw archive...")

    frames = []

    for path in checkpoint_files:
        frames.append(pd.read_csv(path))

    archive = pd.concat(frames, ignore_index=True)

    before = len(archive)
    archive = archive.drop_duplicates()
    after = len(archive)

    archive.to_csv(FINAL_OUTPUT, index=False)

    print("\nFULL ARCHIVE DOWNLOAD COMPLETE")
    print("Total records before deduplication:", before)
    print("Unique records:", after)
    print("Duplicate records removed:", before - after)
    print("Final file:", FINAL_OUTPUT)


if __name__ == "__main__":
    main()