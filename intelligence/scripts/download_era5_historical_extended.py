
"""
VanDrishti AI - Extended Historical ERA5 Weather Downloader

Downloads ERA5 daily weather for the existing 78 Uttarakhand
sampling locations.

Period:
    2023-03-01 to 2026-11-25

Features:
    - Three-month acquisition chunks
    - Ten locations per API request
    - Resumable CSV checkpoints
    - Individual raw API response files
    - Date/location/duplicate validation
    - Original October-November 2026 dataset preserved

ERA5 values are reanalysis estimates, not station observations.
"""

import csv
import json
import time
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "interim"
    / "weather_sampling_points.csv"
)

RAW_DIR = (
    BASE_DIR / "data" / "raw"
    / "weather" / "extended_historical"
)

CHECKPOINT_DIR = (
    BASE_DIR / "data" / "interim"
    / "weather_historical_checkpoints"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_daily_2023-03-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "era5_weather_extended_download_validation.txt"
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = date(2023, 3, 1)
END_DATE = date(2026, 11, 25)

BATCH_SIZE = 10
CHUNK_MONTHS = 3
MAX_ATTEMPTS = 5
REQUEST_DELAY_SECONDS = 1

DAILY_VARIABLES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
]

OUTPUT_COLUMNS = [
    "location_id",
    "requested_latitude",
    "requested_longitude",
    "returned_latitude",
    "returned_longitude",
    "elevation_m",
    "date",
    *DAILY_VARIABLES,
    "weather_model",
    "data_source",
]


def read_sampling_points():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        points = list(csv.DictReader(file))

    if len(points) != 78:
        raise ValueError(
            f"Expected 78 sampling locations, found {len(points)}."
        )

    required = {
        "location_id",
        "latitude",
        "longitude",
    }

    if not required.issubset(points[0].keys()):
        raise ValueError("Sampling-point columns are incomplete.")

    identifiers = set()

    for point in points:
        point["latitude"] = float(point["latitude"])
        point["longitude"] = float(point["longitude"])

        identifier = point["location_id"]

        if identifier in identifiers:
            raise ValueError(
                f"Duplicate location ID: {identifier}"
            )

        identifiers.add(identifier)

    return points


def add_months(value, months):
    month_index = value.year * 12 + value.month - 1 + months

    year = month_index // 12
    month = month_index % 12 + 1

    return date(year, month, 1)


def build_date_chunks():
    chunks = []
    current = START_DATE

    while current <= END_DATE:
        next_start = add_months(current, CHUNK_MONTHS)
        chunk_end = min(
            END_DATE,
            next_start - timedelta(days=1),
        )

        chunks.append((current, chunk_end))
        current = chunk_end + timedelta(days=1)

    return chunks


def expected_dates(start, end):
    dates = []
    current = start

    while current <= end:
        dates.append(current.isoformat())
        current += timedelta(days=1)

    return dates


def chunk_name(start, end):
    return (
        f"{start.isoformat()}_to_{end.isoformat()}"
    )


def checkpoint_paths(start, end, batch_number):
    label = chunk_name(start, end)
    batch_label = f"batch_{batch_number:02d}"

    csv_path = (
        CHECKPOINT_DIR
        / f"weather_{label}_{batch_label}.csv"
    )

    json_path = (
        RAW_DIR
        / f"weather_{label}_{batch_label}.json"
    )

    return csv_path, json_path


def validate_checkpoint(path, batch, start, end):
    if not path.exists():
        return False

    try:
        with open(path, "r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))

        expected = len(batch) * len(expected_dates(start, end))

        if len(rows) != expected:
            return False

        actual_keys = {
            (row["location_id"], row["date"])
            for row in rows
        }

        expected_keys = {
            (point["location_id"], day)
            for point in batch
            for day in expected_dates(start, end)
        }

        return actual_keys == expected_keys

    except Exception:
        return False


def request_batch(session, batch, start, end, chunk_label, batch_number):
    latitudes = ",".join(
        str(point["latitude"]) for point in batch
    )

    longitudes = ",".join(
        str(point["longitude"]) for point in batch
    )

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": "era5",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(
                f"  {chunk_label} | batch {batch_number} | "
                f"attempt {attempt}/{MAX_ATTEMPTS}"
            )

            response = session.get(
                API_URL,
                params=params,
                timeout=240,
            )

            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(
                    payload.get("reason", "API error")
                )

            if isinstance(payload, dict):
                results = [payload]
            elif isinstance(payload, list):
                results = payload
            else:
                raise ValueError("Unexpected API response.")

            if len(results) != len(batch):
                raise ValueError(
                    f"Expected {len(batch)} location responses; "
                    f"received {len(results)}."
                )

            RAW_DIR.mkdir(parents=True, exist_ok=True)

            _, raw_path = checkpoint_paths(
                start,
                end,
                batch_number,
            )

            temporary_path = raw_path.with_suffix(".tmp")

            with open(
                temporary_path,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(payload, file, indent=2)

            temporary_path.replace(raw_path)

            return results

        except Exception as error:
            print(f"  Request error: {error}")

            if attempt == MAX_ATTEMPTS:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("Batch request failed.")


def convert_to_records(batch, results, start, end):
    records = []
    expected = expected_dates(start, end)

    for point, result in zip(batch, results):
        daily = result.get("daily")

        if not daily or "time" not in daily:
            raise ValueError(
                f"Daily data missing for {point['location_id']}"
            )

        if daily["time"] != expected:
            raise ValueError(
                f"Unexpected date coverage for "
                f"{point['location_id']}: "
                f"{len(daily['time'])} dates returned; "
                f"{len(expected)} expected."
            )

        for variable in DAILY_VARIABLES:
            if variable not in daily:
                raise ValueError(
                    f"Missing variable {variable} for "
                    f"{point['location_id']}"
                )

            if len(daily[variable]) != len(expected):
                raise ValueError(
                    f"Length mismatch for {variable}."
                )

        for index, day in enumerate(expected):
            record = {
                "location_id": point["location_id"],
                "requested_latitude": point["latitude"],
                "requested_longitude": point["longitude"],
                "returned_latitude": result.get("latitude"),
                "returned_longitude": result.get("longitude"),
                "elevation_m": result.get("elevation"),
                "date": day,
                "weather_model": "ERA5",
                "data_source": (
                    "Open-Meteo Historical Weather API"
                ),
            }

            for variable in DAILY_VARIABLES:
                record[variable] = daily[variable][index]

            records.append(record)

    return records


def write_checkpoint(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(records)

    temporary_path.replace(path)


def consolidate_checkpoints(points, chunks, batches):
    all_records = []
    seen_keys = set()

    for start, end in chunks:
        for batch_number, batch in enumerate(batches, start=1):
            csv_path, _ = checkpoint_paths(
                start,
                end,
                batch_number,
            )

            if not validate_checkpoint(
                csv_path,
                batch,
                start,
                end,
            ):
                raise RuntimeError(
                    f"Checkpoint missing or invalid: {csv_path}"
                )

            with open(
                csv_path,
                "r",
                encoding="utf-8",
                newline="",
            ) as file:
                rows = list(csv.DictReader(file))

            for row in rows:
                key = (row["location_id"], row["date"])

                if key in seen_keys:
                    raise ValueError(
                        f"Duplicate location-date record: {key}"
                    )

                seen_keys.add(key)
                all_records.append(row)

    all_records.sort(
        key=lambda row: (
            row["location_id"],
            row["date"],
        )
    )

    expected_count = (
        len(points)
        * len(expected_dates(START_DATE, END_DATE))
    )

    if len(all_records) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} records, "
            f"received {len(all_records)}."
        )

    expected_locations = {
        point["location_id"] for point in points
    }

    actual_locations = {
        row["location_id"] for row in all_records
    }

    if actual_locations != expected_locations:
        raise ValueError("Location coverage mismatch.")

    for location in expected_locations:
        location_dates = {
            row["date"]
            for row in all_records
            if row["location_id"] == location
        }

        if location_dates != set(
            expected_dates(START_DATE, END_DATE)
        ):
            raise ValueError(
                f"Incomplete date coverage for {location}"
            )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = OUTPUT_FILE.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_COLUMNS,
        )

        writer.writeheader()
        writer.writerows(all_records)

    temporary_path.replace(OUTPUT_FILE)

    return all_records


def write_report(points, chunks, batches, records):
    dates = sorted({
        row["date"] for row in records
    })

    missing = {
        variable: sum(
            row[variable] in ("", None)
            for row in records
        )
        for variable in DAILY_VARIABLES
    }

    coordinates = {
        (
            row["returned_latitude"],
            row["returned_longitude"],
        )
        for row in records
    }

    lines = [
        "VANDRISHTI AI - EXTENDED ERA5 DOWNLOAD REPORT",
        "=" * 65,
        "Source: Open-Meteo Historical Weather API",
        "Model: ERA5",
        f"Start date: {START_DATE}",
        f"End date: {END_DATE}",
        f"Sampling locations: {len(points)}",
        f"Date chunks: {len(chunks)}",
        f"Location batches: {len(batches)}",
        f"Total API requests: {len(chunks) * len(batches)}",
        f"Daily records: {len(records)}",
        f"Distinct returned coordinates: {len(coordinates)}",
        f"Distinct dates: {len(dates)}",
        f"First returned date: {dates[0]}",
        f"Last returned date: {dates[-1]}",
        "",
        "Missing values:",
    ]

    for variable, count in missing.items():
        lines.append(f"{variable}: {count}")

    lines.extend([
        "",
        "Limitations:",
        "- ERA5 values are reanalysis estimates.",
        "- They are not direct station observations.",
        "- Multiple requested locations may share returned coordinates.",
        "- Missing values are preserved.",
        "- Historical data are not a live weather feed.",
        "",
        f"CSV output: {OUTPUT_FILE}",
        f"Raw API responses: {RAW_DIR}",
        f"Checkpoints: {CHECKPOINT_DIR}",
    ])

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    print("=" * 70)
    print("VANDRISHTI AI - EXTENDED ERA5 WEATHER ACQUISITION")
    print("=" * 70)

    points = read_sampling_points()
    chunks = build_date_chunks()

    batches = [
        points[index:index + BATCH_SIZE]
        for index in range(0, len(points), BATCH_SIZE)
    ]

    total_requests = len(chunks) * len(batches)
    completed = 0
    skipped = 0

    print(f"Locations: {len(points)}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Date chunks: {len(chunks)}")
    print(f"Location batches: {len(batches)}")
    print(f"Maximum requests: {total_requests}")
    print(f"Expected records: "
          f"{len(points) * len(expected_dates(START_DATE, END_DATE))}")

    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "VanDrishtiAI-Research/1.0"
        })

        for chunk_number, (start, end) in enumerate(
            chunks,
            start=1,
        ):
            label = chunk_name(start, end)

            print()
            print("=" * 65)
            print(
                f"CHUNK {chunk_number}/{len(chunks)}: {label}"
            )
            print("=" * 65)

            for batch_number, batch in enumerate(
                batches,
                start=1,
            ):
                checkpoint, _ = checkpoint_paths(
                    start,
                    end,
                    batch_number,
                )

                if validate_checkpoint(
                    checkpoint,
                    batch,
                    start,
                    end,
                ):
                    skipped += 1
                    completed += 1

                    print(
                        f"Already complete: {label}, "
                        f"batch {batch_number}"
                    )
                    continue

                results = request_batch(
                    session,
                    batch,
                    start,
                    end,
                    label,
                    batch_number,
                )

                records = convert_to_records(
                    batch,
                    results,
                    start,
                    end,
                )

                write_checkpoint(
                    checkpoint,
                    records,
                )

                completed += 1

                print(
                    f"Saved {len(records)} records. "
                    f"Progress: {completed}/{total_requests}"
                )

                time.sleep(REQUEST_DELAY_SECONDS)

    print()
    print("Consolidating and validating all checkpoints...")

    all_records = consolidate_checkpoints(
        points,
        chunks,
        batches,
    )

    write_report(
        points,
        chunks,
        batches,
        all_records,
    )

    print()
    print("=" * 70)
    print("EXTENDED ERA5 DOWNLOAD COMPLETED")
    print("=" * 70)
    print(f"Records: {len(all_records)}")
    print(f"Requests completed or skipped: {completed}")
    print(f"Existing checkpoints reused: {skipped}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")
    print("All structural validations passed.")


if __name__ == "__main__":
    main()
