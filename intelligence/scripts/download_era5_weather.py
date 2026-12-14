
"""
VanDrishti AI - Historical ERA5 Weather Downloader

Reads Uttarakhand sampling coordinates and downloads actual
historical ERA5 daily weather data from Open-Meteo.

Outputs:
  data/raw/weather/       Original API responses by batch
  data/processed/         Consolidated daily weather CSV
  reports/                Download and validation report

These are reanalysis model estimates, NOT station observations.
"""

import csv
import json
import time
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "interim" /
    "weather_sampling_points.csv"
)

RAW_DIR = BASE_DIR / "data" / "raw" / "weather"

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "era5_uttarakhand_daily_2026-10-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports" /
    "era5_weather_download_validation.txt"
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2026-10-01"
END_DATE = "2026-11-25"

BATCH_SIZE = 10
MAX_ATTEMPTS = 3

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
        raise FileNotFoundError(
            f"Sampling point file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        points = list(reader)

    if not points:
        raise ValueError("Sampling point file is empty.")

    for point in points:
        point["latitude"] = float(point["latitude"])
        point["longitude"] = float(point["longitude"])

    return points


def request_batch(session, batch, batch_number):
    latitudes = ",".join(
        str(point["latitude"]) for point in batch
    )

    longitudes = ",".join(
        str(point["longitude"]) for point in batch
    )

    params = {
        "latitude": latitudes,
        "longitude": longitudes,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": "era5",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(
                f"Batch {batch_number}: "
                f"attempt {attempt}/{MAX_ATTEMPTS}"
            )

            response = session.get(
                API_URL,
                params=params,
                timeout=180,
            )

            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(
                    payload.get("reason", "API returned an error")
                )

            if isinstance(payload, dict):
                results = [payload]
            elif isinstance(payload, list):
                results = payload
            else:
                raise ValueError("Unexpected API response format.")

            if len(results) != len(batch):
                raise ValueError(
                    f"Expected {len(batch)} locations, "
                    f"received {len(results)}."
                )

            # Preserve the original response for provenance.
            RAW_DIR.mkdir(parents=True, exist_ok=True)

            raw_file = (
                RAW_DIR /
                f"era5_batch_{batch_number:02d}.json"
            )

            with open(
                raw_file,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    payload,
                    file,
                    indent=2,
                )

            return results

        except Exception as error:
            print(f"Batch {batch_number} error: {error}")

            if attempt == MAX_ATTEMPTS:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("Batch download failed.")


def convert_to_records(batch, results):
    records = []

    for point, result in zip(batch, results):
        daily = result.get("daily")

        if not daily or "time" not in daily:
            raise ValueError(
                f"Daily weather data missing for "
                f"{point['location_id']}"
            )

        dates = daily["time"]

        for variable in DAILY_VARIABLES:
            if variable not in daily:
                raise ValueError(
                    f"Missing variable {variable} for "
                    f"{point['location_id']}"
                )

            if len(daily[variable]) != len(dates):
                raise ValueError(
                    f"Record count mismatch for {variable}"
                )

        for index, date in enumerate(dates):
            record = {
                "location_id": point["location_id"],
                "requested_latitude": point["latitude"],
                "requested_longitude": point["longitude"],
                "returned_latitude": result.get("latitude"),
                "returned_longitude": result.get("longitude"),
                "elevation_m": result.get("elevation"),
                "date": date,
                "weather_model": "ERA5",
                "data_source": "Open-Meteo Historical Weather API",
            }

            for variable in DAILY_VARIABLES:
                record[variable] = daily[variable][index]

            records.append(record)

    return records


def write_csv(records):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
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


def write_report(points, records, batch_count):
    dates = sorted(set(r["date"] for r in records))

    missing_counts = {
        variable: sum(
            r[variable] is None for r in records
        )
        for variable in DAILY_VARIABLES
    }

    unique_model_coordinates = len({
        (
            r["returned_latitude"],
            r["returned_longitude"],
        )
        for r in records
    })

    lines = [
        "VANDRISHTI AI - ERA5 WEATHER DOWNLOAD REPORT",
        "=" * 60,
        f"Source: Open-Meteo Historical Weather API",
        "Weather model: ERA5",
        f"Start date: {START_DATE}",
        f"End date: {END_DATE}",
        f"Sampling locations: {len(points)}",
        f"Download batches: {batch_count}",
        f"Daily records: {len(records)}",
        f"Unique returned model coordinates: {unique_model_coordinates}",
        f"Dates returned: {len(dates)}",
        f"First returned date: {dates[0] if dates else 'None'}",
        f"Last returned date: {dates[-1] if dates else 'None'}",
        "",
        "Missing values:",
    ]

    for variable, count in missing_counts.items():
        lines.append(f"{variable}: {count}")

    lines.extend([
        "",
        "Interpretation and limitations:",
        "- ERA5 values are reanalysis model estimates.",
        "- They are not direct weather-station measurements.",
        "- Multiple sampling points may share model coordinates.",
        "- Missing values are preserved, not fabricated.",
        "- Data are historical, not a live forecast.",
        "",
        f"CSV output: {OUTPUT_FILE}",
        f"Raw API responses: {RAW_DIR}",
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
    print("=" * 65)
    print("VANDRISHTI AI - ERA5 WEATHER DATA COLLECTION")
    print("=" * 65)

    points = read_sampling_points()

    print(f"Sampling locations: {len(points)}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Batch size: {BATCH_SIZE}")

    batches = [
        points[i:i + BATCH_SIZE]
        for i in range(0, len(points), BATCH_SIZE)
    ]

    all_records = []

    with requests.Session() as session:
        session.headers.update({
            "User-Agent": "VanDrishtiAI-Research/1.0"
        })

        for batch_number, batch in enumerate(
            batches,
            start=1,
        ):
            print()
            print(
                f"Processing batch {batch_number}/"
                f"{len(batches)}"
            )

            results = request_batch(
                session,
                batch,
                batch_number,
            )

            records = convert_to_records(
                batch,
                results,
            )

            all_records.extend(records)

            print(
                f"Batch records: {len(records)} | "
                f"Total collected: {len(all_records)}"
            )

            time.sleep(1)

    expected_records = len(points) * 56

    if len(all_records) != expected_records:
        raise RuntimeError(
            f"Expected {expected_records} records, "
            f"received {len(all_records)}. "
            "Final CSV was not written."
        )

    write_csv(all_records)

    write_report(
        points,
        all_records,
        len(batches),
    )

    print()
    print("=" * 65)
    print("WEATHER DOWNLOAD COMPLETED")
    print("=" * 65)
    print(f"Locations: {len(points)}")
    print(f"Batches: {len(batches)}")
    print(f"Daily records: {len(all_records)}")
    print(f"Expected records: {expected_records}")
    print(f"CSV: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")
    print("All expected records received.")


if __name__ == "__main__":
    main()
