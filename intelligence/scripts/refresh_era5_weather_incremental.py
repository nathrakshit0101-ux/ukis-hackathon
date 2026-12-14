
"""
VANDRISHTI AI
INCREMENTAL ERA5 WEATHER REFRESH

Purpose:
    Retrieve newly available ERA5 daily weather data for the existing
    78 Uttarakhand sampling locations without modifying historical files.

Safety:
    - Existing historical data is read-only.
    - Raw API responses are retained in timestamped run folders.
    - Only consecutive dates complete across all locations and variables
      are accepted into the incremental ledger.
    - Missing observations are never converted to zero or imputed.
    - Incomplete dates remain pending for a later refresh.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLING_FILE = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "interim"
    / "weather_sampling_points.csv"
)

HISTORICAL_FILE = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "processed"
    / "era5_uttarakhand_daily_2023-03-01_2026-11-25.csv"
)

INCREMENTAL_FILE = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "processed"
    / "era5_uttarakhand_daily_incremental.csv"
)

RAW_ROOT = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "raw"
    / "weather"
    / "incremental_era5_runs"
)

STATUS_ROOT = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "processed"
    / "weather_refresh_status"
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

BATCH_SIZE = 10
REQUEST_TIMEOUT_SECONDS = 120
REQUEST_PAUSE_SECONDS = 1

WEATHER_VARIABLES = [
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
    *WEATHER_VARIABLES,
    "weather_model",
    "data_source",
]

SOURCE_NAME = "Open-Meteo Historical Weather API"
MODEL_NAME = "ERA5"


# ============================================================
# UTILITIES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc)


def write_json_atomic(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)

    temporary.replace(path)


def write_csv_atomic(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def normalise_dates(frame: pd.DataFrame):
    frame = frame.copy()
    frame["date"] = pd.to_datetime(
        frame["date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")
    return frame


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_and_validate_inputs():
    require_file(SAMPLING_FILE)
    require_file(HISTORICAL_FILE)

    points = pd.read_csv(SAMPLING_FILE)
    historical = pd.read_csv(HISTORICAL_FILE)

    required_point_columns = {
        "location_id",
        "latitude",
        "longitude",
    }

    if not required_point_columns.issubset(points.columns):
        raise RuntimeError(
            "Sampling file missing columns: "
            f"{required_point_columns - set(points.columns)}"
        )

    if len(points) != 78:
        raise RuntimeError(
            f"Expected 78 sampling locations; found {len(points)}"
        )

    if points["location_id"].nunique() != 78:
        raise RuntimeError("Sampling location IDs are not unique.")

    required_history_columns = {
        "location_id",
        "requested_latitude",
        "requested_longitude",
        "date",
        *WEATHER_VARIABLES,
    }

    if not required_history_columns.issubset(historical.columns):
        raise RuntimeError(
            "Historical file missing columns: "
            f"{required_history_columns - set(historical.columns)}"
        )

    if historical["location_id"].nunique() != 78:
        raise RuntimeError(
            "Historical dataset does not contain exactly 78 locations."
        )

    points_check = points[
        ["location_id", "latitude", "longitude"]
    ].copy()

    history_check = (
        historical[
            [
                "location_id",
                "requested_latitude",
                "requested_longitude",
            ]
        ]
        .drop_duplicates()
        .rename(
            columns={
                "requested_latitude": "latitude",
                "requested_longitude": "longitude",
            }
        )
    )

    comparison = points_check.merge(
        history_check,
        on="location_id",
        how="outer",
        suffixes=("_sampling", "_history"),
        indicator=True,
    )

    if len(comparison) != 78:
        raise RuntimeError(
            "Sampling/history location ID sets do not match."
        )

    if not (comparison["_merge"] == "both").all():
        raise RuntimeError(
            "Sampling/history location ID mismatch."
        )

    latitude_match = (
        comparison["latitude_sampling"]
        - comparison["latitude_history"]
    ).abs() < 1e-9

    longitude_match = (
        comparison["longitude_sampling"]
        - comparison["longitude_history"]
    ).abs() < 1e-9

    if not latitude_match.all() or not longitude_match.all():
        raise RuntimeError(
            "Sampling coordinates differ from historical coordinates."
        )

    historical = normalise_dates(historical)

    if historical.duplicated(["location_id", "date"]).any():
        raise RuntimeError(
            "Historical dataset contains duplicate location/date rows."
        )

    latest_history_date = historical["date"].max()

    expected_history_end = "2026-11-25"

    if latest_history_date != expected_history_end:
        raise RuntimeError(
            "Historical endpoint differs from the expected immutable "
            f"baseline date. Found {latest_history_date}."
        )

    if historical[WEATHER_VARIABLES].isna().any().any():
        raise RuntimeError(
            "Historical baseline contains missing weather values."
        )

    return points, historical


# ============================================================
# EXISTING INCREMENTAL LEDGER
# ============================================================

def load_incremental_ledger(points):
    if not INCREMENTAL_FILE.exists():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    ledger = pd.read_csv(INCREMENTAL_FILE)

    if not set(OUTPUT_COLUMNS).issubset(ledger.columns):
        raise RuntimeError(
            "Existing incremental ledger has an unexpected schema."
        )

    ledger = ledger[OUTPUT_COLUMNS].copy()
    ledger = normalise_dates(ledger)

    if ledger.duplicated(["location_id", "date"]).any():
        raise RuntimeError(
            "Incremental ledger contains duplicate location/date rows."
        )

    expected_ids = set(points["location_id"])
    actual_ids = set(ledger["location_id"])

    if actual_ids - expected_ids:
        raise RuntimeError(
            "Incremental ledger contains unknown location IDs."
        )

    if not ledger.empty:
        coordinate_map = points.set_index("location_id")

        for row in ledger.itertuples(index=False):
            point = coordinate_map.loc[row.location_id]

            if abs(
                float(row.requested_latitude)
                - float(point["latitude"])
            ) > 1e-9:
                raise RuntimeError(
                    f"Latitude mismatch for {row.location_id}"
                )

            if abs(
                float(row.requested_longitude)
                - float(point["longitude"])
            ) > 1e-9:
                raise RuntimeError(
                    f"Longitude mismatch for {row.location_id}"
                )

    return ledger


# ============================================================
# FETCH AND PRESERVE RAW RESPONSES
# ============================================================

def fetch_batch(
    session,
    batch,
    start_date,
    end_date,
    raw_batch_path,
):
    params = {
        "latitude": ",".join(
            str(value) for value in batch["latitude"]
        ),
        "longitude": ",".join(
            str(value) for value in batch["longitude"]
        ),
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": "era5",
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    payload = response.json()

    # Save the exact response before interpreting it.
    raw_batch_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with raw_batch_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "request_parameters": params,
                "http_status": response.status_code,
                "response": payload,
            },
            handle,
            indent=2,
        )

    if isinstance(payload, dict):
        payload = [payload]

    if len(payload) != len(batch):
        raise RuntimeError(
            "API response count differs from requested locations."
        )

    records = []

    for (_, point), item in zip(batch.iterrows(), payload):
        daily = item.get("daily", {})

        returned_dates = daily.get("time", [])

        if not returned_dates:
            raise RuntimeError(
                f"No daily dates returned for {point['location_id']}"
            )

        returned_latitude = item.get("latitude")
        returned_longitude = item.get("longitude")
        elevation = item.get("elevation")

        for index, day in enumerate(returned_dates):
            row = {
                "location_id": point["location_id"],
                "requested_latitude": float(point["latitude"]),
                "requested_longitude": float(point["longitude"]),
                "returned_latitude": returned_latitude,
                "returned_longitude": returned_longitude,
                "elevation_m": elevation,
                "date": day,
                "weather_model": MODEL_NAME,
                "data_source": SOURCE_NAME,
            }

            for variable in WEATHER_VARIABLES:
                values = daily.get(variable, [])

                row[variable] = (
                    values[index]
                    if index < len(values)
                    else None
                )

            records.append(row)

    return records


# ============================================================
# COMPLETE-DATE VALIDATION
# ============================================================

def determine_contiguous_complete_dates(
    fetched,
    expected_start,
    requested_end,
):
    expected_dates = pd.date_range(
        expected_start,
        requested_end,
        freq="D",
    ).strftime("%Y-%m-%d").tolist()

    if fetched.empty:
        return [], expected_dates

    fetched = fetched.copy()

    for variable in WEATHER_VARIABLES:
        fetched[variable] = pd.to_numeric(
            fetched[variable],
            errors="coerce",
        )

    expected_locations = 78
    accepted_dates = []

    for day in expected_dates:
        day_rows = fetched[fetched["date"] == day]

        valid = (
            len(day_rows) == expected_locations
            and day_rows["location_id"].nunique()
            == expected_locations
            and not day_rows.duplicated(
                ["location_id", "date"]
            ).any()
        )

        if valid:
            valid = (
                day_rows[WEATHER_VARIABLES]
                .notna()
                .all()
                .all()
            )

        if not valid:
            # Do not accept later dates across a gap.
            break

        accepted_dates.append(day)

    pending_dates = expected_dates[len(accepted_dates):]

    return accepted_dates, pending_dates


# ============================================================
# MAIN REFRESH
# ============================================================

def main():
    run_started = utc_now()
    run_id = run_started.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]

    run_raw_dir = RAW_ROOT / run_id
    run_status_path = STATUS_ROOT / f"era5_incremental_{run_id}.json"

    print("=" * 65, flush=True)
    print("VANDRISHTI AI - INCREMENTAL ERA5 REFRESH", flush=True)
    print("=" * 65, flush=True)
    print("Run ID:", run_id, flush=True)

    status = {
        "run_id": run_id,
        "started_utc": run_started.isoformat(),
        "status": "RUNNING",
        "source": SOURCE_NAME,
        "weather_model": MODEL_NAME,
        "sampling_locations": 78,
        "variables": WEATHER_VARIABLES,
        "accepted_dates": [],
        "pending_dates": [],
        "records_added": 0,
        "batch_errors": [],
        "limitations": [
            "ERA5 is reanalysis/model-estimated weather, not station observations.",
            "Only complete consecutive dates are accepted.",
            "Incomplete dates are not imputed or converted to zero.",
            "API success does not imply that all requested dates contain data.",
        ],
    }

    write_json_atomic(run_status_path, status)

    try:
        points, historical = load_and_validate_inputs()
        ledger = load_incremental_ledger(points)

        if ledger.empty:
            expected_start = (
                pd.to_datetime(historical["date"].max())
                + timedelta(days=1)
            ).date()
        else:
            latest_incremental = pd.to_datetime(
                ledger["date"]
            ).max().date()

            expected_start = latest_incremental + timedelta(days=1)

        # The API's date boundary is not necessarily its latest
        # populated date. Null dates are handled below.
        requested_end = utc_now().date() - timedelta(days=1)

        print("Next expected date:", expected_start, flush=True)
        print("Requested API end date:", requested_end, flush=True)

        if expected_start > requested_end:
            status.update({
                "status": "NO_NEW_DATE_RANGE",
                "message": "No new date range to request yet.",
                "finished_utc": utc_now().isoformat(),
            })
            write_json_atomic(run_status_path, status)
            print("No new date range available.")
            return

        run_raw_dir.mkdir(parents=True, exist_ok=False)

        session = requests.Session()
        all_records = []
        batch_count = 0

        for start in range(0, len(points), BATCH_SIZE):
            batch = points.iloc[start:start + BATCH_SIZE]
            batch_number = start // BATCH_SIZE + 1
            batch_count += 1

            print(
                f"Requesting batch {batch_number}: "
                f"{len(batch)} locations",
                flush=True,
            )

            raw_path = (
                run_raw_dir
                / f"batch_{batch_number:02d}.json"
            )

            records = fetch_batch(
                session=session,
                batch=batch,
                start_date=expected_start.isoformat(),
                end_date=requested_end.isoformat(),
                raw_batch_path=raw_path,
            )

            all_records.extend(records)

            print(
                f"Batch {batch_number} received "
                f"{len(records)} location-date rows.",
                flush=True,
            )

            time.sleep(REQUEST_PAUSE_SECONDS)

        fetched = pd.DataFrame(all_records)

        if fetched.empty:
            raise RuntimeError("The API returned no weather records.")

        fetched = fetched[OUTPUT_COLUMNS].copy()
        fetched = normalise_dates(fetched)

        if fetched.duplicated(["location_id", "date"]).any():
            raise RuntimeError(
                "Fetched API records contain duplicate location/date rows."
            )

        accepted_dates, pending_dates = (
            determine_contiguous_complete_dates(
                fetched=fetched,
                expected_start=expected_start.isoformat(),
                requested_end=requested_end.isoformat(),
            )
        )

        if accepted_dates:
            accepted = fetched[
                fetched["date"].isin(accepted_dates)
            ].copy()

            if len(accepted) != 78 * len(accepted_dates):
                raise RuntimeError(
                    "Accepted row count does not match complete date coverage."
                )

            combined = pd.concat(
                [ledger, accepted],
                ignore_index=True,
            )

            combined = combined[OUTPUT_COLUMNS]
            combined = normalise_dates(combined)

            if combined.duplicated(
                ["location_id", "date"]
            ).any():
                raise RuntimeError(
                    "Combined incremental ledger has duplicate keys."
                )

            combined = combined.sort_values(
                ["location_id", "date"]
            ).reset_index(drop=True)

            write_csv_atomic(combined, INCREMENTAL_FILE)

            records_added = len(accepted)
        else:
            records_added = 0

        fetched_endpoints = (
            fetched.groupby("date")[WEATHER_VARIABLES]
            .count()
            .to_dict(orient="index")
        )

        status.update({
            "status": (
                "SUCCESS_WITH_PENDING_DATES"
                if pending_dates
                else "SUCCESS"
            ),
            "requested_start_date": expected_start.isoformat(),
            "requested_end_date": requested_end.isoformat(),
            "accepted_dates": accepted_dates,
            "pending_dates": pending_dates,
            "records_added": records_added,
            "incremental_ledger": str(INCREMENTAL_FILE),
            "incremental_ledger_rows": (
                len(ledger) + records_added
            ),
            "batches_completed": batch_count,
            "raw_response_directory": str(run_raw_dir),
            "daily_non_null_counts": fetched_endpoints,
            "finished_utc": utc_now().isoformat(),
        })

        write_json_atomic(run_status_path, status)

        print("\n========== REFRESH RESULT ==========", flush=True)
        print("Status:", status["status"], flush=True)
        print("Accepted dates:", accepted_dates, flush=True)
        print("Pending dates:", pending_dates, flush=True)
        print("New records:", records_added, flush=True)
        print("Ledger:", INCREMENTAL_FILE, flush=True)
        print("Raw responses:", run_raw_dir, flush=True)
        print("Status report:", run_status_path, flush=True)

    except Exception as exc:
        status.update({
            "status": "FAILED",
            "error": str(exc),
            "finished_utc": utc_now().isoformat(),
        })

        write_json_atomic(run_status_path, status)

        print("\nREFRESH FAILED:", str(exc), flush=True)
        raise


if __name__ == "__main__":
    main()
