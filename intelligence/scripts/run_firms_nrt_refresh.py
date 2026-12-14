
"""
VANDRISHTI AI
NASA FIRMS VIIRS NOAA-21 NRT REFRESH ORCHESTRATOR

Purpose:
    1. Fetch a rolling five-day NASA FIRMS NRT window.
    2. Preserve raw NASA responses as immutable snapshots.
    3. Maintain a cumulative, deduplicated Uttarakhand NRT ledger.
    4. Preserve historical SP observations.
    5. Rebuild all source-aware fire-intelligence products.
    6. Roll back production files if processing fails.
    7. Publish machine-readable refresh and freshness status.

FIRMS observations are satellite thermal anomalies,
not independently verified fire incidents.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import requests

from dotenv import load_dotenv
from shapely import make_valid
from shapely.geometry import Point, shape
from shapely.ops import unary_union


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"
SCRIPT_DIR = BASE_DIR / "scripts"
INTERIM_DIR = BASE_DIR / "data" / "interim"

BOUNDARY_FILE = RAW_DIR / "uttarakhand_boundary.geojson"

CLEANED_FILE = (
    PROCESSED_DIR / "firms_uttarakhand_noaa21_cleaned.csv"
)

FEATURES_FILE = (
    PROCESSED_DIR / "firms_uttarakhand_noaa21_features.csv"
)

NRT_SNAPSHOT_DIR = RAW_DIR / "firms_nrt_snapshots"

NRT_LEDGER_FILE = (
    PROCESSED_DIR / "firms_uttarakhand_noaa21_nrt_ledger.csv"
)

STATUS_FILE = (
    PROCESSED_DIR / "firms_nrt_refresh_status.json"
)

LOG_DIR = REPORT_DIR / "firms_nrt_refresh_logs"

LOCK_FILE = INTERIM_DIR / "firms_nrt_refresh.lock"

SOURCE = "VIIRS_NOAA21_NRT"
SP_SOURCE = "VIIRS_NOAA21_SP"

BBOX = "77.5,28.4,81.1,31.5"
DAY_RANGE = 5

REQUEST_TIMEOUT_SECONDS = 90

OBSERVATION_KEY = [
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
]

REQUIRED_NASA_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "frp",
    "daynight",
    "version",
}

REQUIRED_CLEANED_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
    "acq_time",
    "satellite",
    "instrument",
    "confidence",
    "frp",
    "daynight",
    "data_source",
    "state",
}

LEDGER_COLUMNS = sorted(
    REQUIRED_CLEANED_COLUMNS
    | {
        "bright_ti4",
        "scan",
        "track",
        "version",
        "bright_ti5",
        "type",
    }
)

DOWNSTREAM_SCRIPTS = [
    "build_firms_archive_features.py",
    "build_firms_source_aware_grid_summary.py",
    "build_source_aware_recurrence.py",
    "build_firms_grid_intelligence.py",
    "build_fire_intelligence_package.py",
    "build_fire_event_intelligence.py",
]

# Every production output modified by this refresh must be backed up.
PRODUCTION_FILES = [
    CLEANED_FILE,
    FEATURES_FILE,
    NRT_LEDGER_FILE,

    PROCESSED_DIR / "firms_uttarakhand_monthly_grid_source_summary.csv",
    PROCESSED_DIR / "firms_uttarakhand_source_aware_recurrence.csv",
    PROCESSED_DIR / "firms_uttarakhand_grid_intelligence.csv",

    PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.csv",
    PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.json",
    PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.geojson",

    REPORT_DIR / "firms_source_aware_recurrence_summary.csv",
    REPORT_DIR / "firms_fire_intelligence_validation.txt",

    PROCESSED_DIR / "fire_intelligence" / "fire_events.csv",
    PROCESSED_DIR / "fire_intelligence" / "fire_events.json",
    PROCESSED_DIR / "fire_intelligence" / "fire_events.geojson",
    PROCESSED_DIR / "fire_intelligence" / "fire_event_observation_assignments.csv",

    REPORT_DIR / "fire_event_intelligence_validation.txt",
]

# These scripts explicitly refuse to overwrite existing files.
# They are backed up first, then cleared before rebuilding.
PROTECTED_REBUILD_OUTPUTS = [
    FEATURES_FILE,
    PROCESSED_DIR / "firms_uttarakhand_source_aware_recurrence.csv",
    REPORT_DIR / "firms_source_aware_recurrence_summary.csv",
]


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def utc_now():
    return datetime.now(timezone.utc)


def utc_stamp():
    return utc_now().strftime("%Y%m%dT%H%M%SZ")


def atomic_write_csv(data, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_name(
        destination.name + ".tmp"
    )

    try:
        data.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(data, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_name(
        destination.name + ".tmp"
    )

    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_previous_status():
    if not STATUS_FILE.exists():
        return {}

    try:
        with open(STATUS_FILE, "r", encoding="utf-8") as file:
            result = json.load(file)

        return result if isinstance(result, dict) else {}

    except Exception:
        print("Warning: previous refresh status could not be read.")
        return {}


def safe_error_message(error, secret):
    message = str(error)

    if secret:
        message = message.replace(secret, "[REDACTED]")

    return message[:2000]


def observation_key_set(data):
    if data.empty:
        return set()

    return set(
        data[OBSERVATION_KEY].itertuples(
            index=False,
            name=None,
        )
    )


# ============================================================
# 3. SINGLE-RUN LOCK
# ============================================================

def acquire_lock():
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    descriptor = None

    try:
        descriptor = os.open(
            LOCK_FILE,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
        )

        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            descriptor = None

            file.write(
                json.dumps({
                    "pid": os.getpid(),
                    "started_utc": utc_now().isoformat(),
                })
            )

            file.flush()
            os.fsync(file.fileno())

    except FileExistsError:
        raise RuntimeError(
            "Another FIRMS refresh appears to be running. "
            f"Lock file: {LOCK_FILE}. "
            "Check for an active process before removing a stale lock."
        )

    except Exception:
        if descriptor is not None:
            os.close(descriptor)

        if LOCK_FILE.exists():
            LOCK_FILE.unlink()

        raise


def release_lock():
    if LOCK_FILE.exists():
        LOCK_FILE.unlink()


# ============================================================
# 4. NASA FIRMS DOWNLOAD
# ============================================================

def download_nrt_snapshot(secret):
    """
    Download and preserve the raw NASA response.

    The response is saved before HTTP or CSV validation.
    The API key is never printed or stored in status metadata.
    """

    url = (
        "https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
        f"{secret}/{SOURCE}/{BBOX}/{DAY_RANGE}"
    )

    print("\nConnecting to NASA FIRMS...")
    print("Source:", SOURCE)
    print("Requested rolling window:", DAY_RANGE, "days")

    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    NRT_SNAPSHOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    snapshot_file = (
        NRT_SNAPSHOT_DIR
        / (
            f"firms_viirs_noaa21_nrt_"
            f"{utc_stamp()}_{uuid4().hex[:8]}.csv"
        )
    )

    # Preserve even unsuccessful HTTP responses for diagnosis.
    snapshot_file.write_bytes(response.content)

    print("Raw response preserved:", snapshot_file)

    response.raise_for_status()

    if response.status_code == 204:
        return (
            pd.DataFrame(columns=sorted(REQUIRED_NASA_COLUMNS)),
            snapshot_file,
        )

    if not response.text.strip():
        raise ValueError(
            "NASA returned an empty HTTP 200 response. "
            "This cannot safely be treated as a valid empty dataset."
        )

    try:
        data = pd.read_csv(StringIO(response.text))

    except Exception as error:
        raise ValueError(
            "NASA response could not be parsed as CSV. "
            "The original response was preserved."
        ) from error

    missing = REQUIRED_NASA_COLUMNS - set(data.columns)

    if missing:
        raise ValueError(
            "NASA response is missing required columns: "
            f"{sorted(missing)}. The original response was preserved."
        )

    return data, snapshot_file


# ============================================================
# 5. NASA RESPONSE VALIDATION
# ============================================================

def validate_nasa_observations(data):
    if data.empty:
        print("NASA returned a valid empty observation table.")
        return data.copy()

    data = data.copy()

    for column in ["latitude", "longitude", "frp", "acq_time"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    numeric = data[
        ["latitude", "longitude", "frp", "acq_time"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError(
            "NASA response contains missing or non-finite numeric values."
        )

    if not data["latitude"].between(-90, 90).all():
        raise ValueError("NASA response contains invalid latitudes.")

    if not data["longitude"].between(-180, 180).all():
        raise ValueError("NASA response contains invalid longitudes.")

    if (data["frp"] < 0).any():
        raise ValueError("NASA response contains negative FRP values.")

    data["acq_time"] = data["acq_time"].astype("int64")

    if not data["acq_time"].between(0, 2359).all():
        raise ValueError("NASA response contains invalid HHMM values.")

    hhmm = data["acq_time"].astype(str).str.zfill(4)

    hours = pd.to_numeric(hhmm.str[:2], errors="coerce")
    minutes = pd.to_numeric(hhmm.str[2:], errors="coerce")

    valid_hhmm = (
        hours.between(0, 23)
        & minutes.between(0, 59)
    )

    if not valid_hhmm.all():
        raise ValueError(
            "NASA response contains invalid acquisition times."
        )

    data["acq_date"] = pd.to_datetime(
        data["acq_date"],
        errors="coerce",
    )

    if data["acq_date"].isna().any():
        raise ValueError(
            "NASA response contains invalid acquisition dates."
        )

    data["acq_date"] = data["acq_date"].dt.strftime("%Y-%m-%d")

    data["satellite"] = data["satellite"].astype(str).str.upper()
    data["instrument"] = data["instrument"].astype(str).str.upper()
    data["version"] = data["version"].astype(str).str.upper()

    if not data["satellite"].eq("N21").all():
        raise ValueError(
            "Unexpected satellite identity. Expected NOAA-21 (N21)."
        )

    if not data["instrument"].eq("VIIRS").all():
        raise ValueError(
            "Unexpected instrument identity. Expected VIIRS."
        )

    if not data["version"].str.contains("NRT", regex=False).all():
        raise ValueError(
            "NASA response contains records without an NRT version marker."
        )

    data["confidence"] = (
        data["confidence"].astype(str).str.lower()
    )

    if not data["confidence"].isin(["l", "n", "h"]).all():
        raise ValueError("Unexpected NASA confidence values.")

    data["daynight"] = (
        data["daynight"].astype(str).str.upper()
    )

    if not data["daynight"].isin(["D", "N"]).all():
        raise ValueError("Unexpected NASA day/night values.")

    data["data_source"] = SOURCE
    data["state"] = "Uttarakhand"

    if "type" not in data.columns:
        data["type"] = np.nan

    if data[OBSERVATION_KEY].isna().any().any():
        raise ValueError(
            "NASA response contains incomplete observation keys."
        )

    if data.duplicated(OBSERVATION_KEY).any():
        print(
            "Note: duplicate observation keys exist in the NASA batch; "
            "the cumulative ledger will resolve them."
        )

    print("NASA response rows validated:", len(data))

    return data


# ============================================================
# 6. UTTARAKHAND BOUNDARY
# ============================================================

def load_uttarakhand_boundary():
    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(BOUNDARY_FILE)

    with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
        boundary_data = json.load(file)

    geometries = [
        shape(feature["geometry"])
        for feature in boundary_data.get("features", [])
        if feature.get("geometry")
    ]

    if not geometries:
        raise ValueError(
            "No geometry found in Uttarakhand boundary file."
        )

    geometries = [
        make_valid(geometry)
        for geometry in geometries
    ]

    boundary = unary_union(geometries)

    if boundary.is_empty or not boundary.is_valid:
        raise ValueError(
            "Uttarakhand boundary is empty or invalid."
        )

    return boundary


def filter_to_uttarakhand(data):
    boundary = load_uttarakhand_boundary()

    if data.empty:
        return data.copy(), 0

    inside = data.apply(
        lambda row: boundary.covers(
            Point(
                float(row["longitude"]),
                float(row["latitude"]),
            )
        ),
        axis=1,
    )

    filtered = data.loc[inside].copy()

    outside_count = int((~inside).sum())

    filtered["state"] = "Uttarakhand"

    print("NASA observations inside Uttarakhand:", len(filtered))
    print("NASA observations outside Uttarakhand:", outside_count)

    return filtered, outside_count


# ============================================================
# 7. NRT LEDGER
# ============================================================

def normalize_observation_keys(data):
    data = data.copy()

    for column in ["latitude", "longitude"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise",
        )

    data["acq_date"] = pd.to_datetime(
        data["acq_date"],
        errors="raise",
    ).dt.strftime("%Y-%m-%d")

    data["acq_time"] = pd.to_numeric(
        data["acq_time"],
        errors="raise",
    ).astype("int64")

    data["satellite"] = data["satellite"].astype(str).str.upper()
    data["instrument"] = data["instrument"].astype(str).str.upper()

    return data


def load_existing_nrt_ledger():
    """
    Prefer the cumulative ledger.

    On the first run, seed it from the existing cleaned dataset.
    """

    if NRT_LEDGER_FILE.exists():
        try:
            ledger = pd.read_csv(
                NRT_LEDGER_FILE,
                low_memory=False,
            )

        except pd.errors.EmptyDataError:
            raise ValueError(
                "Existing NRT ledger is empty and has no CSV header. "
                "Inspect it before continuing."
            )

    else:
        if not CLEANED_FILE.exists():
            raise FileNotFoundError(
                "Cannot seed NRT ledger: existing cleaned FIRMS "
                "dataset does not exist."
            )

        existing = pd.read_csv(
            CLEANED_FILE,
            low_memory=False,
        )

        if "data_source" not in existing.columns:
            raise ValueError(
                "Existing cleaned dataset has no data_source column."
            )

        ledger = existing.loc[
            existing["data_source"] == SOURCE
        ].copy()

        print(
            "First refresh: seeded NRT ledger from existing cleaned data:",
            len(ledger),
        )

    if not ledger.empty:
        missing = set(OBSERVATION_KEY) - set(ledger.columns)

        if missing:
            raise ValueError(
                "Existing NRT ledger is missing key fields: "
                f"{sorted(missing)}"
            )

        if "data_source" not in ledger.columns:
            ledger["data_source"] = SOURCE

        if not ledger["data_source"].eq(SOURCE).all():
            raise ValueError(
                "NRT ledger contains unexpected data-source labels."
            )

        ledger = normalize_observation_keys(ledger)

        if ledger[OBSERVATION_KEY].isna().any().any():
            raise ValueError(
                "Existing NRT ledger contains incomplete observation keys."
            )

        if ledger.duplicated(OBSERVATION_KEY).any():
            raise ValueError(
                "Existing NRT ledger contains duplicate observation keys. "
                "Resolve this before refreshing."
            )

    return ledger


def update_nrt_ledger(existing_ledger, new_observations):
    """
    Append new observations and retain the latest fetched
    record when NASA revises an observation with the same key.
    """

    existing_ledger = existing_ledger.copy()
    new_observations = new_observations.copy()

    if not existing_ledger.empty:
        existing_ledger = normalize_observation_keys(
            existing_ledger
        )

    if not new_observations.empty:
        new_observations = normalize_observation_keys(
            new_observations
        )

    previous_keys = observation_key_set(existing_ledger)
    fetched_keys = observation_key_set(new_observations)

    combined = pd.concat(
        [existing_ledger, new_observations],
        ignore_index=True,
        sort=False,
    )

    if combined.empty:
        empty_ledger = pd.DataFrame(columns=LEDGER_COLUMNS)

        statistics = {
            "previous_rows": len(existing_ledger),
            "fetched_inside_state": len(new_observations),
            "new_unique_observations": 0,
            "overlapping_observation_keys": 0,
            "duplicate_or_revision_rows_removed": 0,
            "final_ledger_rows": 0,
        }

        return empty_ledger, statistics

    before_deduplication = len(combined)

    combined = combined.drop_duplicates(
        subset=OBSERVATION_KEY,
        keep="last",
    ).reset_index(drop=True)

    combined["data_source"] = SOURCE
    combined["state"] = "Uttarakhand"

    if "type" not in combined.columns:
        combined["type"] = np.nan

    if combined[OBSERVATION_KEY].isna().any().any():
        raise ValueError(
            "NRT ledger contains incomplete observation keys."
        )

    if combined.duplicated(OBSERVATION_KEY).any():
        raise ValueError(
            "NRT ledger still contains duplicate observations."
        )

    final_keys = observation_key_set(combined)

    new_unique = len(fetched_keys - previous_keys)
    overlapping = len(fetched_keys & previous_keys)

    if final_keys != previous_keys.union(fetched_keys):
        raise ValueError(
            "NRT ledger key preservation check failed."
        )

    statistics = {
        "previous_rows": len(existing_ledger),
        "fetched_inside_state": len(new_observations),
        "new_unique_observations": new_unique,
        "overlapping_observation_keys": overlapping,
        "duplicate_or_revision_rows_removed": (
            before_deduplication - len(combined)
        ),
        "final_ledger_rows": len(combined),
    }

    return combined, statistics


# ============================================================
# 8. REBUILD COMBINED CLEANED DATASET
# ============================================================

def build_combined_cleaned_dataset(nrt_ledger):
    if not CLEANED_FILE.exists():
        raise FileNotFoundError(CLEANED_FILE)

    existing = pd.read_csv(
        CLEANED_FILE,
        low_memory=False,
    )

    missing = REQUIRED_CLEANED_COLUMNS - set(existing.columns)

    if missing:
        raise ValueError(
            "Existing cleaned dataset is missing required fields: "
            f"{sorted(missing)}"
        )

    sp = existing.loc[
        existing["data_source"] == SP_SOURCE
    ].copy()

    unexpected = (
        set(existing["data_source"].dropna().unique())
        - {SP_SOURCE, SOURCE}
    )

    if unexpected:
        raise ValueError(
            "Unexpected sources in existing cleaned data: "
            f"{sorted(unexpected)}"
        )

    if sp.empty:
        raise ValueError(
            "Historical SP observations are missing. "
            "Refresh will not replace the dataset."
        )

    sp_count_before = len(sp)

    combined = pd.concat(
        [sp, nrt_ledger],
        ignore_index=True,
        sort=False,
    )

    combined["data_source"] = combined["data_source"].astype(str)

    if not combined["data_source"].isin(
        [SP_SOURCE, SOURCE]
    ).all():
        raise ValueError(
            "Combined dataset contains an unexpected source."
        )

    required_column_list = sorted(REQUIRED_CLEANED_COLUMNS)

    if combined[required_column_list].isna().any().any():
        raise ValueError(
            "Combined cleaned dataset contains missing required values."
        )

    combined = normalize_observation_keys(combined)

    if combined.duplicated(OBSERVATION_KEY).any():
        raise ValueError(
            "Combined dataset contains duplicate observation keys."
        )

    sp_count_after = int(
        combined["data_source"].eq(SP_SOURCE).sum()
    )

    if sp_count_after != sp_count_before:
        raise ValueError(
            "Historical SP observation count changed during refresh."
        )

    nrt_count = int(
        combined["data_source"].eq(SOURCE).sum()
    )

    if nrt_count != len(nrt_ledger):
        raise ValueError(
            "NRT ledger row count does not match combined dataset."
        )

    combined = combined.sort_values(
        ["acq_date", "acq_time", "data_source"]
    ).reset_index(drop=True)

    print("\nCOMBINED CLEANED DATASET")
    print("Historical SP observations:", sp_count_after)
    print("Cumulative NRT observations:", nrt_count)
    print("Total observations:", len(combined))

    return combined


# ============================================================
# 9. BACKUP AND ROLLBACK
# ============================================================

def create_backup(run_id):
    backup_dir = (
        INTERIM_DIR
        / "firms_nrt_refresh_backups"
        / run_id
    )

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    existed_before = {}

    try:
        for source_file in PRODUCTION_FILES:
            existed_before[str(source_file)] = source_file.exists()

            if source_file.exists():
                relative = source_file.relative_to(BASE_DIR)

                destination = backup_dir / relative
                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                shutil.copy2(
                    source_file,
                    destination,
                )

    except Exception:
        shutil.rmtree(
            backup_dir,
            ignore_errors=True,
        )
        raise

    return backup_dir, existed_before


def rollback(backup_dir, existed_before):
    print("\nROLLING BACK PRODUCTION OUTPUTS...")

    for source_file in PRODUCTION_FILES:
        key = str(source_file)
        existed = existed_before.get(key, False)

        if existed:
            relative = source_file.relative_to(BASE_DIR)
            backup_file = backup_dir / relative

            if not backup_file.exists():
                raise RuntimeError(
                    f"Required backup is missing: {backup_file}"
                )

            source_file.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                backup_file,
                source_file,
            )

        elif source_file.exists():
            source_file.unlink()

    print("Production outputs restored from backup.")


def prepare_downstream_outputs_for_rebuild():
    """
    Clear only outputs whose builders refuse to overwrite existing files.

    This function must only be called after a complete backup exists.
    """

    print("\nPreparing protected outputs for rebuilding...")

    for output_file in PROTECTED_REBUILD_OUTPUTS:
        if output_file.exists():
            output_file.unlink()
            print("Cleared backed-up output:", output_file)


# ============================================================
# 10. RUN DOWNSTREAM PIPELINE
# ============================================================

def run_downstream_pipeline():
    for script_name in DOWNSTREAM_SCRIPTS:
        script_path = SCRIPT_DIR / script_name

        if not script_path.exists():
            raise FileNotFoundError(
                f"Required downstream script not found: {script_path}"
            )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_file = (
        LOG_DIR
        / f"firms_refresh_{utc_stamp()}_{uuid4().hex[:6]}.log"
    )

    with open(log_file, "w", encoding="utf-8") as log:
        for script_name in DOWNSTREAM_SCRIPTS:
            script_path = SCRIPT_DIR / script_name

            print("\n" + "=" * 70)
            print("RUNNING:", script_name)
            print("=" * 70)

            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            log.write(
                f"\n\n{'=' * 70}\n"
                f"SCRIPT: {script_name}\n"
                f"RETURN CODE: {result.returncode}\n"
                f"{'=' * 70}\n"
            )

            log.write(result.stdout or "")
            log.write("\n--- STDERR ---\n")
            log.write(result.stderr or "")
            log.flush()

            if result.stdout:
                print(result.stdout)

            if result.returncode != 0:
                raise RuntimeError(
                    f"Downstream script failed: {script_name}. "
                    f"See execution log: {log_file}"
                )

            if result.stderr.strip():
                print(
                    "The script wrote messages to stderr. "
                    "They have been preserved in the execution log."
                )

            print("PASS:", script_name)

    print("\nDownstream execution log:", log_file)

    return log_file


# ============================================================
# 11. FINAL OUTPUT VALIDATION
# ============================================================

def validate_final_outputs(expected_ledger_rows):
    required_outputs = [
        CLEANED_FILE,
        FEATURES_FILE,
        NRT_LEDGER_FILE,

        PROCESSED_DIR / "firms_uttarakhand_monthly_grid_source_summary.csv",
        PROCESSED_DIR / "firms_uttarakhand_source_aware_recurrence.csv",
        PROCESSED_DIR / "firms_uttarakhand_grid_intelligence.csv",

        PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.csv",
        PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.json",
        PROCESSED_DIR / "firms_uttarakhand_fire_intelligence.geojson",

        REPORT_DIR / "firms_source_aware_recurrence_summary.csv",
        REPORT_DIR / "firms_fire_intelligence_validation.txt",

        PROCESSED_DIR / "fire_intelligence" / "fire_events.csv",
        PROCESSED_DIR / "fire_intelligence" / "fire_events.json",
        PROCESSED_DIR / "fire_intelligence" / "fire_events.geojson",
        PROCESSED_DIR / "fire_intelligence" / "fire_event_observation_assignments.csv",

        REPORT_DIR / "fire_event_intelligence_validation.txt",
    ]

    missing = [
        str(path)
        for path in required_outputs
        if not path.exists()
    ]

    if missing:
        raise RuntimeError(
            "Refresh pipeline did not produce all expected outputs: "
            f"{missing}"
        )

    cleaned = pd.read_csv(
        CLEANED_FILE,
        usecols=["data_source"],
    )

    features = pd.read_csv(
        FEATURES_FILE,
        usecols=["data_source"],
    )

    ledger = pd.read_csv(
        NRT_LEDGER_FILE,
        low_memory=False,
    )

    cleaned_counts = cleaned["data_source"].value_counts().to_dict()
    feature_counts = features["data_source"].value_counts().to_dict()

    if cleaned_counts != feature_counts:
        raise RuntimeError(
            "Cleaned and feature source counts do not match."
        )

    cleaned_nrt_count = int(
        cleaned["data_source"].eq(SOURCE).sum()
    )

    if cleaned_nrt_count != expected_ledger_rows:
        raise RuntimeError(
            "Final cleaned NRT count does not match the NRT ledger."
        )

    if len(ledger) != expected_ledger_rows:
        raise RuntimeError(
            "Persisted NRT ledger row count does not match expectation."
        )

    print("\nFINAL OUTPUT VALIDATION PASSED")
    print("Cleaned source counts:", cleaned_counts)
    print("Feature source counts:", feature_counts)
    print("NRT ledger rows:", len(ledger))

    return cleaned_counts


# ============================================================
# 12. MAIN REFRESH
# ============================================================

def main():
    started = utc_now()
    run_id = utc_stamp() + "_" + uuid4().hex[:8]

    previous_status = read_previous_status()

    load_dotenv(BASE_DIR / ".env")

    secret = os.getenv("NASA_FIRMS_MAP_KEY")

    if not secret:
        raise ValueError(
            "NASA_FIRMS_MAP_KEY is missing. "
            "Check intelligence/.env."
        )

    print("=" * 70)
    print("VANDRISHTI AI - NASA FIRMS NRT REFRESH")
    print("=" * 70)

    print("Run ID:", run_id)
    print("Started UTC:", started.isoformat())
    print("Source:", SOURCE)
    print("Window:", DAY_RANGE, "days")

    lock_acquired = False
    backup_dir = None
    existed_before = {}
    backup_created = False

    snapshot_file = None
    ledger_statistics = {}

    outside_state_count = 0
    fetched_count = 0
    inside_state_count = 0

    latest_acquisition_date = None
    log_file = None

    production_modified = False

    try:
        # Acquire the lock inside the protected try/finally.
        acquire_lock()
        lock_acquired = True

        # Fetch and preserve the raw NASA response.
        downloaded, snapshot_file = download_nrt_snapshot(secret)

        fetched_count = len(downloaded)

        # Validate source identity, schema and observation values.
        validated = validate_nasa_observations(downloaded)

        # Filter using the Uttarakhand state boundary.
        inside_state, outside_state_count = (
            filter_to_uttarakhand(validated)
        )

        inside_state_count = len(inside_state)

        # Load cumulative NRT history.
        existing_ledger = load_existing_nrt_ledger()

        # Update and deduplicate the ledger.
        updated_ledger, ledger_statistics = update_nrt_ledger(
            existing_ledger,
            inside_state,
        )

        # Rebuild combined cleaned data in memory.
        combined_cleaned = build_combined_cleaned_dataset(
            updated_ledger
        )

        # Back up every production output before modifying anything.
        backup_dir, existed_before = create_backup(run_id)
        backup_created = True

        # Only now clear outputs whose builders refuse overwriting.
        prepare_downstream_outputs_for_rebuild()

        # Persist the cumulative ledger and combined cleaned dataset.
        production_modified = True

        atomic_write_csv(
            updated_ledger,
            NRT_LEDGER_FILE,
        )

        atomic_write_csv(
            combined_cleaned,
            CLEANED_FILE,
        )

        # Rebuild the complete source-aware downstream products.
        log_file = run_downstream_pipeline()

        # Validate all final products and source totals.
        source_counts = validate_final_outputs(
            expected_ledger_rows=len(updated_ledger)
        )

        if not updated_ledger.empty:
            latest_date = pd.to_datetime(
                updated_ledger["acq_date"],
                errors="coerce",
            ).max()

            if pd.notna(latest_date):
                latest_acquisition_date = latest_date.strftime(
                    "%Y-%m-%d"
                )

        finished = utc_now()

        success_status = {
            "status": "SUCCESS",
            "run_id": run_id,
            "source": SOURCE,
            "started_utc": started.isoformat(),
            "finished_utc": finished.isoformat(),
            "last_attempt_utc": started.isoformat(),
            "last_success_utc": finished.isoformat(),
            "fetch_window_days": DAY_RANGE,
            "rows_fetched_from_nasa": fetched_count,
            "rows_inside_uttarakhand": inside_state_count,
            "rows_outside_uttarakhand": outside_state_count,
            "nrt_ledger": ledger_statistics,
            "source_counts_in_final_features": source_counts,
            "latest_acquisition_date_utc": latest_acquisition_date,
            "raw_snapshot": str(snapshot_file),
            "execution_log": str(log_file),
            "interpretation": (
                "NASA FIRMS near-real-time satellite thermal "
                "observations. These are candidate detections, "
                "not independently verified fire incidents."
            ),
            "warning": (
                "Successful retrieval does not establish that every "
                "active fire was detected. NASA NRT availability and "
                "acquisition latency can vary. An empty successful "
                "response does not prove that no fires occurred."
            ),
        }

        # Write success status before discarding the backup.
        atomic_write_json(
            success_status,
            STATUS_FILE,
        )

        shutil.rmtree(
            backup_dir,
            ignore_errors=True,
        )

        print("\n" + "=" * 70)
        print("NASA FIRMS NRT REFRESH COMPLETED SUCCESSFULLY")
        print("=" * 70)

        print("Latest acquisition date:", latest_acquisition_date)
        print("Status file:", STATUS_FILE)

    except Exception as error:
        print("\nREFRESH FAILED")
        print(safe_error_message(error, secret))

        rollback_succeeded = None

        if backup_created and production_modified and backup_dir is not None:
            try:
                rollback(
                    backup_dir,
                    existed_before,
                )

                rollback_succeeded = True

            except Exception as rollback_error:
                rollback_succeeded = False

                print(
                    "\nCRITICAL: Automatic rollback failed. "
                    "Do not run another refresh until the backup "
                    "directory and production files are inspected."
                )

                print(
                    safe_error_message(
                        rollback_error,
                        secret,
                    )
                )

        finished = utc_now()

        failure_status = {
            "status": "FAILED",
            "run_id": run_id,
            "source": SOURCE,
            "started_utc": started.isoformat(),
            "finished_utc": finished.isoformat(),
            "last_attempt_utc": started.isoformat(),
            "last_success_utc": previous_status.get(
                "last_success_utc"
            ),
            "fetch_window_days": DAY_RANGE,
            "rows_fetched_from_nasa": fetched_count,
            "rows_inside_uttarakhand": inside_state_count,
            "rows_outside_uttarakhand": outside_state_count,
            "latest_acquisition_date_utc": previous_status.get(
                "latest_acquisition_date_utc"
            ),
            "raw_snapshot": (
                str(snapshot_file)
                if snapshot_file is not None
                else None
            ),
            "error": safe_error_message(error, secret),
            "backup_created": backup_created,
            "production_modified": production_modified,
            "previous_production_outputs_restored": rollback_succeeded,
            "backup_directory": (
                str(backup_dir)
                if backup_dir is not None and backup_dir.exists()
                else None
            ),
            "execution_log": (
                str(log_file)
                if log_file is not None
                else None
            ),
        }

        try:
            atomic_write_json(
                failure_status,
                STATUS_FILE,
            )

        except Exception as status_error:
            print(
                "WARNING: Could not write failure status:",
                safe_error_message(status_error, secret),
            )

        raise

    finally:
        if lock_acquired:
            release_lock()


if __name__ == "__main__":
    main()
