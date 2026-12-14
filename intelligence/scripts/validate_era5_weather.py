
"""
VanDrishti AI - ERA5 Weather Dataset Validation

Independently validates the downloaded historical weather CSV.
Does not modify the source dataset.
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "era5_uttarakhand_daily_2026-10-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports" /
    "era5_weather_independent_validation.txt"
)

WEATHER_COLUMNS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
]

EXPECTED_LOCATIONS = 78
EXPECTED_DAYS = 56
EXPECTED_RECORDS = EXPECTED_LOCATIONS * EXPECTED_DAYS


def main():
    print("=" * 65)
    print("VANDRISHTI AI - ERA5 DATA VALIDATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "location_id",
        "requested_latitude",
        "requested_longitude",
        "returned_latitude",
        "returned_longitude",
        "date",
        *WEATHER_COLUMNS,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    for col in WEATHER_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    location_count = df["location_id"].nunique()
    record_count = len(df)

    unique_dates = df["date"].nunique()

    records_per_location = (
        df.groupby("location_id")["date"].nunique()
    )

    duplicate_records = int(
        df.duplicated(
            subset=["location_id", "date"]
        ).sum()
    )

    missing_values = df[WEATHER_COLUMNS].isna().sum()

    unique_model_coordinates = df[
        ["returned_latitude", "returned_longitude"]
    ].drop_duplicates().shape[0]

    locations_per_model_cell = (
        df[
            [
                "location_id",
                "returned_latitude",
                "returned_longitude",
            ]
        ]
        .drop_duplicates()
        .groupby(
            ["returned_latitude", "returned_longitude"]
        )["location_id"]
        .nunique()
    )

    # Basic physical plausibility checks.
    range_checks = {
        "temperature_2m_mean": (
            df["temperature_2m_mean"].between(-90, 60)
        ),
        "relative_humidity_2m_mean": (
            df["relative_humidity_2m_mean"].between(0, 100)
        ),
        "precipitation_sum": (
            df["precipitation_sum"] >= 0
        ),
        "wind_speed_10m_max": (
            df["wind_speed_10m_max"] >= 0
        ),
        "vapour_pressure_deficit_max": (
            df["vapour_pressure_deficit_max"] >= 0
        ),
    }

    invalid_ranges = {
        variable: int((~valid).sum())
        for variable, valid in range_checks.items()
    }

    expected_dates = pd.date_range(
        "2026-10-01",
        "2026-11-25",
        freq="D",
    )

    actual_date_set = set(
        df["date"].dropna().dt.strftime("%Y-%m-%d")
    )

    expected_date_set = set(
        expected_dates.strftime("%Y-%m-%d")
    )

    missing_dates = sorted(
        expected_date_set - actual_date_set
    )

    extra_dates = sorted(
        actual_date_set - expected_date_set
    )

    checks = {
        "Expected record count": (
            record_count == EXPECTED_RECORDS
        ),
        "Expected location count": (
            location_count == EXPECTED_LOCATIONS
        ),
        "Expected unique date count": (
            unique_dates == EXPECTED_DAYS
        ),
        "No duplicate location-date records": (
            duplicate_records == 0
        ),
        "56 dates per location": (
            len(records_per_location) == EXPECTED_LOCATIONS
            and (records_per_location == EXPECTED_DAYS).all()
        ),
        "No missing weather values": (
            int(missing_values.sum()) == 0
        ),
        "No invalid weather ranges": (
            sum(invalid_ranges.values()) == 0
        ),
        "Complete expected date range": (
            len(missing_dates) == 0
            and len(extra_dates) == 0
        ),
    }

    print(f"Total records: {record_count}")
    print(f"Unique sampling locations: {location_count}")
    print(f"Unique dates: {unique_dates}")
    print(f"Distinct returned ERA5 coordinates: {unique_model_coordinates}")
    print(f"Duplicate location-date rows: {duplicate_records}")

    print("\nRecords per location:")
    print(records_per_location.value_counts().sort_index())

    print("\nMissing weather values:")
    print(missing_values)

    print("\nInvalid physical ranges:")
    for variable, count in invalid_ranges.items():
        print(f"{variable}: {count}")

    print("\nDistinct ERA5 coordinates shared by locations:")
    print(locations_per_model_cell.value_counts().sort_index())

    print("\nDate coverage:")
    print(f"Missing dates: {missing_dates}")
    print(f"Unexpected dates: {extra_dates}")

    print("\nValidation checks:")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    overall_pass = all(checks.values())

    report_lines = [
        "VANDRISHTI AI - INDEPENDENT ERA5 VALIDATION",
        "=" * 60,
        f"Input: {INPUT_FILE}",
        f"Total records: {record_count}",
        f"Unique locations: {location_count}",
        f"Unique dates: {unique_dates}",
        f"Distinct returned ERA5 coordinates: {unique_model_coordinates}",
        f"Duplicate location-date rows: {duplicate_records}",
        "",
        "Missing values:",
        missing_values.to_string(),
        "",
        "Invalid physical ranges:",
        str(invalid_ranges),
        "",
        f"Missing dates: {missing_dates}",
        f"Unexpected dates: {extra_dates}",
        "",
        "Validation checks:",
    ]

    report_lines.extend(
        f"{'PASS' if passed else 'FAIL'}: {name}"
        for name, passed in checks.items()
    )

    report_lines.extend([
        "",
        f"OVERALL RESULT: {'PASS' if overall_pass else 'FAIL'}",
        "",
        "Limitations:",
        "- ERA5 is reanalysis data, not station observations.",
        "- Multiple sampling points may share a model grid cell.",
        "- Range checks do not establish meteorological accuracy.",
        "- This validation does not establish fire-risk prediction accuracy.",
    ])

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(f"\nReport saved: {REPORT_FILE}")
    print(f"\nOVERALL RESULT: {'PASS' if overall_pass else 'FAIL'}")

    if not overall_pass:
        raise SystemExit(
            "Validation did not pass. Inspect the report before proceeding."
        )


if __name__ == "__main__":
    main()
