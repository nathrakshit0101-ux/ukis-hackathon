
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_era5_weather_associated_detection_days.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_era5_weather_associated_detection_days_quality.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "weather_assignment_spatial_quality_report.txt"
)

DISTANCE_COLUMN = "nearest_weather_sampling_point_distance_km"

# Project-defined proximity categories.
# These are not official ERA5 accuracy or quality ratings.
HIGH_MAX_KM = 10.0
MODERATE_MAX_KM = 20.0


def classify_distance(distance):
    if pd.isna(distance):
        return "UNCLASSIFIED"

    if distance < 0:
        return "INVALID_DISTANCE"

    if distance <= HIGH_MAX_KM:
        return "HIGH_PROXIMITY"

    if distance <= MODERATE_MAX_KM:
        return "MODERATE_PROXIMITY"

    return "LOW_PROXIMITY"


def main():
    print("=" * 68)
    print("VANDRISHTI AI - WEATHER ASSIGNMENT SPATIAL QUALITY")
    print("=" * 68)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Integration file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "grid_id",
        "date",
        DISTANCE_COLUMN,
        "weather_location_id",
        "weather_returned_latitude",
        "weather_returned_longitude",
    ]

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df[DISTANCE_COLUMN] = pd.to_numeric(
        df[DISTANCE_COLUMN],
        errors="coerce",
    )

    if df.empty:
        raise ValueError("Input integration dataset is empty.")

    if df.duplicated(["grid_id", "date"]).any():
        raise ValueError(
            "Duplicate grid/date records found in input."
        )

    df["weather_spatial_proximity_class"] = (
        df[DISTANCE_COLUMN].apply(classify_distance)
    )

    df["weather_spatial_proximity_thresholds"] = (
        "HIGH <= 10 km; MODERATE > 10 and <= 20 km; "
        "LOW > 20 km"
    )

    df["weather_spatial_quality_interpretation"] = (
        "Project-defined distance-to-sampling-point category; "
        "not a measure of meteorological accuracy."
    )

    counts = (
        df["weather_spatial_proximity_class"]
        .value_counts(dropna=False)
        .to_dict()
    )

    total = len(df)

    high = counts.get("HIGH_PROXIMITY", 0)
    moderate = counts.get("MODERATE_PROXIMITY", 0)
    low = counts.get("LOW_PROXIMITY", 0)
    unclassified = counts.get("UNCLASSIFIED", 0)
    invalid = counts.get("INVALID_DISTANCE", 0)

    classified = high + moderate + low

    if unclassified or invalid:
        raise ValueError(
            "Missing or invalid spatial assignment distances found. "
            "Review the input before accepting this output."
        )

    if classified != total:
        raise ValueError(
            "Spatial classification totals do not match input rows."
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    distances = df[DISTANCE_COLUMN]

    report = [
        "=" * 68,
        "VANDRISHTI AI - WEATHER ASSIGNMENT SPATIAL QUALITY REPORT",
        "=" * 68,
        "",
        f"Input: {INPUT_FILE}",
        f"Output: {OUTPUT_FILE}",
        "",
        "CLASSIFICATION THRESHOLDS",
        "HIGH_PROXIMITY: distance <= 10 km",
        "MODERATE_PROXIMITY: distance > 10 and <= 20 km",
        "LOW_PROXIMITY: distance > 20 km",
        "",
        "These are project-defined spatial proximity categories.",
        "They are not official ERA5 accuracy ratings.",
        "",
        "RECORD COUNTS",
        f"Total grid-day records: {total}",
        f"HIGH_PROXIMITY: {high} ({high / total * 100:.2f}%)",
        f"MODERATE_PROXIMITY: {moderate} ({moderate / total * 100:.2f}%)",
        f"LOW_PROXIMITY: {low} ({low / total * 100:.2f}%)",
        f"Within 20 km: {high + moderate} "
        f"({(high + moderate) / total * 100:.2f}%)",
        "",
        "DISTANCE STATISTICS",
        f"Minimum km: {distances.min():.3f}",
        f"Median km: {distances.median():.3f}",
        f"90th percentile km: {distances.quantile(0.90):.3f}",
        f"95th percentile km: {distances.quantile(0.95):.3f}",
        f"Maximum km: {distances.max():.3f}",
        "",
        "VALIDATION",
        f"Missing classifications: {unclassified}",
        f"Invalid distances: {invalid}",
        f"Classification total matches input: {classified == total}",
        f"Duplicate grid/date records: "
        f"{df.duplicated(['grid_id', 'date']).sum()}",
        "",
        "INTERPRETATION",
        "Distance measures proximity to the selected requested",
        "weather sampling point, not weather accuracy.",
        "ERA5 model data are not 5 km-resolution observations.",
        "All records are retained, including LOW_PROXIMITY records.",
        "",
        "STATUS: VALIDATION PASSED",
    ]

    REPORT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n".join(report))


if __name__ == "__main__":
    main()
