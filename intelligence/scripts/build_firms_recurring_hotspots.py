
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

INPUT_FILE = (
    DATA_DIR / "firms_uttarakhand_monthly_grid_summary.csv"
)

OUTPUT_FILE = (
    DATA_DIR / "firms_uttarakhand_recurring_hotspot_areas.csv"
)

REPORT_FILE = (
    REPORT_DIR / "firms_recurring_hotspot_analysis_summary.csv"
)


def main():
    print("=" * 70)
    print("VANDRISHTI AI - RECURRING HOTSPOT AREA ANALYSIS")
    print("=" * 70)

    data = pd.read_csv(INPUT_FILE)

    required = [
        "grid_id",
        "grid_x",
        "grid_y",
        "month_period",
        "observation_count",
        "mean_frp_mw",
        "max_frp_mw",
        "high_confidence_count",
        "nominal_confidence_count",
        "low_confidence_count",
        "night_observation_count",
        "grid_size_m",
        "crs",
    ]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data[required].isnull().any().any():
        raise ValueError(
            "Required fields contain missing values. "
            "Inspect the input before analysis."
        )

    data["month_period"] = pd.PeriodIndex(
        data["month_period"],
        freq="M"
    )

    if data.duplicated(["grid_id", "month_period"]).any():
        raise ValueError("Duplicate grid-month records found.")

    if (data["observation_count"] <= 0).any():
        raise ValueError("Non-positive observation counts found.")

    data["year"] = data["month_period"].map(
        lambda period: period.year
    )

    print("Input grid-month records:", len(data))
    print("Unique grid cells:", data["grid_id"].nunique())
    print(
        "State-level months with detections:",
        data["month_period"].nunique()
    )

    hotspot_areas = (
        data.groupby("grid_id")
        .agg(
            grid_x=("grid_x", "first"),
            grid_y=("grid_y", "first"),
            grid_size_m=("grid_size_m", "first"),
            crs=("crs", "first"),
            detected_month_count=("month_period", "nunique"),
            detected_year_count=("year", "nunique"),
            first_detection_month=("month_period", "min"),
            last_detection_month=("month_period", "max"),
            total_observations=("observation_count", "sum"),
            mean_monthly_observations=("observation_count", "mean"),
            maximum_monthly_observations=("observation_count", "max"),
            mean_grid_frp_mw=("mean_frp_mw", "mean"),
            maximum_recorded_frp_mw=("max_frp_mw", "max"),
            high_confidence_observations=(
                "high_confidence_count", "sum"
            ),
            nominal_confidence_observations=(
                "nominal_confidence_count", "sum"
            ),
            low_confidence_observations=(
                "low_confidence_count", "sum"
            ),
            night_observations=(
                "night_observation_count", "sum"
            ),
        )
        .reset_index()
    )

    hotspot_areas["first_detection_month"] = (
        hotspot_areas["first_detection_month"].astype(str)
    )

    hotspot_areas["last_detection_month"] = (
        hotspot_areas["last_detection_month"].astype(str)
    )

    hotspot_areas["detected_month_count"] = (
        hotspot_areas["detected_month_count"].astype(int)
    )

    hotspot_areas["detected_year_count"] = (
        hotspot_areas["detected_year_count"].astype(int)
    )

    hotspot_areas["recurrence_category"] = "Single detected month"

    hotspot_areas.loc[
        hotspot_areas["detected_month_count"].between(2, 3),
        "recurrence_category"
    ] = "Occasional repeat detection"

    hotspot_areas.loc[
        hotspot_areas["detected_month_count"].between(4, 6),
        "recurrence_category"
    ] = "Repeated detection"

    hotspot_areas.loc[
        hotspot_areas["detected_month_count"] >= 7,
        "recurrence_category"
    ] = "Frequent repeat detection"

    hotspot_areas["interpretation"] = (
        "Historical satellite thermal detection recurrence; "
        "not a confirmed fire location or current fire-risk score"
    )

    hotspot_areas = hotspot_areas.sort_values(
        [
            "detected_month_count",
            "total_observations",
        ],
        ascending=[False, False]
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    hotspot_areas.to_csv(OUTPUT_FILE, index=False)

    category_summary = (
        hotspot_areas.groupby("recurrence_category")
        .agg(
            grid_cells=("grid_id", "count"),
            total_observations=("total_observations", "sum"),
        )
        .reset_index()
    )

    category_summary.to_csv(REPORT_FILE, index=False)

    print("\nRECURRING HOTSPOT ANALYSIS COMPLETE")
    print("-" * 55)
    print("Grid cells analysed:", len(hotspot_areas))
    print(
        "Total observations:",
        hotspot_areas["total_observations"].sum()
    )

    print("\nRecurrence categories:")
    print(category_summary.to_string(index=False))

    print("\nMost recurrent grid cells:")
    print(
        hotspot_areas[
            [
                "grid_id",
                "detected_month_count",
                "detected_year_count",
                "total_observations",
                "maximum_recorded_frp_mw",
                "recurrence_category",
            ]
        ].head(10).to_string(index=False)
    )

    print("\nOutput files:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    print("\nImportant interpretation:")
    print(
        "A month without a detection does not establish "
        "that no fire occurred."
    )
    print(
        "Recurrence categories are descriptive thresholds, "
        "not validated fire-risk classifications."
    )


if __name__ == "__main__":
    main()
