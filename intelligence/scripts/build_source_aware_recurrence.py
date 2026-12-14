
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_monthly_grid_source_summary.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_source_aware_recurrence.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "firms_source_aware_recurrence_summary.csv"
)

ALLOWED_SOURCES = {
    "VIIRS_NOAA21_SP",
    "VIIRS_NOAA21_NRT",
}

REQUIRED_COLUMNS = {
    "grid_id",
    "month_period",
    "data_source",
    "observation_count",
    "mean_frp_mw",
    "max_frp_mw",
    "high_confidence_count",
    "night_observation_count",
}


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE, low_memory=False)

    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError(
            "Monthly grid source summary is empty. "
            "Refusing to replace recurrence outputs."
        )

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Required monthly summary fields contain missing values."
        )

    unexpected = (
        set(data["data_source"].unique())
        - ALLOWED_SOURCES
    )

    if unexpected:
        raise ValueError(
            f"Unexpected data sources: {sorted(unexpected)}"
        )

    data["month_period"] = pd.PeriodIndex(
        data["month_period"].astype(str),
        freq="M"
    )

    numeric_columns = [
        "observation_count",
        "mean_frp_mw",
        "max_frp_mw",
        "high_confidence_count",
        "night_observation_count",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

    if (data[numeric_columns] < 0).any().any():
        raise ValueError(
            "Negative values found in monthly summary metrics."
        )

    source_key = [
        "grid_id",
        "month_period",
        "data_source",
    ]

    if data.duplicated(source_key).any():
        raise ValueError(
            "Duplicate grid-month-source records found."
        )

    input_total = int(data["observation_count"].sum())

    grouped = (
        data.groupby(
            ["grid_id", "data_source"],
            as_index=False
        )
        .agg(
            detected_month_count=("month_period", "nunique"),
            first_detection_month=("month_period", "min"),
            last_detection_month=("month_period", "max"),
            total_observations=("observation_count", "sum"),
            maximum_monthly_observations=(
                "observation_count", "max"
            ),
            mean_monthly_frp_mw=("mean_frp_mw", "mean"),
            maximum_recorded_frp_mw=("max_frp_mw", "max"),
            high_confidence_observations=(
                "high_confidence_count", "sum"
            ),
            night_observations=(
                "night_observation_count", "sum"
            ),
        )
    )

    grouped["first_detection_month"] = (
        grouped["first_detection_month"].astype(str)
    )

    grouped["last_detection_month"] = (
        grouped["last_detection_month"].astype(str)
    )

    grouped["interpretation"] = (
        "Source-specific satellite thermal detection recurrence; "
        "not a confirmed fire location or current fire-risk score."
    )

    grouped = grouped.sort_values(
        [
            "data_source",
            "detected_month_count",
            "total_observations",
        ],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    output_total = int(
        grouped["total_observations"].sum()
    )

    if output_total != input_total:
        raise ValueError(
            f"Observation total mismatch: "
            f"input={input_total}, output={output_total}"
        )

    if grouped.duplicated(["grid_id", "data_source"]).any():
        raise ValueError(
            "Duplicate grid-source recurrence records found."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )
    REPORT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    report = (
        grouped.groupby("data_source")
        .agg(
            grid_cells=("grid_id", "nunique"),
            total_observations=("total_observations", "sum"),
            mean_detected_months=("detected_month_count", "mean"),
            maximum_detected_months=("detected_month_count", "max"),
        )
        .reset_index()
    )

    grouped.to_csv(OUTPUT_FILE, index=False)
    report.to_csv(REPORT_FILE, index=False)

    print("=" * 70)
    print("VANDRISHTI AI - SOURCE-AWARE RECURRENCE")
    print("=" * 70)

    print("\nSOURCE SUMMARY")
    print(report.to_string(index=False))

    print("\nTOP 10 SP GRID CELLS")
    print(
        grouped.loc[
            grouped["data_source"] == "VIIRS_NOAA21_SP"
        ].head(10)[
            [
                "grid_id",
                "detected_month_count",
                "total_observations",
                "maximum_recorded_frp_mw",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 10 NRT GRID CELLS")
    print(
        grouped.loc[
            grouped["data_source"] == "VIIRS_NOAA21_NRT"
        ].head(10)[
            [
                "grid_id",
                "detected_month_count",
                "total_observations",
                "maximum_recorded_frp_mw",
            ]
        ].to_string(index=False)
    )

    print("\nVALIDATION")
    print("Input observations:", input_total)
    print("Output observations:", output_total)
    print("Observation totals preserved:", input_total == output_total)
    print(
        "Unique grid-source records:",
        not grouped.duplicated(
            ["grid_id", "data_source"]
        ).any()
    )

    print("\nOutput files:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    print(
        "\nCaution: SP and NRT cover different time windows. "
        "Their recurrence counts are not directly comparable."
    )


if __name__ == "__main__":
    main()
