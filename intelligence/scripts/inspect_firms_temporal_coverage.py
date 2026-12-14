
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)


def main():
    data = pd.read_csv(INPUT_FILE, low_memory=False)

    data["acquisition_datetime_utc"] = pd.to_datetime(
        data["acquisition_datetime_utc"],
        utc=True
    )

    data["month_period"] = (
        data["acquisition_datetime_utc"]
        .dt.tz_convert(None)
        .dt.to_period("M")
    )

    monthly = (
        data.groupby(["month_period", "data_source"])
        .agg(
            observations=("latitude", "size"),
            unique_dates=("acq_date", "nunique"),
            mean_frp_mw=("frp", "mean"),
            high_confidence=(
                "confidence",
                lambda x: (x == "h").sum()
            ),
        )
        .reset_index()
    )

    all_months = pd.period_range(
        start="2023-03",
        end="2026-11",
        freq="M"
    )

    print("=" * 70)
    print("FIRMS TEMPORAL COVERAGE AND SEASONALITY INSPECTION")
    print("=" * 70)

    print("\nMONTHLY OBSERVATION COVERAGE")
    print("-" * 70)

    coverage = (
        data.groupby("month_period")
        .agg(
            observations=("latitude", "size"),
            unique_dates=("acq_date", "nunique"),
        )
        .reindex(all_months, fill_value=0)
    )

    coverage.index.name = "month"

    print(coverage.to_string())

    print("\nMONTHLY DATA SOURCE DISTRIBUTION")
    print("-" * 70)

    source_table = (
        monthly.pivot(
            index="month_period",
            columns="data_source",
            values="observations"
        )
        .reindex(all_months)
        .fillna(0)
        .astype(int)
    )

    print(source_table.to_string())

    print("\nSEASONAL OBSERVATION DISTRIBUTION BY YEAR")
    print("-" * 70)

    seasonal = pd.crosstab(
        data["year"],
        data["season"]
    )

    print(seasonal.to_string())

    print("\nSOURCE SUMMARY")
    print("-" * 70)

    print(
        data.groupby("data_source").agg(
            observations=("latitude", "size"),
            first_date=("acq_date", "min"),
            last_date=("acq_date", "max"),
            mean_frp_mw=("frp", "mean"),
            high_confidence=(
                "confidence",
                lambda x: (x == "h").sum()
            ),
        ).to_string()
    )

    print("\nMONTHS WITH ZERO RECORDED DETECTIONS:")
    print(
        ", ".join(
            str(month)
            for month in all_months
            if month not in coverage.index[coverage["observations"] > 0]
        )
    )

    print("\nInspection complete.")
    print("Zero detections do not establish absence of fire.")


if __name__ == "__main__":
    main()
