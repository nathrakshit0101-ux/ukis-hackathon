
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = (
    BASE_DIR / "data" / "raw"
    / "firms_uttarakhand_noaa21_archive_with_source.csv"
)

STATE_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)


def load_monthly(path):
    data = pd.read_csv(path, low_memory=False)

    data["acq_date"] = pd.to_datetime(
        data["acq_date"], errors="coerce"
    )

    data = data.dropna(subset=["acq_date", "data_source"])
    data["month"] = data["acq_date"].dt.to_period("M")

    return data


def main():
    raw = load_monthly(RAW_FILE)
    state = load_monthly(STATE_FILE)

    raw_monthly = (
        raw.groupby(["month", "data_source"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("bbox_")
    )

    state_monthly = (
        state.groupby(["month", "data_source"])
        .size()
        .unstack(fill_value=0)
        .add_prefix("state_")
    )

    report = raw_monthly.join(
        state_monthly, how="outer"
    ).fillna(0).astype(int)

    report.index.name = "month"

    print("=" * 70)
    print("FIRMS ARCHIVE MONTHLY COVERAGE AUDIT")
    print("=" * 70)

    print("\nORIGINAL BOUNDING-BOX VS UTTARAKHAND")
    print("-" * 70)
    print(report.to_string())

    print("\nFOCUSED CHECK: JULY–AUGUST 2026")
    print("-" * 70)

    for month in ["2026-07", "2026-08"]:
        period = pd.Period(month, freq="M")

        if period in report.index:
            print(f"\n{month}")
            print(report.loc[period].to_string())
        else:
            print(f"\n{month}: No archive records found.")

    print("\nDATE COVERAGE BY SOURCE")
    print("-" * 70)

    print(
        raw.groupby("data_source")["acq_date"]
        .agg(["min", "max", "count"])
        .to_string()
    )

    print("\nAUDIT COMPLETE.")
    print(
        "Bounding-box detections are not necessarily "
        "detections inside Uttarakhand."
    )
    print(
        "Zero detections still do not establish "
        "absence of fire."
    )


if __name__ == "__main__":
    main()
