
import pandas as pd
import numpy as np
from pathlib import Path
from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_monthly_grid_source_summary.csv"
)

GRID_SIZE_M = 5000
SOURCE_CRS = "EPSG:4326"
TARGET_CRS = "EPSG:32644"

ALLOWED_SOURCES = {
    "VIIRS_NOAA21_SP",
    "VIIRS_NOAA21_NRT",
}

REQUIRED_COLUMNS = {
    "latitude",
    "longitude",
    "acq_date",
    "data_source",
    "frp",
    "confidence",
    "is_night",
}


def main():
    print("=" * 70)
    print("VANDRISHTI AI - SOURCE-AWARE SPATIAL GRID SUMMARY")
    print("=" * 70)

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
            "Feature dataset is empty. "
            "Refusing to replace existing grid summary."
        )

    if data[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Required fields contain missing values."
        )

    for column in ["latitude", "longitude", "frp"]:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

    if not np.isfinite(
        data[["latitude", "longitude", "frp"]].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite coordinate or FRP values found."
        )

    if not data["latitude"].between(-90, 90).all():
        raise ValueError("Invalid latitude values found.")

    if not data["longitude"].between(-180, 180).all():
        raise ValueError("Invalid longitude values found.")

    if (data["frp"] < 0).any():
        raise ValueError("Negative FRP values found.")

    unexpected_sources = (
        set(data["data_source"].unique())
        - ALLOWED_SOURCES
    )

    if unexpected_sources:
        raise ValueError(
            f"Unexpected data sources: {sorted(unexpected_sources)}"
        )

    data["confidence"] = (
        data["confidence"].astype(str).str.lower()
    )

    if not data["confidence"].isin(["l", "n", "h"]).all():
        raise ValueError(
            "Unexpected confidence values. Expected l, n or h."
        )

    parsed_dates = pd.to_datetime(
        data["acq_date"], errors="coerce"
    )

    if parsed_dates.isna().any():
        raise ValueError("Invalid acquisition dates found.")

    data["acq_date"] = parsed_dates

    transformer = Transformer.from_crs(
        SOURCE_CRS,
        TARGET_CRS,
        always_xy=True,
    )

    x, y = transformer.transform(
        data["longitude"].to_numpy(),
        data["latitude"].to_numpy(),
    )

    x = np.asarray(x)
    y = np.asarray(y)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(
            "Coordinate projection produced non-finite values."
        )

    data["grid_x"] = np.floor(
        x / GRID_SIZE_M
    ).astype("int64")

    data["grid_y"] = np.floor(
        y / GRID_SIZE_M
    ).astype("int64")

    data["grid_id"] = (
        data["grid_x"].astype(str)
        + "_"
        + data["grid_y"].astype(str)
    )

    data["month_period"] = (
        data["acq_date"]
        .dt.to_period("M")
        .astype(str)
    )

    data["is_night_numeric"] = (
        data["is_night"]
        .astype(str)
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
        })
    )

    if data["is_night_numeric"].isna().any():
        raise ValueError("Unexpected values in is_night.")

    input_count = len(data)

    grouped = (
        data.groupby(
            [
                "grid_id",
                "grid_x",
                "grid_y",
                "month_period",
                "data_source",
            ],
            as_index=False,
        )
        .agg(
            observation_count=("latitude", "size"),
            mean_frp_mw=("frp", "mean"),
            median_frp_mw=("frp", "median"),
            max_frp_mw=("frp", "max"),
            high_confidence_count=(
                "confidence",
                lambda s: (s == "h").sum(),
            ),
            nominal_confidence_count=(
                "confidence",
                lambda s: (s == "n").sum(),
            ),
            low_confidence_count=(
                "confidence",
                lambda s: (s == "l").sum(),
            ),
            night_observation_count=(
                "is_night_numeric",
                "sum",
            ),
        )
    )

    grouped["grid_size_m"] = GRID_SIZE_M
    grouped["crs"] = TARGET_CRS
    grouped["data_type"] = (
        "VIIRS NOAA-21 satellite thermal detections"
    )

    grouped = grouped.sort_values(
        ["month_period", "data_source", "grid_id"]
    ).reset_index(drop=True)

    # Validate before replacing the existing output.
    output_count = int(
        grouped["observation_count"].sum()
    )

    if output_count != input_count:
        raise ValueError(
            f"Observation totals do not match: "
            f"input={input_count}, output={output_count}"
        )

    duplicate_keys = grouped.duplicated(
        ["grid_id", "month_period", "data_source"]
    ).sum()

    if duplicate_keys != 0:
        raise ValueError(
            "Duplicate grid-month-source aggregation keys found."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    grouped.to_csv(OUTPUT_FILE, index=False)

    print(f"\nInput observations: {input_count}")
    print(f"Source-aware grid-month records: {len(grouped)}")
    print(f"Unique grid cells: {grouped['grid_id'].nunique()}")
    print(f"Grid size: {GRID_SIZE_M} metres")

    print("\nOBSERVATIONS BY SOURCE")
    print(data["data_source"].value_counts().to_string())

    print("\nGRID RECORDS BY SOURCE")
    print(
        grouped.groupby("data_source")
        .agg(
            grid_month_records=("grid_id", "size"),
            observations=("observation_count", "sum"),
            unique_cells=("grid_id", "nunique"),
        ).to_string()
    )

    print("\nVALIDATION")
    print("Observation totals preserved:", output_count == input_count)
    print("Duplicate aggregation keys:", duplicate_keys)
    print("All source labels valid:", True)
    print("All confidence labels valid:", True)
    print("All projected coordinates finite:", True)

    print("\nOutput:", OUTPUT_FILE)
    print("\nSOURCE-AWARE GRID SUMMARY COMPLETE.")


if __name__ == "__main__":
    main()
