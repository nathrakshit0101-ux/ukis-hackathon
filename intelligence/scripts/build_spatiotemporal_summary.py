
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_noaa21_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed" /
    "firms_uttarakhand_monthly_grid_summary.csv"
)

GRID_SIZE_M = 5000

def main():
    print("=" * 60)
    print("VANDRISHTI AI - SPATIOTEMPORAL GRID SUMMARY")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32644",
        always_xy=True
    )

    x, y = transformer.transform(
        df["longitude"].to_numpy(),
        df["latitude"].to_numpy()
    )

    df["x_m"] = x
    df["y_m"] = y

    df["grid_x"] = np.floor(
        df["x_m"] / GRID_SIZE_M
    ).astype("int64")

    df["grid_y"] = np.floor(
        df["y_m"] / GRID_SIZE_M
    ).astype("int64")

    df["grid_id"] = (
        df["grid_x"].astype(str)
        + "_"
        + df["grid_y"].astype(str)
    )

    df["month_period"] = pd.to_datetime(
        df["acq_date"]
    ).dt.to_period("M").astype(str)

    summary = (
        df.groupby(
            ["grid_id", "grid_x", "grid_y", "month_period"],
            as_index=False
        )
        .agg(
            observation_count=("frp", "size"),
            mean_frp_mw=("frp", "mean"),
            median_frp_mw=("frp", "median"),
            max_frp_mw=("frp", "max"),
            high_confidence_count=(
                "confidence",
                lambda s: (s == "h").sum()
            ),
            nominal_confidence_count=(
                "confidence",
                lambda s: (s == "n").sum()
            ),
            low_confidence_count=(
                "confidence",
                lambda s: (s == "l").sum()
            ),
            night_observation_count=(
                "is_night", "sum"
            )
        )
    )

    summary["grid_size_m"] = GRID_SIZE_M
    summary["crs"] = "EPSG:32644"
    summary["data_type"] = "Satellite thermal detection summary"

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nSPATIOTEMPORAL SUMMARY COMPLETE")
    print("-" * 45)
    print("Input observations:", len(df))
    print("Grid cells:", summary["grid_id"].nunique())
    print("Grid-month records:", len(summary))
    print("Grid size:", GRID_SIZE_M, "metres")

    print("\nTop 10 grid-months by observation count:")
    print(
        summary.nlargest(
            10, "observation_count"
        )[
            [
                "grid_id",
                "month_period",
                "observation_count",
                "mean_frp_mw",
                "max_frp_mw"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
