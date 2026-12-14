
import json
from pathlib import Path

import numpy as np
import rasterio


BASE = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    BASE / "data" / "processed"
    / "nrsc_forest_fraction_uttarakhand"
)

OUTPUT_DIR = (
    BASE / "data" / "processed"
    / "nrsc_forest_fraction_uttarakhand"
    / "historical_change"
)

COMPARISONS = [
    ("1930", "1975"),
    ("1975", "2013"),
    ("1930", "2013"),
]

SOURCE_SCALE = 10000.0
OUTPUT_NODATA = -9999.0


def read_raster(year):
    path = INPUT_DIR / f"uttarakhand_forest_fraction_{year}_raw.tif"

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        data = src.read(1, masked=True)
        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs

    values = data.filled(0).astype(np.float64)
    valid = ~np.ma.getmaskarray(data)

    return values, valid, profile, transform, crs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rasters = {
        year: read_raster(year)
        for year in ["1930", "1975", "2013"]
    }

    reference = rasters["1930"]

    for year, raster in rasters.items():
        if raster[0].shape != reference[0].shape:
            raise ValueError(f"{year}: raster dimensions differ.")
        if raster[3] != reference[3]:
            raise ValueError(f"{year}: raster transform differs.")
        if raster[4] != reference[4]:
            raise ValueError(f"{year}: raster CRS differs.")

    # All three years must have the same valid-cell footprint.
    common_valid = (
        rasters["1930"][1]
        & rasters["1975"][1]
        & rasters["2013"][1]
    )

    if not np.array_equal(common_valid, rasters["1930"][1]):
        raise ValueError("1930 validity mask differs from common mask.")
    if not np.array_equal(common_valid, rasters["1975"][1]):
        raise ValueError("1975 validity mask differs from common mask.")
    if not np.array_equal(common_valid, rasters["2013"][1]):
        raise ValueError("2013 validity mask differs from common mask.")

    profile = reference[2].copy()
    profile.update(
        dtype="float32",
        count=1,
        nodata=OUTPUT_NODATA,
        compress="deflate",
    )

    results = []

    for earlier, later in COMPARISONS:
        earlier_values = rasters[earlier][0]
        later_values = rasters[later][0]

        # Raw values are scaled so 10,000 units = one percentage point.
        change = (
            later_values - earlier_values
        ) / SOURCE_SCALE

        output_array = np.full(
            change.shape,
            OUTPUT_NODATA,
            dtype=np.float32,
        )

        output_array[common_valid] = (
            change[common_valid].astype(np.float32)
        )

        output_path = (
            OUTPUT_DIR
            / f"forest_fraction_change_{earlier}_{later}_percentage_points.tif"
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(output_array, 1)
            dst.update_tags(
                product="NRSC Forest Fraction Cover historical change",
                region="Uttarakhand, India",
                earlier_reference_year=earlier,
                later_reference_year=later,
                units="percentage points",
                formula=f"(value_{later} - value_{earlier}) / 10000",
                source_resolution="5000 metres",
                interpretation=(
                    "Historical forest-fraction difference; "
                    "not proof of cause or recent forest loss."
                ),
            )

        valid_change = change[common_valid]

        result = {
            "comparison": f"{earlier}-{later}",
            "earlier_year": earlier,
            "later_year": later,
            "valid_cells": int(common_valid.sum()),
            "mean_change_percentage_points": round(
                float(valid_change.mean()), 4
            ),
            "median_change_percentage_points": round(
                float(np.median(valid_change)), 4
            ),
            "minimum_change_percentage_points": round(
                float(valid_change.min()), 4
            ),
            "maximum_change_percentage_points": round(
                float(valid_change.max()), 4
            ),
            "declining_cells": int(np.count_nonzero(valid_change < 0)),
            "unchanged_cells": int(np.count_nonzero(valid_change == 0)),
            "increasing_cells": int(np.count_nonzero(valid_change > 0)),
            "output_raster": output_path.name,
        }

        results.append(result)

        print(
            f"{earlier}-{later}: "
            f"declining={result['declining_cells']}, "
            f"unchanged={result['unchanged_cells']}, "
            f"increasing={result['increasing_cells']}, "
            f"mean change={result['mean_change_percentage_points']:.2f} pp"
        )

    report = {
        "product": "NRSC Forest Fraction Cover",
        "region": "Uttarakhand, India",
        "source_reference_years": ["1930", "1975", "2013"],
        "grid_resolution_metres": 5000,
        "change_units": "percentage points",
        "source_scale": "10000 raw units per percentage point",
        "common_valid_cells": int(common_valid.sum()),
        "processing": (
            "Direct cell-by-cell subtraction; no resampling or "
            "spatial interpolation."
        ),
        "comparisons": results,
        "limitations": [
            "Historical reference snapshots, not annual observations.",
            "Different source materials were used across reference years.",
            "Changes do not establish cause.",
            "Five-kilometre resolution limits local interpretation.",
            "Boundary cells are selected using pixel-centre inclusion.",
            "Area totals based on full 25 km2 cells can overestimate "
            "area near the state boundary."
        ],
        "validation": {
            "all_three_years_present": True,
            "same_dimensions": True,
            "same_transform": True,
            "same_crs": True,
            "same_valid_cell_footprint": True,
            "all_comparisons_created": len(results) == 3,
            "change_values_are_percentage_points": True,
        },
    }

    report_path = OUTPUT_DIR / "historical_change_validation.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nHistorical change processing completed.")
    print("Output directory:", OUTPUT_DIR)
    print("Validation report:", report_path)


if __name__ == "__main__":
    main()
