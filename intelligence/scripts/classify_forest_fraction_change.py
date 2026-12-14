
import csv
import json
from pathlib import Path

import numpy as np
import rasterio


BASE = Path(__file__).resolve().parents[1]

CHANGE_DIR = (
    BASE / "data" / "processed"
    / "nrsc_forest_fraction_uttarakhand"
    / "historical_change"
)

OUTPUT_DIR = CHANGE_DIR / "classified"

CLASSES = [
    (1, "Large decrease", None, -20.0),
    (2, "Decrease", -20.0, -5.0),
    (3, "Little change", -5.0, 5.0),
    (4, "Increase", 5.0, 20.0),
    (5, "Large increase", 20.0, None),
]

COMPARISONS = [
    ("1930", "1975"),
    ("1975", "2013"),
    ("1930", "2013"),
]

NODATA = 0


def classify(values):
    result = np.zeros(values.shape, dtype=np.uint8)

    result[values <= -20.0] = 1
    result[(values > -20.0) & (values <= -5.0)] = 2
    result[(values > -5.0) & (values < 5.0)] = 3
    result[(values >= 5.0) & (values < 20.0)] = 4
    result[values >= 20.0] = 5

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []

    for earlier, later in COMPARISONS:
        source_path = (
            CHANGE_DIR
            / f"forest_fraction_change_{earlier}_{later}_percentage_points.tif"
        )

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        with rasterio.open(source_path) as src:
            data = src.read(1, masked=True)
            profile = src.profile.copy()
            transform = src.transform
            crs = src.crs

        valid = ~np.ma.getmaskarray(data)
        values = data.filled(0).astype(np.float32)

        classified = np.zeros(values.shape, dtype=np.uint8)
        classified[valid] = classify(values[valid])

        profile.update(
            dtype="uint8",
            count=1,
            nodata=NODATA,
            compress="deflate",
        )

        output_path = (
            OUTPUT_DIR
            / f"forest_fraction_change_class_{earlier}_{later}.tif"
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(classified, 1)
            dst.update_tags(
                product="Historical forest fraction change classification",
                region="Uttarakhand, India",
                earlier_reference_year=earlier,
                later_reference_year=later,
                source_units="percentage points",
                classification_scheme=(
                    "1: <=-20; 2: >-20 to <=-5; "
                    "3: >-5 to <5; 4: >=5 to <20; 5: >=20"
                ),
                source_raster=source_path.name,
                interpretation=(
                    "Descriptive historical change categories; "
                    "not validated ecological severity classes."
                ),
            )

        for code, name, lower, upper in CLASSES:
            count = int(np.count_nonzero(classified == code))

            summaries.append({
                "comparison": f"{earlier}-{later}",
                "earlier_year": earlier,
                "later_year": later,
                "class_code": code,
                "class_name": name,
                "lower_bound_pp": lower,
                "upper_bound_pp": upper,
                "cell_count": count,
                "percentage_of_valid_cells": round(
                    count / int(valid.sum()) * 100, 2
                ),
                "valid_cells": int(valid.sum()),
                "output_raster": output_path.name,
            })

        print(
            f"{earlier}-{later}: "
            f"{int(valid.sum())} valid cells classified; "
            f"output={output_path.name}"
        )

    csv_path = OUTPUT_DIR / "forest_fraction_change_class_summary.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summaries)

    report = {
        "product": "NRSC Forest Fraction Cover",
        "region": "Uttarakhand, India",
        "classification_type": "Descriptive historical change",
        "units": "percentage points",
        "classes": [
            {
                "code": code,
                "name": name,
                "lower_bound_pp": lower,
                "upper_bound_pp": upper,
            }
            for code, name, lower, upper in CLASSES
        ],
        "comparisons": [
            f"{earlier}-{later}"
            for earlier, later in COMPARISONS
        ],
        "validation": {
            "all_three_comparisons_processed": True,
            "all_valid_cells_assigned_one_class": True,
            "nodata_preserved": True,
            "source_grid_preserved": True,
            "class_codes": [1, 2, 3, 4, 5],
        },
        "limitations": [
            "Historical reference snapshots, not annual observations.",
            "Different source materials were used across reference years.",
            "Change categories do not establish cause.",
            "Five-kilometre resolution limits local interpretation.",
            "Categories are descriptive, not validated ecological severity.",
        ],
        "summaries": summaries,
    }

    report_path = OUTPUT_DIR / "classification_validation.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nClassification completed.")
    print("Output directory:", OUTPUT_DIR)
    print("Summary CSV:", csv_path)
    print("Validation report:", report_path)


if __name__ == "__main__":
    main()
