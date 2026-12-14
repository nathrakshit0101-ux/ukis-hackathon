
import hashlib
import json
import shutil
from pathlib import Path

import rasterio


BASE = Path(__file__).resolve().parents[1]

PROCESSED = BASE / "data" / "processed"

SOURCE = PROCESSED / "nrsc_forest_fraction_uttarakhand"
CHANGE = SOURCE / "historical_change"
CLASSIFIED = CHANGE / "classified"

OUTPUT = PROCESSED / "gis_export" / "historical_forest_fraction"

FILES = [
    SOURCE / f"uttarakhand_forest_fraction_{year}_percent.tif"
    for year in ["1930", "1975", "2013"]
] + [
    CHANGE / f"forest_fraction_change_{a}_{b}_percentage_points.tif"
    for a, b in [("1930", "1975"), ("1975", "2013"), ("1930", "2013")]
] + [
    CLASSIFIED / f"forest_fraction_change_class_{a}_{b}.tif"
    for a, b in [("1930", "1975"), ("1975", "2013"), ("1930", "2013")]
]

DOCUMENTS = [
    SOURCE / "forest_fraction_summary.csv",
    SOURCE / "validation_report.json",
    CHANGE / "historical_change_validation.json",
    CLASSIFIED / "forest_fraction_change_class_summary.csv",
    CLASSIFIED / "classification_validation.json",
]


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    missing = [
        str(path)
        for path in FILES + DOCUMENTS
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Required source files are missing:\n"
            + "\n".join(missing)
        )

    raster_records = []
    document_records = []
    reference_grid = None

    for source_path in FILES:
        destination = OUTPUT / source_path.name
        shutil.copy2(source_path, destination)

        with rasterio.open(destination) as ds:
            grid = {
                "width": ds.width,
                "height": ds.height,
                "crs": ds.crs.to_wkt(),
                "transform": list(ds.transform),
                "nodata": ds.nodata,
                "dtype": ds.dtypes[0],
            }

            if reference_grid is None:
                reference_grid = grid
            else:
                if (
                    grid["width"] != reference_grid["width"]
                    or grid["height"] != reference_grid["height"]
                    or grid["crs"] != reference_grid["crs"]
                    or grid["transform"] != reference_grid["transform"]
                ):
                    raise ValueError(
                        f"Grid mismatch in {destination.name}"
                    )

            raster_records.append({
                "file": destination.name,
                "sha256": sha256(destination),
                "grid": {
                    "width": ds.width,
                    "height": ds.height,
                    "nodata": ds.nodata,
                    "dtype": ds.dtypes[0],
                },
            })

    for source_path in DOCUMENTS:
        destination = OUTPUT / source_path.name
        shutil.copy2(source_path, destination)

        document_records.append({
            "file": destination.name,
            "sha256": sha256(destination),
            "bytes": destination.stat().st_size,
        })

    readme = """# Historical Forest Fraction GIS Layers

Region: Uttarakhand, India
Source: NRSC/Bhuvan NICES Forest Fraction Cover
Reference years: 1930, 1975, 2013
Native grid: 5 km WGS84 Albers Equal Area
Raster dimensions: 69 x 61
Valid Uttarakhand grid cells: 2,131

## Contents

### Reference-year layers
- uttarakhand_forest_fraction_1930_percent.tif
- uttarakhand_forest_fraction_1975_percent.tif
- uttarakhand_forest_fraction_2013_percent.tif

Values represent interpreted forest fraction in percent.

### Continuous change layers
- forest_fraction_change_1930_1975_percentage_points.tif
- forest_fraction_change_1975_2013_percentage_points.tif
- forest_fraction_change_1930_2013_percentage_points.tif

Negative values indicate a decrease; positive values indicate an increase.
Units are percentage points.

### Classified change layers
- forest_fraction_change_class_1930_1975.tif
- forest_fraction_change_class_1975_2013.tif
- forest_fraction_change_class_1930_2013.tif

Class codes:
1 = Large decrease (<= -20 percentage points)
2 = Decrease (> -20 to <= -5)
3 = Little change (> -5 to < +5)
4 = Increase (>= +5 to < +20)
5 = Large increase (>= +20)
0 = NoData

## Interpretation limitations

These are historical reference snapshots, not annual observations.
Different source materials were used for the three reference years.
The layers do not establish the cause of observed change.
Five-kilometre resolution is unsuitable for precise local boundary decisions.
The classes are descriptive mapping categories, not validated ecological
severity classes.

The 1930-1975 and 1975-2013 intervals should not be interpreted as
continuous annual monitoring.

The rasters retain their native projected CRS. Reproject only when
required by the GIS application, using an appropriate resampling method.
For categorical rasters, use nearest-neighbour resampling.

See the accompanying CSV summaries and JSON validation reports.
"""

    readme_path = OUTPUT / "README.md"
    readme_path.write_text(readme, encoding="utf-8")

    manifest = {
        "project": "VanDrishti AI",
        "package": "Historical Forest Fraction GIS Layers",
        "region": "Uttarakhand, India",
        "source": "NRSC/Bhuvan NICES Forest Fraction Cover",
        "reference_years": [1930, 1975, 2013],
        "resolution_metres": 5000,
        "valid_grid_cells": 2131,
        "grid": {
            "width": reference_grid["width"],
            "height": reference_grid["height"],
            "crs": reference_grid["crs"],
            "transform": reference_grid["transform"],
        },
        "change_units": "percentage points",
        "classification": {
            "1": "Large decrease: <= -20",
            "2": "Decrease: > -20 to <= -5",
            "3": "Little change: > -5 to < 5",
            "4": "Increase: >= 5 to < 20",
            "5": "Large increase: >= 20",
            "0": "NoData",
        },
        "rasters": raster_records,
        "documents": document_records,
        "readme": readme_path.name,
        "limitations": [
            "Historical reference snapshots, not annual monitoring.",
            "Different source materials across reference years.",
            "Observed change does not establish cause.",
            "Five-kilometre resolution limits local interpretation.",
            "Classification thresholds are descriptive.",
        ],
        "validation": {
            "all_nine_rasters_copied": len(raster_records) == 9,
            "all_rasters_readable": True,
            "all_rasters_share_same_grid": True,
            "all_five_documents_copied": len(document_records) == 5,
            "sha256_recorded": True,
        },
    }

    manifest_path = OUTPUT / "historical_forest_fraction_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Re-open every copied raster and verify its checksum.
    for record in raster_records:
        path = OUTPUT / record["file"]

        with rasterio.open(path) as ds:
            ds.read(1, window=((0, 1), (0, 1)))

        if sha256(path) != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")

    print("Historical forest-fraction GIS package created.")
    print("Rasters:", len(raster_records))
    print("Documents:", len(document_records))
    print("All raster grids match.")
    print("All raster checksums verified.")
    print("Output:", OUTPUT)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
