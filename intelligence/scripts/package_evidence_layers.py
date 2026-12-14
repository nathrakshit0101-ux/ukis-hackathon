
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import pandas as pd
import rasterio


# ============================================================
# PATHS
# ============================================================

INTELLIGENCE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = INTELLIGENCE_DIR / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "evidence_layer_package"

SOURCES = {
    "firms": DATA_DIR / "firms_uttarakhand_fire_intelligence.json",
    "nrsc_csv": DATA_DIR / "uttarakhand_nrsc_historical_fire_density.csv",
    "nrsc_tif": DATA_DIR / "uttarakhand_nrsc_historical_fire_density.tif",
    "era5": DATA_DIR / "location_fire_weather_screening_2026_v2.csv",
}


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def require_columns(dataframe, required, label):
    missing = sorted(set(required) - set(dataframe.columns))

    if missing:
        raise RuntimeError(
            f"{label} is missing required columns: {missing}"
        )


def check_coordinates(dataframe, latitude, longitude, label):
    lat = pd.to_numeric(dataframe[latitude], errors="coerce")
    lon = pd.to_numeric(dataframe[longitude], errors="coerce")

    if lat.isna().any() or lon.isna().any():
        raise RuntimeError(
            f"{label} contains invalid coordinates."
        )

    if not lat.between(-90, 90).all():
        raise RuntimeError(
            f"{label} contains latitude outside valid bounds."
        )

    if not lon.between(-180, 180).all():
        raise RuntimeError(
            f"{label} contains longitude outside valid bounds."
        )


def copy_source(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(
            f"Copy verification failed: {destination}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("VANDRISHTI AI - EVIDENCE LAYER PACKAGE")
    print("=" * 72)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}. "
            "Inspect it before running again."
        )

    for label, path in SOURCES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label} source file: {path}"
            )

    print("\nLoading and validating source datasets...")

    # --------------------------------------------------------
    # FIRMS
    # --------------------------------------------------------

    with open(
        SOURCES["firms"],
        "r",
        encoding="utf-8"
    ) as file:
        firms = json.load(file)

    if not isinstance(firms, dict):
        raise RuntimeError("FIRMS JSON must be an object.")

    if not isinstance(firms.get("metadata"), dict):
        raise RuntimeError("FIRMS metadata is missing.")

    firms_records = firms.get("records")

    if not isinstance(firms_records, list) or not firms_records:
        raise RuntimeError("FIRMS records are missing or empty.")

    firms_metadata = firms["metadata"]

    if len(firms_records) != firms_metadata.get("record_count"):
        raise RuntimeError(
            "FIRMS metadata record count does not match actual records."
        )

    firms_df = pd.DataFrame(firms_records)

    require_columns(
        firms_df,
        [
            "grid_id",
            "grid_center_longitude",
            "grid_center_latitude",
            "sp_total_observations",
            "nrt_total_observations",
            "evidence_interpretation",
            "sp_data_source",
            "nrt_data_source"
        ],
        "FIRMS"
    )

    if firms_df["grid_id"].duplicated().any():
        raise RuntimeError("FIRMS contains duplicate grid IDs.")

    check_coordinates(
        firms_df,
        "grid_center_latitude",
        "grid_center_longitude",
        "FIRMS"
    )

    for column in [
        "sp_total_observations",
        "nrt_total_observations"
    ]:
        values = pd.to_numeric(firms_df[column], errors="coerce")

        if values.isna().any() or (values < 0).any():
            raise RuntimeError(
                f"FIRMS has invalid values in {column}."
            )

    # --------------------------------------------------------
    # NRSC
    # --------------------------------------------------------

    nrsc_df = pd.read_csv(SOURCES["nrsc_csv"])

    require_columns(
        nrsc_df,
        [
            "grid_row",
            "grid_col",
            "longitude",
            "latitude",
            "historical_fire_density",
            "source",
            "source_product",
            "historical_period",
            "status"
        ],
        "NRSC"
    )

    if nrsc_df.empty:
        raise RuntimeError("NRSC CSV is empty.")

    if nrsc_df.duplicated(
        subset=["grid_row", "grid_col"]
    ).any():
        raise RuntimeError(
            "NRSC contains duplicate raster-cell keys."
        )

    check_coordinates(
        nrsc_df,
        "latitude",
        "longitude",
        "NRSC"
    )

    density = pd.to_numeric(
        nrsc_df["historical_fire_density"],
        errors="coerce"
    )

    if density.isna().any():
        raise RuntimeError(
            "NRSC contains invalid historical density values."
        )

    if not all(math.isfinite(float(value)) for value in density):
        raise RuntimeError(
            "NRSC contains non-finite density values."
        )

    if (density < 0).any():
        raise RuntimeError(
            "NRSC contains negative density values."
        )

    if not nrsc_df["status"].eq("HISTORICAL_REFERENCE").all():
        raise RuntimeError(
            "NRSC status must remain HISTORICAL_REFERENCE."
        )

    with rasterio.open(SOURCES["nrsc_tif"]) as raster:
        nrsc_raster_metadata = {
            "crs": str(raster.crs),
            "width": raster.width,
            "height": raster.height,
            "bands": raster.count,
            "resolution": list(raster.res),
            "bounds": [
                raster.bounds.left,
                raster.bounds.bottom,
                raster.bounds.right,
                raster.bounds.top
            ],
            "dtype": raster.dtypes[0],
            "nodata": raster.nodata
        }

        if raster.crs is None:
            raise RuntimeError("NRSC raster has no CRS.")

        if raster.count < 1:
            raise RuntimeError("NRSC raster has no bands.")

    # --------------------------------------------------------
    # ERA5
    # --------------------------------------------------------

    era5_df = pd.read_csv(SOURCES["era5"])

    require_columns(
        era5_df,
        [
            "screening_rank",
            "location_id",
            "valid_days",
            "first_evaluation_date",
            "last_evaluation_date",
            "mean_index",
            "median_index",
            "mean_heat",
            "mean_atmospheric_dryness",
            "mean_fuel_dryness",
            "mean_wind",
            "very_high_relative_days",
            "requested_latitude",
            "requested_longitude",
            "returned_latitude",
            "returned_longitude",
            "era5_grid_cell_id",
            "screening_method",
            "evaluation_period",
            "interpretation"
        ],
        "ERA5 screening"
    )

    if era5_df.empty:
        raise RuntimeError("ERA5 screening CSV is empty.")

    if era5_df["location_id"].isna().any():
        raise RuntimeError("ERA5 has missing location IDs.")

    check_coordinates(
        era5_df,
        "requested_latitude",
        "requested_longitude",
        "ERA5 requested locations"
    )

    check_coordinates(
        era5_df,
        "returned_latitude",
        "returned_longitude",
        "ERA5 returned grid locations"
    )

    if not era5_df["interpretation"].astype(str).str.contains(
        "not calibrated fire probability",
        case=False,
        regex=False
    ).all():
        raise RuntimeError(
            "ERA5 interpretation does not preserve the probability limitation."
        )

    if not era5_df["evaluation_period"].notna().all():
        raise RuntimeError(
            "ERA5 evaluation period contains missing values."
        )

    # --------------------------------------------------------
    # CREATE PACKAGE
    # --------------------------------------------------------

    print("\nAll source checks passed.")
    print("Creating separate evidence-layer package...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    package_files = {
        "firms_fire_evidence.json": SOURCES["firms"],
        "nrsc_historical_fire_density.csv": SOURCES["nrsc_csv"],
        "nrsc_historical_fire_density.tif": SOURCES["nrsc_tif"],
        "era5_environmental_screening_2026.csv": SOURCES["era5"]
    }

    for output_name, source_path in package_files.items():
        copy_source(
            source_path,
            OUTPUT_DIR / output_name
        )
        print("Copied:", output_name)

    # --------------------------------------------------------
    # PACKAGE MANIFEST
    # --------------------------------------------------------

    manifest = {
        "project": "VanDrishti AI",
        "package": "Independent Evidence Layers",
        "contract_version": "1.0",
        "generated_utc": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "layers": {
            "firms_fire_evidence": {
                "file": "firms_fire_evidence.json",
                "record_count": len(firms_records),
                "grid_size_m": firms_metadata["grid_size_m"],
                "grid_crs": firms_metadata["grid_crs"],
                "coordinate_crs": firms_metadata["coordinate_crs"],
                "source_periods": firms_metadata["source_periods"],
                "source_observation_totals": (
                    firms_metadata["source_observation_totals"]
                ),
                "interpretation": (
                    "Satellite thermal-anomaly evidence; "
                    "not verified fire incidents or predictions."
                ),
                "source_metadata": firms_metadata
            },

            "nrsc_historical_fire_density": {
                "csv_file": "nrsc_historical_fire_density.csv",
                "raster_file": "nrsc_historical_fire_density.tif",
                "record_count": len(nrsc_df),
                "valid_density_min": float(density.min()),
                "valid_density_max": float(density.max()),
                "historical_period": "Uncertain; see validation report",
                "status": "HISTORICAL_REFERENCE",
                "raster_metadata": nrsc_raster_metadata,
                "licensing_note": (
                    "Do not publicly host the original NRSC product. "
                    "Obtain NRSC clarification before public hosting "
                    "of derived visualisations or products."
                )
            },

            "era5_environmental_screening": {
                "file": "era5_environmental_screening_2026.csv",
                "record_count": len(era5_df),
                "evaluation_period": sorted(
                    era5_df["evaluation_period"].astype(str).unique().tolist()
                ),
                "screening_method": sorted(
                    era5_df["screening_method"].astype(str).unique().tolist()
                ),
                "interpretation": (
                    "Relative environmental screening; "
                    "not calibrated fire probability."
                )
            }
        },

        "files": {},

        "validation": {
            "firms_json_valid": True,
            "firms_record_count_matches_metadata": True,
            "firms_grid_ids_unique": True,
            "firms_coordinates_valid": True,
            "nrsc_csv_schema_valid": True,
            "nrsc_cell_keys_unique": True,
            "nrsc_density_values_valid": True,
            "nrsc_historical_status_preserved": True,
            "nrsc_raster_readable": True,
            "era5_schema_valid": True,
            "era5_requested_coordinates_valid": True,
            "era5_returned_coordinates_valid": True,
            "era5_interpretation_preserved": True,
            "source_layers_kept_separate": True
        },

        "interpretation_rules": [
            "FIRMS thermal detections are not individually verified incidents.",
            "NRT processing does not guarantee live status.",
            "Absence of detections does not establish absence of fire.",
            "NRSC AFD is historical context with an unresolved reference period.",
            "ERA5 screening is not calibrated fire probability.",
            "The three evidence layers must not be combined into an unvalidated score."
        ]
    }

    for output_name in package_files:
        path = OUTPUT_DIR / output_name

        manifest["files"][output_name] = {
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        }

    manifest_path = OUTPUT_DIR / "evidence_layer_manifest.json"

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # README
    # --------------------------------------------------------

    readme = """# VanDrishti AI - Independent Evidence Layers

This package contains three independent geospatial intelligence layers.

## Files

- `firms_fire_evidence.json`: 5 km VIIRS NOAA-21 fire-evidence grid summaries.
- `nrsc_historical_fire_density.csv`: NRSC historical AFD cell values.
- `nrsc_historical_fire_density.tif`: Uttarakhand-clipped NRSC raster.
- `era5_environmental_screening_2026.csv`: Location-level ERA5 screening.
- `evidence_layer_manifest.json`: Source metadata, checksums and validation.

## Interpretation

FIRMS thermal anomalies are not confirmed fire incidents.

NRSC AFD is historical reference data. Its exact reference period remains
uncertain and must not be represented as current fire activity.

ERA5 is relative environmental screening, not calibrated fire probability.
It is reanalysis, not direct local station measurement.

The three layers are kept separate. Do not combine them into an
unvalidated numerical risk score.

## NRSC licensing

The NRSC/ISRO policy restricts internet-based hosting of the original
product. Do not make the original TIFF publicly downloadable.
Obtain written clarification from NRSC/ISRO before public hosting of
derived visualisations or products.

Preserve source attribution.

## Integration status

This package is a validated data handoff. It does not itself implement
backend API routes, frontend map integration, live satellite ingestion
or continuous monitoring.
"""

    (OUTPUT_DIR / "README.md").write_text(
        readme,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINAL VERIFICATION
    # --------------------------------------------------------

    expected_files = list(package_files) + [
        "evidence_layer_manifest.json",
        "README.md"
    ]

    for name in expected_files:
        path = OUTPUT_DIR / name

        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Package output verification failed: {name}"
            )

    print("\n" + "=" * 72)
    print("EVIDENCE LAYER PACKAGE COMPLETED")
    print("=" * 72)

    print("FIRMS grid records:", len(firms_records))
    print("NRSC CSV cells:", len(nrsc_df))
    print("ERA5 screening locations:", len(era5_df))
    print("Package files:", len(expected_files))
    print("Output directory:", OUTPUT_DIR)

    print("\nVALIDATION: ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
