
import json
import shutil
from pathlib import Path


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "gis_export"
    / "gis_export_manifest.json"
)

HISTORICAL_PACKAGE_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "gis_export"
    / "historical_forest_fraction"
)

PACKAGE_MANIFEST_PATH = (
    HISTORICAL_PACKAGE_DIR
    / "historical_forest_fraction_manifest.json"
)


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"GIS export manifest not found: {MANIFEST_PATH}"
        )

    if not PACKAGE_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Historical package manifest not found: "
            f"{PACKAGE_MANIFEST_PATH}"
        )

    # Read and preserve the complete existing manifest.
    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    # Read the historical package's own verified manifest.
    with PACKAGE_MANIFEST_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        package_manifest = json.load(file)

    raster_files = sorted(
        HISTORICAL_PACKAGE_DIR.glob("*.tif")
    )

    supporting_files = [
        path
        for path in HISTORICAL_PACKAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".csv", ".json"}
        and path.name != "historical_forest_fraction_manifest.json"
    ]

    if len(raster_files) != 9:
        raise ValueError(
            f"Expected 9 GeoTIFFs, found {len(raster_files)}"
        )

    if len(supporting_files) != 5:
        raise ValueError(
            f"Expected 5 supporting CSV/JSON files, "
            f"found {len(supporting_files)}"
        )

    # Add a separate historical evidence package entry.
    # Existing manifest fields remain untouched.
    manifest["historical_forest_fraction"] = {
        "directory": "historical_forest_fraction",
        "package_manifest": (
            "historical_forest_fraction/"
            "historical_forest_fraction_manifest.json"
        ),
        "periods": [
            "1930",
            "1975",
            "2013"
        ],
        "raster_count": len(raster_files),
        "raster_types": {
            "forest_fraction_reference": 3,
            "continuous_percentage_point_change": 3,
            "classified_historical_change": 3
        },
        "supporting_document_count": len(supporting_files),
        "grid": {
            "resolution": "5000 metres",
            "dimensions": "69 x 61",
            "valid_cells": 2131,
            "coordinate_reference_system": (
                "Custom WGS 84 Albers Equal Area"
            ),
            "boundary_method": (
                "Uttarakhand boundary pixel-centre inclusion"
            )
        },
        "interpretation": (
            "Historical forest-fraction reference and change "
            "screening for 1930, 1975 and 2013. Change values "
            "are percentage-point differences, not recent "
            "forest-loss measurements."
        ),
        "limitations": [
            "Historical reference epochs only; not current monitoring.",
            "Five-kilometre grid; not suitable for parcel-level interpretation.",
            "Historical source mapping methods differ between epochs.",
            "Class labels are descriptive change intervals, not ecological severity classes.",
            "Boundary-edge area estimates may differ from published totals."
        ],
        "validation": {
            "package_manifest_present": True,
            "nine_geotiffs_present": True,
            "five_supporting_documents_present": True,
            "package_manifest_loaded": True
        }
    }

    # Keep a backup before changing the original manifest.
    backup_path = MANIFEST_PATH.with_suffix(
        MANIFEST_PATH.suffix + ".bak"
    )
    shutil.copy2(MANIFEST_PATH, backup_path)

    # Write the updated manifest.
    with MANIFEST_PATH.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False
        )
        file.write("\n")

    # Reopen and validate the written JSON.
    with MANIFEST_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        verified = json.load(file)

    required_existing_keys = {
        "project",
        "package",
        "coordinate_reference_system",
        "distance_units",
        "sources",
        "outputs",
        "validation",
        "interpretation_caveats"
    }

    missing_keys = required_existing_keys - set(verified)

    if missing_keys:
        raise RuntimeError(
            f"Existing manifest keys missing after update: "
            f"{sorted(missing_keys)}"
        )

    if verified["outputs"]["forest_patch_intelligence.geojson"]["features"] != 216:
        raise RuntimeError("Existing forest patch count changed.")

    if verified["historical_forest_fraction"]["raster_count"] != 9:
        raise RuntimeError("Historical raster count validation failed.")

    print("GIS export manifest updated successfully.")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Backup:   {backup_path}")
    print("Existing GIS export records preserved.")
    print("Historical forest-fraction package: 9 GeoTIFFs.")
    print("Supporting CSV/JSON documents: 5.")
    print("JSON read-back validation: PASS.")


if __name__ == "__main__":
    main()
