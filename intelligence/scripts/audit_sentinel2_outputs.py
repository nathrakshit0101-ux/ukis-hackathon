
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_FILE = (
    BASE_DIR
    / "reports"
    / "sentinel2_batch_processing_manifest.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "sentinel2"
)

REPORT_DIR = BASE_DIR / "reports"

AUDIT_CSV = REPORT_DIR / "sentinel2_output_audit.csv"
AUDIT_JSON = REPORT_DIR / "sentinel2_output_audit.json"

EXPECTED_BANDS = ["NDVI", "NDMI", "NBR"]
EXPECTED_NODATA = -9999.0

RECOVERED_SCENES = {
    "S2B_MSIL2A_20261124T053149_R105_T44RKU_20261124T073301"
}


def expected_output_path(row):
    if pd.notna(row.get("output_file")):
        path = Path(str(row["output_file"]))

        if not path.is_absolute():
            path = BASE_DIR / path

        if path.exists():
            return path

    return (
        OUTPUT_DIR
        / f"S2_{row['month']}_{row['tile']}_indices_20m_validated.tif"
    )


def inspect_raster(path, expected_scene_id):

    result = {
        "file_exists": path.exists(),
        "metadata_valid": False,
        "sample_data_valid": False,
        "band_count": None,
        "band_descriptions": None,
        "crs": None,
        "width": None,
        "height": None,
        "nodata": None,
        "scene_id_tag": None,
        "forest_mask_applied": None,
        "sample_valid_pixels": 0,
        "error": None
    }

    if not path.exists():
        result["error"] = "Output file does not exist."
        return result

    try:
        with rasterio.open(path) as src:

            result["band_count"] = src.count
            result["band_descriptions"] = list(src.descriptions)
            result["crs"] = str(src.crs)
            result["width"] = src.width
            result["height"] = src.height
            result["nodata"] = src.nodata

            tags = src.tags()

            result["scene_id_tag"] = tags.get("scene_id")
            result["forest_mask_applied"] = tags.get(
                "forest_mask_applied"
            )

            if src.count != 3:
                raise RuntimeError(
                    f"Expected 3 bands, found {src.count}"
                )

            if list(src.descriptions) != EXPECTED_BANDS:
                raise RuntimeError(
                    f"Unexpected band descriptions: {src.descriptions}"
                )

            if src.crs is None:
                raise RuntimeError("Missing CRS.")

            if src.width <= 0 or src.height <= 0:
                raise RuntimeError("Invalid raster dimensions.")

            if src.nodata is None or not np.isclose(
                src.nodata,
                EXPECTED_NODATA
            ):
                raise RuntimeError(
                    f"Unexpected NoData value: {src.nodata}"
                )

            if result["scene_id_tag"] != expected_scene_id:
                raise RuntimeError(
                    "Scene ID tag mismatch. "
                    f"Expected={expected_scene_id}, "
                    f"Found={result['scene_id_tag']}"
                )

            if str(result["forest_mask_applied"]).lower() != "false":
                raise RuntimeError(
                    "Unexpected forest_mask_applied tag: "
                    f"{result['forest_mask_applied']}"
                )

            result["metadata_valid"] = True

            # Inspect several small windows rather than reading
            # every pixel in all 30 large rasters.
            sample_size = min(256, src.width, src.height)

            positions = [
                (0, 0),
                (max(0, src.height // 2 - sample_size // 2),
                 max(0, src.width // 2 - sample_size // 2)),
                (max(0, src.height - sample_size),
                 max(0, src.width - sample_size))
            ]

            valid_count = 0

            for row_offset, col_offset in positions:

                window = Window(
                    col_offset,
                    row_offset,
                    sample_size,
                    sample_size
                )

                data = src.read(
                    indexes=[1, 2, 3],
                    window=window,
                    masked=False
                )

                valid = (
                    np.isfinite(data).all(axis=0)
                    & (data != EXPECTED_NODATA).all(axis=0)
                )

                valid_count += int(valid.sum())

            result["sample_valid_pixels"] = valid_count
            result["sample_data_valid"] = valid_count > 0

            if not result["sample_data_valid"]:
                raise RuntimeError(
                    "No valid pixels found in sampled raster windows."
                )

    except Exception as exc:
        result["error"] = repr(exc)

    return result


def main():

    print("=" * 72)
    print("VANDRISHTI AI - SENTINEL-2 OUTPUT AUDIT")
    print("=" * 72)

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST_FILE)

    required_columns = {
        "tile",
        "month",
        "scene_id",
        "status",
        "output_file"
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise RuntimeError(
            f"Manifest missing columns: {sorted(missing)}"
        )

    if len(manifest) != 30:
        raise RuntimeError(
            f"Expected 30 selected scenes, found {len(manifest)}"
        )

    results = []

    for index, row in manifest.iterrows():

        scene_id = str(row["scene_id"])
        path = expected_output_path(row)

        print(
            f"\n[{index + 1}/30] "
            f"{row['tile']} | {row['month']}"
        )

        recovered = scene_id in RECOVERED_SCENES

        inspection = inspect_raster(
            path,
            scene_id
        )

        if inspection["metadata_valid"] and inspection["sample_data_valid"]:
            audit_status = "PASS"
        else:
            audit_status = "FAIL"

        result = {
            "tile": row["tile"],
            "month": row["month"],
            "scene_id": scene_id,
            "original_manifest_status": row["status"],
            "recovered_separately": recovered,
            "audit_status": audit_status,
            "output_file": str(path),
            **inspection
        }

        results.append(result)

        print("Original status:", row["status"])
        print("Recovered separately:", recovered)
        print("File exists:", inspection["file_exists"])
        print("Metadata valid:", inspection["metadata_valid"])
        print("Sample data valid:", inspection["sample_data_valid"])
        print("Audit:", audit_status)

        if inspection["error"]:
            print("Error:", inspection["error"])

    audit = pd.DataFrame(results)

    audit.to_csv(
        AUDIT_CSV,
        index=False,
        encoding="utf-8"
    )

    passed = int((audit["audit_status"] == "PASS").sum())
    failed = int((audit["audit_status"] == "FAIL").sum())

    summary = {
        "project": "VanDrishti AI",
        "audit": "Sentinel-2 selected scene output audit",
        "selected_scenes": len(audit),
        "passed": passed,
        "failed": failed,
        "recovered_separately": int(
            audit["recovered_separately"].sum()
        ),
        "audit_scope": (
            "File existence, raster metadata, band descriptions, "
            "CRS, NoData, scene identity, forest-mask tag and "
            "sampled pixel validity. This is not a full-pixel "
            "coverage or cloud-quality audit."
        ),
        "results": results
    }

    with open(
        AUDIT_JSON,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    print("\n" + "=" * 72)
    print("SENTINEL-2 OUTPUT AUDIT SUMMARY")
    print("=" * 72)

    print("Selected scenes:", len(audit))
    print("Passed:", passed)
    print("Failed:", failed)
    print(
        "Recovered separately:",
        summary["recovered_separately"]
    )

    print("\nTILE-MONTH AUDIT:")
    print(
        audit.pivot(
            index="tile",
            columns="month",
            values="audit_status"
        ).to_string()
    )

    print("\nAUDIT CSV:", AUDIT_CSV)
    print("AUDIT JSON:", AUDIT_JSON)

    if failed:
        print("\nSome outputs need investigation.")
    else:
        print("\nALL 30 RASTER OUTPUTS PASSED THE METADATA AND SAMPLE AUDIT.")


if __name__ == "__main__":
    main()
