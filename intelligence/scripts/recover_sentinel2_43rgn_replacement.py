
import csv
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pystac_client
import rasterio


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSOR_FILE = (
    BASE_DIR / "scripts" / "process_sentinel2_batch.py"
)

RECOVERY_DIR = (
    BASE_DIR / "data" / "processed"
    / "sentinel2_recovery" / "2026-12" / "43RGN"
)

REPORT_DIR = BASE_DIR / "reports"

REPORT_FILE = (
    REPORT_DIR / "sentinel2_43RGN_replacement_recovery.json"
)

SCENE_ID = (
    "S2A_MSIL2A_20261201T053231_R105_T43RGN_20261201T102105"
)

EXPECTED_TILE = "43RGN"
EXPECTED_MONTH = "2026-12"

EXPECTED_DATETIME = "2026-12-01T05:32:31"

EXPECTED_CLOUD_COVER = 44.376478

CATALOG_URL = (
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

COLLECTION = "sentinel-2-l2a"


# =========================================================
# UTILITIES
# =========================================================

def write_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = REPORT_FILE.with_suffix(".tmp")

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            default=str
        )

    temporary.replace(REPORT_FILE)


def load_processor():

    if not PROCESSOR_FILE.exists():
        raise FileNotFoundError(PROCESSOR_FILE)

    spec = importlib.util.spec_from_file_location(
        "vandrishti_sentinel2_processor",
        PROCESSOR_FILE
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load existing Sentinel-2 processor."
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


# =========================================================
# RETRIEVE AND VERIFY EXACT STAC SCENE
# =========================================================

def get_item(catalog):

    print(
        "\nSearching for exact replacement scene...",
        flush=True
    )

    items = list(
        catalog.search(
            collections=[COLLECTION],
            ids=[SCENE_ID]
        ).items()
    )

    matching = [
        item for item in items
        if item.id == SCENE_ID
    ]

    if len(matching) != 1:
        raise RuntimeError(
            "Expected exactly one matching STAC item; "
            f"received {len(matching)}."
        )

    item = matching[0]

    properties = item.properties

    # Correct Planetary Computer field:
    # grid:code = MGRS-43RGN

    grid_code = str(
        properties.get("grid:code", "")
    ).strip()

    expected_grid_code = (
        f"MGRS-{EXPECTED_TILE}"
    )

    if grid_code != expected_grid_code:
        raise RuntimeError(
            f"Unexpected STAC grid code: {grid_code!r}; "
            f"expected {expected_grid_code!r}."
        )

    datetime_value = str(
        properties.get("datetime", "")
    )

    if not datetime_value.startswith(
        EXPECTED_DATETIME
    ):
        raise RuntimeError(
            "STAC acquisition datetime does not match "
            f"the expected acquisition: {datetime_value}"
        )

    cloud = float(
        properties.get(
            "eo:cloud_cover",
            float("nan")
        )
    )

    if not math.isfinite(cloud):
        raise RuntimeError(
            "STAC cloud cover is missing or invalid."
        )

    if abs(
        cloud - EXPECTED_CLOUD_COVER
    ) > 0.01:

        raise RuntimeError(
            "STAC cloud cover differs from the recorded "
            f"candidate: {cloud}"
        )

    required_assets = {
        "B04",
        "B08",
        "B11",
        "B12",
        "SCL",
    }

    missing = (
        required_assets -
        set(item.assets.keys())
    )

    if missing:
        raise RuntimeError(
            "Replacement scene is missing assets: "
            f"{sorted(missing)}"
        )

    print(
        "Exact scene confirmed:",
        item.id,
        flush=True
    )

    print(
        "Grid code:",
        grid_code,
        flush=True
    )

    print(
        "Datetime:",
        datetime_value,
        flush=True
    )

    print(
        "Cloud cover:",
        cloud,
        "%",
        flush=True
    )

    print(
        "Required assets: all present",
        flush=True
    )

    return item


# =========================================================
# INDEPENDENT OUTPUT VALIDATION
# =========================================================

def validate_output(
    output_path,
    expected_scene_id,
    expected_valid_count
):

    print(
        "\nIndependent GeoTIFF validation...",
        flush=True
    )

    if not output_path.exists():
        raise RuntimeError(
            "Expected recovery output does not exist."
        )

    if output_path.stat().st_size == 0:
        raise RuntimeError(
            "Recovery output is empty."
        )

    band_min = [
        float("inf"),
        float("inf"),
        float("inf"),
    ]

    band_max = [
        float("-inf"),
        float("-inf"),
        float("-inf"),
    ]

    valid_count = 0
    windows_checked = 0

    with rasterio.open(output_path) as src:

        if src.count != 3:
            raise RuntimeError(
                f"Expected 3 index bands, found {src.count}."
            )

        if src.crs is None:
            raise RuntimeError(
                "Output raster has no CRS."
            )

        if src.nodata is None:
            raise RuntimeError(
                "Output raster has no nodata value."
            )

        if not np.isclose(
            float(src.nodata),
            -9999.0
        ):
            raise RuntimeError(
                f"Unexpected nodata value: {src.nodata}"
            )

        tags = src.tags()

        if tags.get("scene_id") != expected_scene_id:
            raise RuntimeError(
                "Output scene identity does not match "
                "the requested replacement."
            )

        if tags.get("tile") != EXPECTED_TILE:
            raise RuntimeError(
                "Output tile metadata is incorrect."
            )

        if tags.get("month") != EXPECTED_MONTH:
            raise RuntimeError(
                "Output month metadata is incorrect."
            )

        tagged_count = int(
            tags.get(
                "valid_pixel_count",
                "-1"
            )
        )

        if tagged_count != expected_valid_count:
            raise RuntimeError(
                "Output metadata valid-pixel count "
                "does not match the processing result."
            )

        for _, window in src.block_windows(1):

            arrays = [
                src.read(
                    band_number,
                    window=window
                )
                for band_number in (1, 2, 3)
            ]

            masks = [
                src.read_masks(
                    band_number,
                    window=window
                ) > 0
                for band_number in (1, 2, 3)
            ]

            if not (
                np.array_equal(
                    masks[0],
                    masks[1]
                )
                and
                np.array_equal(
                    masks[0],
                    masks[2]
                )
            ):

                raise RuntimeError(
                    "Index bands do not share an identical "
                    "valid-pixel mask."
                )

            valid = masks[0]

            windows_checked += 1

            if not valid.any():
                continue

            valid_count += int(
                valid.sum()
            )

            for index, array in enumerate(arrays):

                values = array[valid]

                if not np.isfinite(values).all():
                    raise RuntimeError(
                        "Non-finite values found in a valid "
                        "index pixel."
                    )

                minimum = float(values.min())
                maximum = float(values.max())

                if (
                    minimum < -1.00001
                    or maximum > 1.00001
                ):

                    raise RuntimeError(
                        "Index values outside [-1, 1]."
                    )

                band_min[index] = min(
                    band_min[index],
                    minimum
                )

                band_max[index] = max(
                    band_max[index],
                    maximum
                )

        if valid_count != expected_valid_count:
            raise RuntimeError(
                "Independent valid-pixel count differs: "
                f"processor={expected_valid_count:,}, "
                f"raster={valid_count:,}."
            )

        if valid_count <= 0:
            raise RuntimeError(
                "Output contains no valid pixels."
            )

        result = {
            "scene_id": tags.get("scene_id"),
            "tile": tags.get("tile"),
            "month": tags.get("month"),
            "crs": str(src.crs),
            "width": src.width,
            "height": src.height,
            "band_count": src.count,
            "nodata": float(src.nodata),
            "valid_pixels": valid_count,
            "windows_checked": windows_checked,
            "band_names": [
                "NDVI",
                "NDMI",
                "NBR",
            ],
            "band_min": band_min,
            "band_max": band_max,
            "identical_band_masks": True,
            "index_ranges_valid": True,
        }

    return result


# =========================================================
# MAIN RECOVERY
# =========================================================

def main():

    started = time.time()

    report = {
        "task": (
            "isolated_sentinel2_43rgn_replacement"
        ),
        "status": "STARTED",
        "original_failed_scene_preserved": True,
        "production_selection_modified": False,
        "production_manifest_modified": False,
        "production_outputs_modified": False,
        "replacement_scene_id": SCENE_ID,
        "expected_tile": EXPECTED_TILE,
        "expected_month": EXPECTED_MONTH,
        "recovery_directory": str(RECOVERY_DIR),
    }

    try:

        print("=" * 70, flush=True)

        print(
            "VANDRISHTI AI - ISOLATED 43RGN SCENE RECOVERY",
            flush=True
        )

        print("=" * 70, flush=True)

        # Do not overwrite a previous recovery attempt.

        if RECOVERY_DIR.exists():

            existing = list(
                RECOVERY_DIR.iterdir()
            )

            if existing:

                raise RuntimeError(
                    "Recovery directory already contains files. "
                    "No existing recovery output will be overwritten: "
                    f"{RECOVERY_DIR}"
                )

        RECOVERY_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        # Load the original processor without editing it.

        processor = load_processor()

        # Redirect its output to the isolated directory.

        processor.OUTPUT_DIR = RECOVERY_DIR

        # Load the original Uttarakhand boundary.

        processor.boundary = (
            processor.load_boundary()
        )

        if processor.boundary is None:
            raise RuntimeError(
                "Uttarakhand boundary could not be loaded."
            )

        print(
            "\nProduction output directory remains:",
            BASE_DIR / "data/processed/sentinel2",
            flush=True
        )

        print(
            "Isolated recovery output directory:",
            RECOVERY_DIR,
            flush=True
        )

        # Retrieve exact alternative STAC acquisition.

        catalog = pystac_client.Client.open(
            CATALOG_URL
        )

        item = get_item(catalog)

        scene = {
            "tile": EXPECTED_TILE,
            "month": EXPECTED_MONTH,
            "scene_id": SCENE_ID,
            "datetime": EXPECTED_DATETIME,
            "cloud_cover_percent": str(
                EXPECTED_CLOUD_COVER
            ),
        }

        print(
            "\nStarting original processor on replacement scene...",
            flush=True
        )

        valid_count, output_path, elapsed = (
            processor.process_scene(
                scene,
                item
            )
        )

        report["processor_valid_pixels"] = int(
            valid_count
        )

        report["processing_seconds"] = float(
            elapsed
        )

        report["output_file"] = str(
            output_path
        )

        # Independently inspect the complete output.

        independent = validate_output(
            output_path,
            SCENE_ID,
            int(valid_count)
        )

        report["independent_validation"] = (
            independent
        )

        report["status"] = (
            "SUCCESS_VALIDATED"
        )

        report["message"] = (
            "Replacement scene processed and independently "
            "validated in isolation. Production files and "
            "manifest remain unchanged."
        )

        print("\n" + "=" * 70, flush=True)

        print(
            "RECOVERY PROCESSING AND VALIDATION SUCCEEDED",
            flush=True
        )

        print("=" * 70, flush=True)

        print(
            "Valid pixels:",
            f"{valid_count:,}",
            flush=True
        )

        print(
            "Recovery output:",
            output_path,
            flush=True
        )

    except Exception as exc:

        report["status"] = "FAILED"

        report["error"] = str(exc)

        report["traceback"] = (
            traceback.format_exc()
        )

        print(
            "\nRECOVERY FAILED:",
            str(exc),
            flush=True
        )

        traceback.print_exc()

    finally:

        report["elapsed_seconds"] = (
            time.time() - started
        )

        try:

            write_report(report)

            print(
                "\nRecovery audit report:",
                REPORT_FILE,
                flush=True
            )

        except Exception:

            traceback.print_exc()

    if report["status"] != "SUCCESS_VALIDATED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
