
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import pystac_client
import planetary_computer
import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BASE_DIR.parent

sys.path.insert(0, str(BASE_DIR / "scripts"))

import process_sentinel2_batch as processor


TARGET_TILE = "44RKU"
TARGET_MONTH = "2026-11"
TARGET_SCENE_ID = (
    "S2B_MSIL2A_20261124T053149_R105_T44RKU_20261124T073301"
)

RECOVERY_REPORT = (
    BASE_DIR / "reports" / "sentinel2_single_scene_recovery.csv"
)


def main():

    print("=" * 70)
    print("VANDRISHTI AI - SINGLE SCENE SENTINEL-2 RECOVERY")
    print("=" * 70)

    with open(
        processor.SELECTION_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        scenes = list(csv.DictReader(file))

    matches = [
        scene for scene in scenes
        if scene["tile"] == TARGET_TILE
        and scene["month"] == TARGET_MONTH
        and scene["scene_id"] == TARGET_SCENE_ID
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one selected scene; found {len(matches)}."
        )

    scene = matches[0]
    # Initialize the same Uttarakhand boundary used by the batch processor.
    import json
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with open(
        processor.BOUNDARY_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        boundary_data = json.load(file)

    processor.boundary = unary_union([
        shape(feature["geometry"])
        for feature in boundary_data["features"]
    ]).buffer(0)

    if processor.boundary.is_empty:
        raise RuntimeError("Uttarakhand boundary geometry is empty.")

    print("Uttarakhand boundary initialized.")

    output_path = processor.OUTPUT_DIR / (
        f"S2_{TARGET_MONTH}_{TARGET_TILE}_indices_20m_validated.tif"
    )

    print("\nTarget scene:", TARGET_SCENE_ID)
    print("Output:", output_path)

    if output_path.exists():
        try:
            existing = processor.check_existing_output(
                output_path,
                TARGET_SCENE_ID
            )
        except Exception as exc:
            raise RuntimeError(
                "An output file already exists but failed validation. "
                "Stopping without overwriting it."
            ) from exc

        if existing is not None:
            print(
                "\nA valid output already exists. No processing needed."
            )
            return

    print("\nConnecting to Planetary Computer...")
    catalog = pystac_client.Client.open(processor.CATALOG_URL)

    print("Retrieving fresh STAC item...")
    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            ids=[TARGET_SCENE_ID],
        ).items()
    )

    if len(items) != 1:
        raise RuntimeError(
            f"Expected one STAC item; received {len(items)}."
        )

    item = items[0]

    print("STAC item retrieved:", item.id)

    record = processor.make_record(scene)
    started = time.time()
    last_error = None

    with rasterio.Env(
        GDAL_CACHEMAX=256,
        GDAL_NUM_THREADS="2",
        GDAL_HTTP_TIMEOUT="120",
        GDAL_HTTP_CONNECTTIMEOUT="30",
        GDAL_HTTP_MULTIRANGE="YES",
        CPL_VSIL_CURL_CACHE_SIZE="20000000",
    ):

        for attempt in range(1, 4):

            print(f"\nRECOVERY ATTEMPT {attempt}/3")

            try:
                valid_count, saved_path, elapsed = (
                    processor.process_scene(scene, item)
                )

                last_error = None
                break

            except Exception as exc:
                last_error = exc
                print("Attempt failed:", repr(exc))
                print(traceback.format_exc())

                if attempt < 3:
                    time.sleep(15 * attempt)

    if last_error is not None:
        record["status"] = "FAILED"
        record["error"] = traceback.format_exc()
        record["processing_seconds"] = round(
            time.time() - started, 2
        )

        print("\nRecovery failed after three attempts.")
    else:
        record["status"] = "SUCCESS"
        record["valid_pixels"] = valid_count
        record["output_file"] = str(saved_path)
        record["processing_seconds"] = round(elapsed, 2)

        # Independently verify the final output.
        verified_count = processor.check_existing_output(
            Path(saved_path),
            TARGET_SCENE_ID
        )

        if verified_count is None or verified_count != valid_count:
            raise RuntimeError(
                "Post-processing validation did not match "
                "the processing result."
            )

        print("\nRECOVERY SUCCESS")
        print("Validated pixels:", verified_count)
        print("Saved output:", saved_path)

    RECOVERY_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RECOVERY_REPORT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=processor.MANIFEST_FIELDS
        )
        writer.writeheader()
        writer.writerow(record)

    print("\nRecovery report:", RECOVERY_REPORT)


if __name__ == "__main__":
    main()
