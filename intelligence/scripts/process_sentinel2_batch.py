
import csv
import json
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
import pystac_client
import planetary_computer
import rasterio
import shapely

from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform

from pyproj import Transformer
from shapely.geometry import shape, mapping, box
from shapely.ops import unary_union


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = BASE_DIR / "data/raw/uttarakhand_boundary.geojson"
SELECTION_FILE = BASE_DIR / "data/interim/sentinel2_selected_scenes.csv"

OUTPUT_DIR = BASE_DIR / "data/processed/sentinel2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_FILE = REPORT_DIR / "sentinel2_batch_processing_manifest.csv"

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

BANDS = ["B04", "B08", "B11", "B12"]

BAND_IDS = {
    "B04": 3,
    "B08": 7,
    "B11": 11,
    "B12": 12,
}

INVALID_SCL = [0, 1, 3, 7, 8, 9, 10, 11]

OUTPUT_NODATA = -9999.0
DENOMINATOR_EPSILON = 1e-6

BLOCK_SIZE = 512

MANIFEST_FIELDS = [
    "tile",
    "month",
    "scene_id",
    "datetime",
    "cloud_cover_percent",
    "status",
    "valid_pixels",
    "output_file",
    "processing_seconds",
    "error",
]

PRESERVED_STATUSES = {
    "RECOVERED_VALIDATED",
}


# =========================================================
# MANIFEST CHECKPOINT AND RECOVERY
# =========================================================

manifest_records = {}


def load_manifest():
    """
    Restore all previous manifest records.

    Historical records are retained even when their scenes
    are absent from the current selection CSV.
    """

    manifest_records.clear()

    if not MANIFEST_FILE.exists():
        print(
            "No previous manifest found. Starting a new manifest.",
            flush=True
        )
        return

    with open(
        MANIFEST_FILE,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise RuntimeError(
                "Existing manifest has no header."
            )

        required = set(MANIFEST_FIELDS)

        if not required.issubset(set(reader.fieldnames)):
            raise RuntimeError(
                "Existing manifest is missing required columns. "
                "It has not been overwritten."
            )

        for row_number, row in enumerate(reader, start=2):

            scene_id = (row.get("scene_id") or "").strip()

            if not scene_id:
                raise RuntimeError(
                    "Existing manifest contains an empty scene ID "
                    f"at CSV row {row_number}. "
                    "The manifest has not been overwritten."
                )

            if scene_id in manifest_records:
                raise RuntimeError(
                    f"Duplicate scene ID in existing manifest: {scene_id}"
                )

            manifest_records[scene_id] = {
                field: row.get(field, "") or ""
                for field in MANIFEST_FIELDS
            }

    print(
        "Previous manifest records restored:",
        len(manifest_records),
        flush=True
    )


def save_manifest():
    """
    Atomically save all known manifest records.
    """

    temporary_file = MANIFEST_FILE.with_suffix(".tmp")

    with open(
        temporary_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=MANIFEST_FIELDS,
            extrasaction="ignore"
        )

        writer.writeheader()

        for record in manifest_records.values():
            writer.writerow({
                field: record.get(field, "")
                for field in MANIFEST_FIELDS
            })

    temporary_file.replace(MANIFEST_FILE)


def make_record(scene):
    """
    Create a record while retaining previous information
    for the same scene ID.
    """

    scene_id = scene["scene_id"]

    previous = manifest_records.get(scene_id, {})

    record = {
        field: previous.get(field, "")
        for field in MANIFEST_FIELDS
    }

    record.update({
        "tile": scene["tile"],
        "month": scene["month"],
        "scene_id": scene_id,
        "datetime": scene["datetime"],
        "cloud_cover_percent": scene["cloud_cover_percent"],
    })

    return record


def validate_manifest_tile_months(scenes):
    """
    Prevent a different scene from replacing a scene already
    recorded for the same tile/month.

    Output filenames are tile/month based, so changing the
    acquisition for an existing pair could overwrite a
    previously validated raster.
    """

    manifest_pairs = {}

    for scene_id, record in manifest_records.items():

        tile = str(record.get("tile", "")).strip()
        month = str(record.get("month", "")).strip()

        if not tile or not month:
            continue

        pair = (tile, month)

        previous_scene_id = manifest_pairs.get(pair)

        if (
            previous_scene_id is not None
            and previous_scene_id != scene_id
        ):
            raise RuntimeError(
                "The existing manifest contains multiple scene IDs "
                "for the same tile/month.\n"
                f"Tile/month: {pair}\n"
                f"Scene IDs: {previous_scene_id}, {scene_id}\n"
                "Resolve this conflict manually before processing."
            )

        manifest_pairs[pair] = scene_id

    for scene in scenes:

        pair = (
            scene["tile"],
            scene["month"]
        )

        recorded_scene_id = manifest_pairs.get(pair)

        if (
            recorded_scene_id is not None
            and recorded_scene_id != scene["scene_id"]
        ):
            raise RuntimeError(
                "Scene selection conflicts with the existing manifest.\n"
                f"Tile/month: {pair}\n"
                f"Previously recorded scene: {recorded_scene_id}\n"
                f"Newly selected scene: {scene['scene_id']}\n"
                "The existing scene selection and raster must not "
                "be silently replaced."
            )


# =========================================================
# EXISTING OUTPUT IDENTITY CHECK
# =========================================================

def read_existing_output_scene_id(output_path):
    """
    Read the scene ID stored inside an existing raster.

    An existing file with a missing scene ID is considered
    unidentified and must never be overwritten automatically.
    """

    if not output_path.exists():
        return None

    with rasterio.open(output_path) as src:
        return src.tags().get("scene_id")


def enforce_output_identity(output_path, expected_scene_id):
    """
    Refuse to overwrite an existing output unless its embedded
    scene ID exactly matches the requested scene.
    """

    if not output_path.exists():
        return

    existing_scene_id = read_existing_output_scene_id(output_path)

    if not existing_scene_id:
        raise RuntimeError(
            "Existing output has no scene_id metadata. "
            "Refusing to overwrite an unidentified raster.\n"
            f"Output: {output_path}"
        )

    if existing_scene_id != expected_scene_id:
        raise RuntimeError(
            "Existing output belongs to a different Sentinel-2 scene. "
            "Refusing to overwrite it.\n"
            f"Existing scene: {existing_scene_id}\n"
            f"Selected scene: {expected_scene_id}\n"
            f"Output: {output_path}"
        )


# =========================================================
# CHECK EXISTING OUTPUT
# =========================================================

def check_existing_output(output_path, scene_id):
    """
    Independently validate an existing raster.

    Returns:
        Number of valid pixels, if the output passes.

    Raises:
        RuntimeError for an invalid or mismatched output.
    """

    if not output_path.exists():
        return None

    enforce_output_identity(output_path, scene_id)

    with rasterio.open(output_path) as src:

        if (
            src.count != 3
            or src.descriptions != ("NDVI", "NDMI", "NBR")
            or src.tags().get("scene_id") != scene_id
            or src.tags().get("forest_mask_applied") != "false"
            or src.nodata != OUTPUT_NODATA
        ):
            raise RuntimeError(
                "Existing output failed metadata validation: "
                f"{output_path}"
            )

        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        boundary_projected = shapely.transform(
            boundary,
            transformer.transform,
            interleaved=False
        )

        valid_pixels = 0

        for _, window in src.block_windows(1):

            band_masks = src.read_masks(window=window)

            common_mask = np.all(
                band_masks > 0,
                axis=0
            )

            if not np.all(
                (band_masks > 0)
                == common_mask[np.newaxis, :, :]
            ):
                raise RuntimeError(
                    "Existing output has inconsistent band masks: "
                    f"{output_path}"
                )

            block_transform = src.window_transform(window)

            inside = geometry_mask(
                [mapping(boundary_projected)],
                out_shape=(
                    int(window.height),
                    int(window.width)
                ),
                transform=block_transform,
                invert=True,
            )

            if np.any(common_mask & ~inside):
                raise RuntimeError(
                    "Existing output contains valid pixels outside "
                    f"Uttarakhand: {output_path}"
                )

            if common_mask.any():

                values = src.read(window=window)
                selected = values[:, common_mask]

                if not np.isfinite(selected).all():
                    raise RuntimeError(
                        "Existing output contains non-finite values: "
                        f"{output_path}"
                    )

                if (
                    np.any(selected < -1.00001)
                    or np.any(selected > 1.00001)
                ):
                    raise RuntimeError(
                        "Existing output contains index values outside "
                        f"[-1, 1]: {output_path}"
                    )

                valid_pixels += int(common_mask.sum())

        if valid_pixels == 0:
            raise RuntimeError(
                "Existing output has no valid pixels: "
                f"{output_path}"
            )

        return valid_pixels


# =========================================================
# READ PRODUCT CALIBRATION
# =========================================================

def read_calibration(item):

    response = requests.get(
        item.assets["product-metadata"].href,
        timeout=(20, 60)
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    quantification = None
    offsets = {}

    for element in root.iter():

        tag = element.tag.split("}")[-1]

        if tag == "BOA_QUANTIFICATION_VALUE":
            quantification = float(element.text)

        elif tag == "BOA_ADD_OFFSET":

            band_id = int(element.attrib["band_id"])
            offsets[band_id] = float(element.text)

    if (
        quantification is None
        or not np.isfinite(quantification)
        or quantification <= 0
    ):
        raise RuntimeError(
            "Invalid BOA quantification value."
        )

    for band in BANDS:

        band_id = BAND_IDS[band]

        if band_id not in offsets:
            raise RuntimeError(
                f"Missing BOA offset: {band}"
            )

        if not np.isfinite(offsets[band_id]):
            raise RuntimeError(
                f"Invalid BOA offset: {band}"
            )

    return quantification, offsets


# =========================================================
# PROCESS ONE SCENE USING SMALL WINDOWS
# =========================================================

def process_scene(scene, item):

    started = time.time()

    scene_id = scene["scene_id"]
    month = scene["month"]
    tile = scene["tile"]

    print("\n" + "=" * 65, flush=True)
    print(f"PROCESSING {month} | {tile}", flush=True)
    print("Scene:", scene_id, flush=True)

    print(
        "Catalogue cloud cover:",
        scene["cloud_cover_percent"],
        "%",
        flush=True
    )

    item = planetary_computer.sign(item)

    # -----------------------------------------------------
    # SCENE-SPECIFIC CALIBRATION
    # -----------------------------------------------------

    print("Reading calibration metadata...", flush=True)

    quantification, offsets = read_calibration(item)

    print(
        "BOA quantification:",
        quantification,
        "| offsets:",
        {
            band: offsets[BAND_IDS[band]]
            for band in BANDS
        },
        flush=True
    )

    # -----------------------------------------------------
    # OPEN REFERENCE GRID
    # -----------------------------------------------------

    output_path = OUTPUT_DIR / (
        f"S2_{month}_{tile}_indices_20m_validated.tif"
    )

    temporary_path = OUTPUT_DIR / (
        f"S2_{month}_{tile}_indices_20m_partial.tif"
    )

    # Last safety check immediately before any processing.
    enforce_output_identity(output_path, scene_id)

    try:

        with rasterio.open(item.assets["B11"].href) as b11:

            reference_crs = b11.crs
            reference_transform = b11.transform
            reference_width = b11.width
            reference_height = b11.height

            if reference_crs is None:
                raise RuntimeError("B11 has no CRS.")

            with rasterio.open(item.assets["B12"].href) as b12, \
                 rasterio.open(item.assets["SCL"].href) as scl:

                for name, src in [
                    ("B12", b12),
                    ("SCL", scl),
                ]:

                    if (
                        src.crs != reference_crs
                        or src.transform != reference_transform
                        or src.width != reference_width
                        or src.height != reference_height
                    ):
                        raise RuntimeError(
                            f"{name} does not match B11 reference grid."
                        )

                # -----------------------------------------
                # PROJECT STATE BOUNDARY
                # -----------------------------------------

                transformer = Transformer.from_crs(
                    "EPSG:4326",
                    reference_crs,
                    always_xy=True
                )

                boundary_projected = shapely.transform(
                    boundary,
                    transformer.transform,
                    interleaved=False
                )

                tile_geometry = boundary_projected.intersection(
                    box(*b11.bounds)
                )

                if tile_geometry.is_empty:
                    raise RuntimeError(
                        "Scene tile does not intersect Uttarakhand."
                    )

                full_window = geometry_window(
                    b11,
                    [mapping(tile_geometry)]
                )

                full_window = full_window.intersection(
                    Window(
                        0,
                        0,
                        reference_width,
                        reference_height
                    )
                )

                full_window = (
                    full_window
                    .round_offsets()
                    .round_lengths()
                )

                height = int(full_window.height)
                width = int(full_window.width)

                if width <= 0 or height <= 0:
                    raise RuntimeError(
                        "Invalid clipped dimensions."
                    )

                output_transform = window_transform(
                    full_window,
                    reference_transform
                )

                print(
                    "Clipped dimensions:",
                    width,
                    "x",
                    height,
                    flush=True
                )

                total_blocks_x = (
                    width + BLOCK_SIZE - 1
                ) // BLOCK_SIZE

                total_blocks_y = (
                    height + BLOCK_SIZE - 1
                ) // BLOCK_SIZE

                total_blocks = total_blocks_x * total_blocks_y

                print(
                    "Processing windows:",
                    total_blocks,
                    f"({BLOCK_SIZE} x {BLOCK_SIZE} maximum)",
                    flush=True
                )

                # -----------------------------------------
                # OUTPUT PROFILE
                # -----------------------------------------

                profile = {
                    "driver": "GTiff",
                    "height": height,
                    "width": width,
                    "count": 3,
                    "dtype": "float32",
                    "crs": reference_crs,
                    "transform": output_transform,
                    "nodata": OUTPUT_NODATA,
                    "compress": "deflate",
                    "predictor": 3,
                    "tiled": True,
                    "blockxsize": BLOCK_SIZE,
                    "blockysize": BLOCK_SIZE,
                    "BIGTIFF": "IF_SAFER",
                }

                # -----------------------------------------
                # OPEN AND ALIGN HIGH-RESOLUTION BANDS
                # -----------------------------------------

                with rasterio.open(item.assets["B04"].href) as b04, \
                     rasterio.open(item.assets["B08"].href) as b08:

                    with WarpedVRT(
                        b04,
                        crs=reference_crs,
                        transform=reference_transform,
                        width=reference_width,
                        height=reference_height,
                        resampling=Resampling.average,
                        src_nodata=0,
                        nodata=0
                    ) as vrt04, WarpedVRT(
                        b08,
                        crs=reference_crs,
                        transform=reference_transform,
                        width=reference_width,
                        height=reference_height,
                        resampling=Resampling.average,
                        src_nodata=0,
                        nodata=0
                    ) as vrt08:

                        # ---------------------------------
                        # WINDOWED OUTPUT
                        # ---------------------------------

                        valid_count = 0

                        index_stats = {
                            name: {
                                "min": float("inf"),
                                "max": float("-inf"),
                                "sum": 0.0,
                            }
                            for name in ["NDVI", "NDMI", "NBR"]
                        }

                        processed_blocks = 0

                        with rasterio.open(
                            temporary_path,
                            "w",
                            **profile
                        ) as dst:

                            dst.set_band_description(1, "NDVI")
                            dst.set_band_description(2, "NDMI")
                            dst.set_band_description(3, "NBR")

                            # ---------------------------------
                            # BLOCK-WISE PROCESSING
                            # ---------------------------------

                            for row_offset in range(
                                0,
                                height,
                                BLOCK_SIZE
                            ):

                                for col_offset in range(
                                    0,
                                    width,
                                    BLOCK_SIZE
                                ):

                                    block_height = min(
                                        BLOCK_SIZE,
                                        height - row_offset
                                    )

                                    block_width = min(
                                        BLOCK_SIZE,
                                        width - col_offset
                                    )

                                    relative_window = Window(
                                        col_offset,
                                        row_offset,
                                        block_width,
                                        block_height
                                    )

                                    source_window = Window(
                                        full_window.col_off + col_offset,
                                        full_window.row_off + row_offset,
                                        block_width,
                                        block_height
                                    )

                                    block_transform = window_transform(
                                        source_window,
                                        reference_transform
                                    )

                                    inside_boundary = geometry_mask(
                                        [mapping(tile_geometry)],
                                        out_shape=(
                                            block_height,
                                            block_width
                                        ),
                                        transform=block_transform,
                                        invert=True
                                    )

                                    if not inside_boundary.any():

                                        nodata_block = np.full(
                                            (
                                                block_height,
                                                block_width
                                            ),
                                            OUTPUT_NODATA,
                                            dtype=np.float32,
                                        )

                                        for band_number in (1, 2, 3):
                                            dst.write(
                                                nodata_block,
                                                band_number,
                                                window=relative_window,
                                            )

                                        processed_blocks += 1
                                        continue

                                    # Read only this small window.
                                    raw04 = vrt04.read(
                                        1,
                                        window=source_window
                                    )

                                    raw08 = vrt08.read(
                                        1,
                                        window=source_window
                                    )

                                    raw11 = b11.read(
                                        1,
                                        window=source_window
                                    )

                                    raw12 = b12.read(
                                        1,
                                        window=source_window
                                    )

                                    scl_data = scl.read(
                                        1,
                                        window=source_window
                                    )

                                    valid04 = (
                                        vrt04.read_masks(
                                            1,
                                            window=source_window
                                        ) > 0
                                    )

                                    valid08 = (
                                        vrt08.read_masks(
                                            1,
                                            window=source_window
                                        ) > 0
                                    )

                                    valid11 = (
                                        b11.read_masks(
                                            1,
                                            window=source_window
                                        ) > 0
                                    )

                                    valid12 = (
                                        b12.read_masks(
                                            1,
                                            window=source_window
                                        ) > 0
                                    )

                                    # ---------------------------------
                                    # SOURCE-DATA QUALITY MASK
                                    # ---------------------------------

                                    valid_spectral = (
                                        valid04
                                        & valid08
                                        & valid11
                                        & valid12
                                        & (raw04 > 0)
                                        & (raw08 > 0)
                                        & (raw11 > 0)
                                        & (raw12 > 0)
                                    )

                                    valid_scl = ~np.isin(
                                        scl_data,
                                        INVALID_SCL
                                    )

                                    initial_valid = (
                                        inside_boundary
                                        & valid_spectral
                                        & valid_scl
                                    )

                                    # ---------------------------------
                                    # CALIBRATE REFLECTANCE
                                    # ---------------------------------

                                    red = (
                                        raw04.astype(np.float32)
                                        + offsets[BAND_IDS["B04"]]
                                    ) / quantification

                                    nir = (
                                        raw08.astype(np.float32)
                                        + offsets[BAND_IDS["B08"]]
                                    ) / quantification

                                    swir16 = (
                                        raw11.astype(np.float32)
                                        + offsets[BAND_IDS["B11"]]
                                    ) / quantification

                                    swir22 = (
                                        raw12.astype(np.float32)
                                        + offsets[BAND_IDS["B12"]]
                                    ) / quantification

                                    finite_reflectance = (
                                        np.isfinite(red)
                                        & np.isfinite(nir)
                                        & np.isfinite(swir16)
                                        & np.isfinite(swir22)
                                    )

                                    positive_reflectance = (
                                        (red > 0)
                                        & (nir > 0)
                                        & (swir16 > 0)
                                        & (swir22 > 0)
                                    )

                                    common_valid = (
                                        initial_valid
                                        & finite_reflectance
                                        & positive_reflectance
                                    )

                                    denominator_ndvi = nir + red
                                    denominator_ndmi = nir + swir16
                                    denominator_nbr = nir + swir22

                                    denominator_valid = (
                                        (
                                            denominator_ndvi
                                            > DENOMINATOR_EPSILON
                                        )
                                        & (
                                            denominator_ndmi
                                            > DENOMINATOR_EPSILON
                                        )
                                        & (
                                            denominator_nbr
                                            > DENOMINATOR_EPSILON
                                        )
                                    )

                                    common_valid &= denominator_valid

                                    # ---------------------------------
                                    # CALCULATE INDICES
                                    # ---------------------------------

                                    ndvi = np.full(
                                        (
                                            block_height,
                                            block_width
                                        ),
                                        OUTPUT_NODATA,
                                        dtype=np.float32
                                    )

                                    ndmi = np.full_like(
                                        ndvi,
                                        OUTPUT_NODATA
                                    )

                                    nbr = np.full_like(
                                        ndvi,
                                        OUTPUT_NODATA
                                    )

                                    if common_valid.any():

                                        ndvi[common_valid] = (
                                            (
                                                nir[common_valid]
                                                - red[common_valid]
                                            )
                                            / denominator_ndvi[common_valid]
                                        )

                                        ndmi[common_valid] = (
                                            (
                                                nir[common_valid]
                                                - swir16[common_valid]
                                            )
                                            / denominator_ndmi[common_valid]
                                        )

                                        nbr[common_valid] = (
                                            (
                                                nir[common_valid]
                                                - swir22[common_valid]
                                            )
                                            / denominator_nbr[common_valid]
                                        )

                                        valid_count += int(
                                            common_valid.sum()
                                        )

                                        for name, array in [
                                            ("NDVI", ndvi),
                                            ("NDMI", ndmi),
                                            ("NBR", nbr),
                                        ]:

                                            values = array[common_valid]

                                            if not np.isfinite(values).all():
                                                raise RuntimeError(
                                                    f"{name} has non-finite values."
                                                )

                                            minimum = float(values.min())
                                            maximum = float(values.max())

                                            if (
                                                minimum < -1.00001
                                                or maximum > 1.00001
                                            ):
                                                raise RuntimeError(
                                                    f"{name} outside [-1, +1]."
                                                )

                                            stats = index_stats[name]

                                            stats["min"] = min(
                                                stats["min"],
                                                minimum
                                            )

                                            stats["max"] = max(
                                                stats["max"],
                                                maximum
                                            )

                                            stats["sum"] += float(
                                                values.sum(
                                                    dtype=np.float64
                                                )
                                            )

                                    # Write this block directly.
                                    dst.write(
                                        ndvi,
                                        1,
                                        window=relative_window
                                    )

                                    dst.write(
                                        ndmi,
                                        2,
                                        window=relative_window
                                    )

                                    dst.write(
                                        nbr,
                                        3,
                                        window=relative_window
                                    )

                                    processed_blocks += 1

                                    print(
                                        f"\r  Windows: "
                                        f"{processed_blocks}/{total_blocks}"
                                        f" | Valid pixels: {valid_count:,}",
                                        end="",
                                        flush=True
                                    )

                            print("", flush=True)

                            if valid_count == 0:
                                raise RuntimeError(
                                    "No valid pixels in this scene."
                                )

                            # ---------------------------------
                            # FINAL SCENE METADATA
                            # ---------------------------------

                            dst.update_tags(
                                scene_id=scene_id,
                                tile=tile,
                                month=month,
                                acquisition_datetime=str(
                                    item.properties.get("datetime")
                                ),
                                processing_baseline=str(
                                    item.properties.get(
                                        "s2:processing_baseline"
                                    )
                                ),
                                boa_quantification=str(
                                    quantification
                                ),
                                boa_offsets=json.dumps({
                                    band: offsets[BAND_IDS[band]]
                                    for band in BANDS
                                }),
                                resolution_m="20",
                                scl_invalid_classes=",".join(
                                    map(str, INVALID_SCL)
                                ),
                                reflectance_mask=(
                                    "All four calibrated reflectances "
                                    "finite and > 0"
                                ),
                                denominator_epsilon=str(
                                    DENOMINATOR_EPSILON
                                ),
                                common_valid_pixel_mask="true",
                                forest_mask_applied="false",
                                calibration=(
                                    "(DN + BOA_ADD_OFFSET) / "
                                    "BOA_QUANTIFICATION_VALUE"
                                ),
                                processing_method=(
                                    "512x512 windowed processing"
                                ),
                                valid_pixel_count=str(valid_count),
                            )

        # ---------------------------------------------
        # PROMOTE COMPLETE OUTPUT
        # ---------------------------------------------

        # Recheck identity immediately before promotion.
        # The final file is never intentionally replaced if
        # it belongs to another scene.
        enforce_output_identity(output_path, scene_id)

        temporary_path.replace(output_path)

        elapsed = time.time() - started

        print("\nINDEX VALIDATION SUMMARY", flush=True)

        for name, stats in index_stats.items():

            mean = stats["sum"] / valid_count

            print(
                f"{name}: "
                f"min={stats['min']:.6f}, "
                f"max={stats['max']:.6f}, "
                f"mean={mean:.6f}",
                flush=True
            )

        print("Saved:", output_path, flush=True)
        print("Valid pixels:", f"{valid_count:,}", flush=True)
        print("Processing time:", f"{elapsed:.1f} seconds", flush=True)

        return valid_count, output_path, elapsed

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


# =========================================================
# LOAD AND VALIDATE SCENE SELECTION
# =========================================================

def load_scene_selection():

    print("\nLoading selected scenes...", flush=True)

    with open(
        SELECTION_FILE,
        "r",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)
        scenes = list(reader)

        fieldnames = set(reader.fieldnames or [])

    required_columns = {
        "tile",
        "month",
        "scene_id",
        "datetime",
        "cloud_cover_percent",
    }

    if not scenes:
        raise RuntimeError(
            "Scene selection CSV is empty."
        )

    if not required_columns.issubset(fieldnames):
        raise RuntimeError(
            "Scene CSV is missing required columns."
        )

    seen_pairs = set()
    seen_ids = set()

    for scene in scenes:

        for field in required_columns:

            if not str(scene.get(field, "")).strip():
                raise RuntimeError(
                    "Scene selection contains an empty "
                    f"{field} value."
                )

        scene["tile"] = scene["tile"].strip()
        scene["month"] = scene["month"].strip()
        scene["scene_id"] = scene["scene_id"].strip()
        scene["datetime"] = scene["datetime"].strip()
        scene["cloud_cover_percent"] = (
            scene["cloud_cover_percent"].strip()
        )

        pair = (
            scene["tile"],
            scene["month"]
        )

        if pair in seen_pairs:
            raise RuntimeError(
                f"Duplicate tile-month pair: {pair}"
            )

        if scene["scene_id"] in seen_ids:
            raise RuntimeError(
                f"Duplicate scene ID: {scene['scene_id']}"
            )

        seen_pairs.add(pair)
        seen_ids.add(scene["scene_id"])

        try:
            cloud = float(scene["cloud_cover_percent"])
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid cloud cover for {scene['scene_id']}"
            ) from exc

        if not np.isfinite(cloud) or not 0 <= cloud <= 100:
            raise RuntimeError(
                "Cloud cover outside [0, 100] for "
                f"{scene['scene_id']}"
            )

    print(
        "Selected scenes:",
        len(scenes),
        flush=True
    )

    print(
        "Distinct tile/month combinations:",
        len(seen_pairs),
        flush=True
    )

    print(
        "Distinct tiles:",
        len({scene["tile"] for scene in scenes}),
        flush=True
    )

    print(
        "Months:",
        ", ".join(sorted({scene["month"] for scene in scenes})),
        flush=True
    )

    return scenes


# =========================================================
# LOAD BOUNDARY
# =========================================================

def load_boundary():

    print("\nLoading Uttarakhand boundary...", flush=True)

    with open(
        BOUNDARY_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        boundary_data = json.load(file)

    geometry_list = [
        shape(feature["geometry"])
        for feature in boundary_data["features"]
    ]

    if not geometry_list:
        raise RuntimeError(
            "Boundary GeoJSON contains no geometries."
        )

    result = unary_union(geometry_list).buffer(0)

    if result.is_empty or not result.is_valid:
        raise RuntimeError(
            "Boundary geometry is empty or invalid."
        )

    print("Boundary loaded.", flush=True)

    return result


# =========================================================
# MAIN
# =========================================================

def main():

    global boundary

    print("=" * 70, flush=True)
    print(
        "VANDRISHTI AI - INCREMENTAL WINDOWED SENTINEL-2 PROCESSING",
        flush=True
    )
    print("=" * 70, flush=True)

    # ---------------------------------------------
    # LOAD BOUNDARY
    # ---------------------------------------------

    boundary = load_boundary()

    # ---------------------------------------------
    # RESTORE MANIFEST
    # ---------------------------------------------

    print("\nRestoring previous manifest...", flush=True)

    load_manifest()

    # ---------------------------------------------
    # LOAD SCENE SELECTION
    # ---------------------------------------------

    scenes = load_scene_selection()

    # ---------------------------------------------
    # PROTECT EXISTING TILE/MONTH ASSIGNMENTS
    # ---------------------------------------------

    validate_manifest_tile_months(scenes)

    selected_scene_ids = {
        scene["scene_id"]
        for scene in scenes
    }

    print(
        "Previously recorded selected scenes:",
        sum(
            1
            for scene_id in selected_scene_ids
            if scene_id in manifest_records
        ),
        flush=True
    )

    # ---------------------------------------------
    # CHECK OUTPUT PATH CONFLICTS
    # ---------------------------------------------

    for scene in scenes:

        output_path = OUTPUT_DIR / (
            f"S2_{scene['month']}_{scene['tile']}"
            "_indices_20m_validated.tif"
        )

        enforce_output_identity(
            output_path,
            scene["scene_id"]
        )

    # ---------------------------------------------
    # CONNECT TO STAC
    # ---------------------------------------------

    print(
        "\nConnecting to Planetary Computer...",
        flush=True
    )

    catalog = pystac_client.Client.open(CATALOG_URL)

    scene_ids = [
        scene["scene_id"]
        for scene in scenes
    ]

    print("Retrieving STAC items...", flush=True)

    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            ids=scene_ids,
        ).items()
    )

    items_by_id = {
        item.id: item
        for item in items
    }

    print(
        "STAC items returned:",
        len(items_by_id),
        flush=True
    )

    # ---------------------------------------------
    # RASTERIO REMOTE I/O SETTINGS
    # ---------------------------------------------

    successful = 0
    skipped = 0
    failed = 0

    batch_started = time.time()

    with rasterio.Env(
        GDAL_CACHEMAX=256,
        GDAL_NUM_THREADS="2",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_CONNECTTIMEOUT="20",
        GDAL_HTTP_MULTIRANGE="YES",
        CPL_VSIL_CURL_CACHE_SIZE="20000000",
    ):

        for number, scene in enumerate(scenes, start=1):

            scene_id = scene["scene_id"]
            month = scene["month"]
            tile = scene["tile"]

            output_path = OUTPUT_DIR / (
                f"S2_{month}_{tile}_indices_20m_validated.tif"
            )

            print("\n\n", flush=True)
            print("#" * 70, flush=True)

            print(
                f"SCENE {number} OF {len(scenes)}",
                flush=True
            )

            print("#" * 70, flush=True)

            record = make_record(scene)
            scene_started = time.time()

            try:

                # -------------------------------------
                # VALIDATE EXISTING OUTPUT
                # -------------------------------------

                # An existing output with an unknown or different
                # scene ID must never be automatically overwritten.
                enforce_output_identity(
                    output_path,
                    scene_id
                )

                try:

                    existing_count = check_existing_output(
                        output_path,
                        scene_id
                    )

                except Exception as validation_error:

                    print(
                        "Existing output failed independent validation; "
                        "it will be regenerated only if its scene identity "
                        "matches:",
                        str(validation_error),
                        flush=True
                    )

                    existing_count = None

                if existing_count is not None:

                    print(
                        "Validated output exists. Skipping.",
                        flush=True
                    )

                    previous_status = record.get("status", "")

                    if previous_status in PRESERVED_STATUSES:
                        record["status"] = previous_status
                    elif previous_status == "FAILED":
                        record["status"] = "RECOVERED_VALIDATED"
                    else:
                        record["status"] = "SKIPPED_EXISTING"

                    record["valid_pixels"] = existing_count
                    record["output_file"] = str(
                        output_path.resolve()
                    )
                    record["error"] = ""

                    skipped += 1

                else:

                    # ---------------------------------
                    # RETRIEVE STAC ITEM
                    # ---------------------------------

                    item = items_by_id.get(scene_id)

                    if item is None:
                        raise RuntimeError(
                            "Scene was not returned by STAC."
                        )

                    # ---------------------------------
                    # RETRY REMOTE RASTER PROCESSING
                    # ---------------------------------

                    last_error = None

                    for attempt in range(1, 4):

                        try:

                            valid_count, saved_path, elapsed = process_scene(
                                scene,
                                item
                            )

                            # Verify the promoted output independently
                            # before marking the scene successful.
                            verified_count = check_existing_output(
                                saved_path,
                                scene_id
                            )

                            if verified_count != valid_count:
                                raise RuntimeError(
                                    "Post-processing pixel count does "
                                    "not match independent validation."
                                )

                            last_error = None
                            break

                        except Exception as attempt_error:

                            last_error = attempt_error

                            print(
                                f"Attempt {attempt}/3 failed: "
                                f"{attempt_error}",
                                flush=True
                            )

                            print(
                                traceback.format_exc(),
                                flush=True
                            )

                            if attempt < 3:
                                time.sleep(10 * attempt)

                    if last_error is not None:
                        raise last_error

                    record["status"] = "SUCCESS"
                    record["valid_pixels"] = valid_count
                    record["output_file"] = str(
                        saved_path.resolve()
                    )
                    record["processing_seconds"] = round(
                        elapsed,
                        2
                    )
                    record["error"] = ""

                    successful += 1

            except Exception as exc:

                record["status"] = "FAILED"

                record["error"] = traceback.format_exc()

                record["processing_seconds"] = round(
                    time.time() - scene_started,
                    2
                )

                failed += 1

                print(
                    "\nSCENE FAILED:",
                    scene_id,
                    flush=True
                )

                print(
                    "Reason:",
                    str(exc),
                    flush=True
                )

                print(
                    traceback.format_exc(),
                    flush=True
                )

            # -------------------------------------
            # CHECKPOINT
            # -------------------------------------

            manifest_records[scene_id] = record

            save_manifest()

            print("\nBATCH PROGRESS", flush=True)

            print(
                f"Completed scene: {number}/{len(scenes)}",
                flush=True
            )

            print(
                "New successes:",
                successful,
                flush=True
            )

            print(
                "Skipped existing:",
                skipped,
                flush=True
            )

            print(
                "Failures:",
                failed,
                flush=True
            )

    # ---------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------

    total_elapsed = time.time() - batch_started

    print("\n" + "=" * 70, flush=True)
    print("SENTINEL-2 INCREMENTAL BATCH SUMMARY", flush=True)
    print("=" * 70, flush=True)

    print(
        "Selected scenes:",
        len(scenes),
        flush=True
    )

    print(
        "Newly processed:",
        successful,
        flush=True
    )

    print(
        "Skipped existing:",
        skipped,
        flush=True
    )

    print(
        "Failed:",
        failed,
        flush=True
    )

    print(
        "Total elapsed time:",
        f"{total_elapsed / 60:.1f} minutes",
        flush=True
    )

    print(
        "Manifest:",
        MANIFEST_FILE,
        flush=True
    )

    print(
        "Output directory:",
        OUTPUT_DIR,
        flush=True
    )

    print(
        "All manifest records retained:",
        len(manifest_records),
        flush=True
    )

    if failed == 0:

        print(
            "\nBATCH COMPLETED WITHOUT FAILURES.",
            flush=True
        )

    else:

        print(
            "\nBATCH FINISHED WITH FAILURES. "
            "Review the manifest.",
            flush=True
        )


if __name__ == "__main__":
    main()
