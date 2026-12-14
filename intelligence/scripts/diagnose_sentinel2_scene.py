
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import shape, mapping, box
from shapely.ops import unary_union
import requests


BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = BASE_DIR / "data/raw/uttarakhand_boundary.geojson"
SELECTION_FILE = BASE_DIR / "data/interim/sentinel2_selected_scenes.csv"

REPORT_FILE = BASE_DIR / "reports/sentinel2_43RGN_diagnostic.json"

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

SCENE_ID = (
    "S2B_MSIL2A_20261201T052159_R062_T43RGN_20261201T090052"
)

BAND_IDS = {
    "B04": 3,
    "B08": 7,
    "B11": 11,
    "B12": 12,
}

INVALID_SCL = [0, 1, 3, 7, 8, 9, 10, 11]

BLOCK_SIZE = 512
DENOMINATOR_EPSILON = 1e-6


def load_boundary():

    with open(BOUNDARY_FILE, encoding="utf-8") as f:
        data = json.load(f)

    geometries = [
        shape(feature["geometry"])
        for feature in data["features"]
    ]

    boundary = unary_union(geometries).buffer(0)

    if boundary.is_empty or not boundary.is_valid:
        raise RuntimeError("Invalid Uttarakhand boundary.")

    return boundary


def load_scene():

    with open(SELECTION_FILE, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    matches = [
        row for row in rows
        if row["scene_id"].strip() == SCENE_ID
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one selection record; found {len(matches)}."
        )

    return matches[0]


def read_calibration(item):

    response = requests.get(
        item.assets["product-metadata"].href,
        timeout=(20, 60),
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
            offsets[int(element.attrib["band_id"])] = float(element.text)

    if quantification is None or quantification <= 0:
        raise RuntimeError("Invalid BOA quantification.")

    for band, band_id in BAND_IDS.items():
        if band_id not in offsets:
            raise RuntimeError(f"Missing offset for {band}.")

    return quantification, offsets


def new_counter():
    return Counter()


def main():

    print("=" * 70)
    print("SENTINEL-2 43RGN VALIDITY DIAGNOSTIC")
    print("=" * 70)

    boundary = load_boundary()
    scene = load_scene()

    catalog = pystac_client.Client.open(CATALOG_URL)

    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            ids=[SCENE_ID],
        ).items()
    )

    if len(items) != 1:
        raise RuntimeError(
            f"Expected one STAC item; received {len(items)}."
        )

    item = planetary_computer.sign(items[0])

    quantification, offsets = read_calibration(item)

    print("Scene:", SCENE_ID)
    print("Processing baseline:", item.properties.get("s2:processing_baseline"))
    print("Quantification:", quantification)
    print(
        "Offsets:",
        {band: offsets[index] for band, index in BAND_IDS.items()}
    )

    counts = Counter()
    scl_inside = Counter()
    scl_after_spectral = Counter()

    band_stats = {
        band: {
            "minimum_raw": None,
            "maximum_raw": None,
            "positive_raw_pixels": 0,
            "positive_calibrated_pixels": 0,
        }
        for band in BAND_IDS
    }

    sample_values = {
        band: []
        for band in BAND_IDS
    }

    with rasterio.Env(
        GDAL_CACHEMAX=256,
        GDAL_NUM_THREADS="2",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_CONNECTTIMEOUT="20",
        GDAL_HTTP_MULTIRANGE="YES",
    ):

        with rasterio.open(item.assets["B11"].href) as b11, \
             rasterio.open(item.assets["B12"].href) as b12, \
             rasterio.open(item.assets["SCL"].href) as scl:

            reference_crs = b11.crs
            reference_transform = b11.transform

            transformer = Transformer.from_crs(
                "EPSG:4326",
                reference_crs,
                always_xy=True,
            )

            projected_boundary = shapely.transform(
                boundary,
                transformer.transform,
                interleaved=False,
            )

            tile_geometry = projected_boundary.intersection(
                box(*b11.bounds)
            )

            if tile_geometry.is_empty:
                raise RuntimeError("Scene does not intersect boundary.")

            full_window = geometry_window(
                b11,
                [mapping(tile_geometry)],
            )

            full_window = full_window.intersection(
                Window(0, 0, b11.width, b11.height)
            ).round_offsets().round_lengths()

            print(
                "Clipped dimensions:",
                int(full_window.width),
                "x",
                int(full_window.height),
            )

            with rasterio.open(item.assets["B04"].href) as b04, \
                 rasterio.open(item.assets["B08"].href) as b08:

                with WarpedVRT(
                    b04,
                    crs=reference_crs,
                    transform=reference_transform,
                    width=b11.width,
                    height=b11.height,
                    resampling=Resampling.average,
                    src_nodata=0,
                    nodata=0,
                ) as vrt04, WarpedVRT(
                    b08,
                    crs=reference_crs,
                    transform=reference_transform,
                    width=b11.width,
                    height=b11.height,
                    resampling=Resampling.average,
                    src_nodata=0,
                    nodata=0,
                ) as vrt08:

                    height = int(full_window.height)
                    width = int(full_window.width)

                    for row_offset in range(0, height, BLOCK_SIZE):

                        for col_offset in range(0, width, BLOCK_SIZE):

                            block_height = min(
                                BLOCK_SIZE,
                                height - row_offset,
                            )

                            block_width = min(
                                BLOCK_SIZE,
                                width - col_offset,
                            )

                            source_window = Window(
                                full_window.col_off + col_offset,
                                full_window.row_off + row_offset,
                                block_width,
                                block_height,
                            )

                            transform = rasterio.windows.transform(
                                source_window,
                                reference_transform,
                            )

                            inside = geometry_mask(
                                [mapping(tile_geometry)],
                                out_shape=(block_height, block_width),
                                transform=transform,
                                invert=True,
                            )

                            if not inside.any():
                                continue

                            counts["inside_boundary"] += int(inside.sum())

                            arrays = {
                                "B04": vrt04.read(1, window=source_window),
                                "B08": vrt08.read(1, window=source_window),
                                "B11": b11.read(1, window=source_window),
                                "B12": b12.read(1, window=source_window),
                            }

                            masks = {
                                "B04": vrt04.read_masks(1, window=source_window) > 0,
                                "B08": vrt08.read_masks(1, window=source_window) > 0,
                                "B11": b11.read_masks(1, window=source_window) > 0,
                                "B12": b12.read_masks(1, window=source_window) > 0,
                            }

                            scl_data = scl.read(1, window=source_window)

                            for value in np.unique(scl_data[inside]):
                                scl_inside[int(value)] += int(
                                    np.sum(inside & (scl_data == value))
                                )

                            all_masks = np.logical_and.reduce(
                                [masks[band] for band in BAND_IDS]
                            )

                            all_raw_positive = np.logical_and.reduce(
                                [arrays[band] > 0 for band in BAND_IDS]
                            )

                            spectral_valid = (
                                inside & all_masks & all_raw_positive
                            )

                            counts["all_band_masks_and_raw_positive"] += int(
                                spectral_valid.sum()
                            )

                            for band in BAND_IDS:

                                raw = arrays[band]
                                selected = raw[inside]

                                if selected.size:

                                    minimum = int(selected.min())
                                    maximum = int(selected.max())

                                    old_min = band_stats[band]["minimum_raw"]
                                    old_max = band_stats[band]["maximum_raw"]

                                    band_stats[band]["minimum_raw"] = (
                                        minimum if old_min is None
                                        else min(old_min, minimum)
                                    )

                                    band_stats[band]["maximum_raw"] = (
                                        maximum if old_max is None
                                        else max(old_max, maximum)
                                    )

                                band_stats[band]["positive_raw_pixels"] += int(
                                    np.sum(inside & (raw > 0))
                                )

                            for value in np.unique(scl_data[spectral_valid]):
                                scl_after_spectral[int(value)] += int(
                                    np.sum(spectral_valid & (scl_data == value))
                                )

                            scl_valid = ~np.isin(scl_data, INVALID_SCL)

                            before_scl = spectral_valid & scl_valid

                            counts["after_scl_filter"] += int(before_scl.sum())

                            calibrated = {}

                            for band in BAND_IDS:

                                calibrated[band] = (
                                    arrays[band].astype(np.float32)
                                    + offsets[BAND_IDS[band]]
                                ) / quantification

                                band_stats[band][
                                    "positive_calibrated_pixels"
                                ] += int(
                                    np.sum(
                                        inside & (calibrated[band] > 0)
                                    )
                                )

                            finite = np.logical_and.reduce([
                                np.isfinite(calibrated[band])
                                for band in BAND_IDS
                            ])

                            positive = np.logical_and.reduce([
                                calibrated[band] > 0
                                for band in BAND_IDS
                            ])

                            after_reflectance = (
                                before_scl & finite & positive
                            )

                            counts["after_positive_calibrated_reflectance"] += int(
                                after_reflectance.sum()
                            )

                            red = calibrated["B04"]
                            nir = calibrated["B08"]
                            swir16 = calibrated["B11"]
                            swir22 = calibrated["B12"]

                            denominator_valid = (
                                ((nir + red) > DENOMINATOR_EPSILON)
                                & ((nir + swir16) > DENOMINATOR_EPSILON)
                                & ((nir + swir22) > DENOMINATOR_EPSILON)
                            )

                            final = after_reflectance & denominator_valid

                            counts["after_denominator_filter"] += int(
                                final.sum()
                            )

    result = {
        "scene_id": SCENE_ID,
        "tile": scene["tile"],
        "month": scene["month"],
        "processing_baseline": item.properties.get("s2:processing_baseline"),
        "quantification": quantification,
        "offsets": {
            band: offsets[index]
            for band, index in BAND_IDS.items()
        },
        "pixel_counts": dict(counts),
        "scl_histogram_inside_boundary": dict(scl_inside),
        "scl_histogram_after_spectral_filter": dict(scl_after_spectral),
        "band_statistics": band_stats,
        "invalid_scl_classes": INVALID_SCL,
        "diagnostic_only": True,
        "production_outputs_modified": False,
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nDIAGNOSTIC RESULTS")
    print(json.dumps(result, indent=2))
    print("\nSaved report:", REPORT_FILE)


if __name__ == "__main__":
    main()
