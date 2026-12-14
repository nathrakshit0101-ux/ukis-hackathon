
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import requests
import pystac_client
import planetary_computer
import rasterio

from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform

from pyproj import Transformer
from shapely.geometry import shape, mapping, box
from shapely.ops import transform, unary_union


# ---------------------------------------------------------
# CONFIGURATION: ONE-SCENE VALIDATION PILOT
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

BOUNDARY_FILE = BASE_DIR / "data/raw/uttarakhand_boundary.geojson"

OUTPUT_DIR = BASE_DIR / "data/processed/sentinel2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENE_ID = (
    "S2A_MSIL2A_20261022T053241_"
    "R105_T43RGN_20261022T102211"
)

MONTH = "2026-10"
TILE = "43RGN"

BANDS = ["B04", "B08", "B11", "B12"]

# Exclude cloud, shadow, unclassified and snow classes.
# SCL class 2 (dark area) is retained for this pilot.
INVALID_SCL = [0, 1, 3, 7, 8, 9, 10, 11]

OUTPUT_NODATA = -9999.0
DENOMINATOR_EPSILON = 1e-6


# ---------------------------------------------------------
# LOAD UTTARAKHAND BOUNDARY
# ---------------------------------------------------------

print("Loading Uttarakhand boundary...")

with open(BOUNDARY_FILE, "r", encoding="utf-8") as file:
    boundary_data = json.load(file)

boundary = unary_union([
    shape(feature["geometry"])
    for feature in boundary_data["features"]
])

boundary = boundary.buffer(0)

if boundary.is_empty:
    raise RuntimeError("Boundary geometry is empty.")


# ---------------------------------------------------------
# CONNECT TO PLANETARY COMPUTER
# ---------------------------------------------------------

print("Connecting to Planetary Computer...")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

items = list(catalog.search(
    collections=["sentinel-2-l2a"],
    ids=[SCENE_ID]
).items())

if not items:
    raise RuntimeError(f"Scene not found: {SCENE_ID}")

item = planetary_computer.sign(items[0])

print("Scene:", SCENE_ID)
print("Acquisition:", item.properties.get("datetime"))
print(
    "Processing baseline:",
    item.properties.get("s2:processing_baseline")
)


# ---------------------------------------------------------
# READ CALIBRATION FROM PRODUCT XML
# ---------------------------------------------------------

print("\nReading product calibration metadata...")

metadata_response = requests.get(
    item.assets["product-metadata"].href,
    timeout=60
)
metadata_response.raise_for_status()

root = ET.fromstring(metadata_response.content)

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
    raise RuntimeError("Invalid or missing BOA quantification value.")

# Sentinel-2 product band IDs:
# B04 = 3, B08 = 7, B11 = 11, B12 = 12
BAND_IDS = {
    "B04": 3,
    "B08": 7,
    "B11": 11,
    "B12": 12
}

for band in BANDS:
    band_id = BAND_IDS[band]

    if band_id not in offsets:
        raise RuntimeError(f"Missing calibration offset for {band}.")

    if not np.isfinite(offsets[band_id]):
        raise RuntimeError(f"Invalid calibration offset for {band}.")

print("BOA quantification:", quantification)
print("Band offsets:", {
    band: offsets[BAND_IDS[band]]
    for band in BANDS
})


# ---------------------------------------------------------
# OPEN REFERENCE GRID AND ALIGN OTHER BANDS
# ---------------------------------------------------------

print("\nOpening reference band B11...")

with rasterio.open(item.assets["B11"].href) as b11:

    reference_crs = b11.crs
    reference_transform = b11.transform
    reference_width = b11.width
    reference_height = b11.height

    print("Reference CRS:", reference_crs)
    print("Reference resolution:", b11.res)
    print(
        "Reference dimensions:",
        reference_width, "x", reference_height
    )

    with rasterio.open(item.assets["B12"].href) as b12, \
         rasterio.open(item.assets["SCL"].href) as scl:

        for name, src in [("B12", b12), ("SCL", scl)]:
            if (
                src.crs != reference_crs
                or src.transform != reference_transform
                or src.width != reference_width
                or src.height != reference_height
            ):
                raise RuntimeError(
                    f"{name} does not match the B11 reference grid."
                )

        print("B11, B12 and SCL grids match.")

        # Transform the state boundary into the tile CRS.
        transformer = Transformer.from_crs(
            "EPSG:4326",
            reference_crs,
            always_xy=True
        )

        boundary_projected = transform(
            transformer.transform,
            boundary
        )

        tile_geometry = boundary_projected.intersection(
            box(*b11.bounds)
        )

        if tile_geometry.is_empty:
            raise RuntimeError(
                "This tile does not intersect Uttarakhand."
            )

        window = geometry_window(
            b11,
            [mapping(tile_geometry)]
        )

        window = window.intersection(
            Window(0, 0, reference_width, reference_height)
        )

        window = window.round_offsets().round_lengths()

        print("\nProcessing clipped window:", window)

        output_transform = window_transform(
            window,
            reference_transform
        )

        height = int(window.height)
        width = int(window.width)

        inside_boundary = geometry_mask(
            [mapping(tile_geometry)],
            out_shape=(height, width),
            transform=output_transform,
            invert=True
        )

        print("Clipped array dimensions:", width, "x", height)

        # -------------------------------------------------
        # ALIGN B04 AND B08 TO THE B11 20 M GRID
        # -------------------------------------------------

        print("\nAligning B04 and B08 to 20 m...")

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

                print("Reading clipped spectral bands...")

                raw04 = vrt04.read(1, window=window)
                raw08 = vrt08.read(1, window=window)

                valid04 = vrt04.read_masks(
                    1, window=window
                ) > 0

                valid08 = vrt08.read_masks(
                    1, window=window
                ) > 0

        raw11 = b11.read(1, window=window)
        raw12 = b12.read(1, window=window)
        scl_data = scl.read(1, window=window)

        valid11 = b11.read_masks(1, window=window) > 0
        valid12 = b12.read_masks(1, window=window) > 0

        # -------------------------------------------------
        # INITIAL SOURCE-DATA QUALITY MASK
        # -------------------------------------------------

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

        valid_scl = ~np.isin(scl_data, INVALID_SCL)

        initial_valid_pixels = (
            inside_boundary
            & valid_spectral
            & valid_scl
        )

        if not initial_valid_pixels.any():
            raise RuntimeError(
                "No pixels remain after the initial quality mask."
            )

        # -------------------------------------------------
        # APPLY BOA REFLECTANCE CALIBRATION
        # -------------------------------------------------

        def calibrated_reflectance(raw, band):
            offset = offsets[BAND_IDS[band]]

            return (
                raw.astype(np.float32) + offset
            ) / quantification

        red = calibrated_reflectance(raw04, "B04")
        nir = calibrated_reflectance(raw08, "B08")
        swir16 = calibrated_reflectance(raw11, "B11")
        swir22 = calibrated_reflectance(raw12, "B12")

        # -------------------------------------------------
        # REFLECTANCE VALIDITY CHECKS
        # -------------------------------------------------

        # For this index product, require all four calibrated
        # reflectances to be finite and strictly positive.
        #
        # Negative BOA reflectances are not clamped to zero:
        # those pixels are excluded from the index calculation.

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

        reflectance_valid = (
            finite_reflectance
            & positive_reflectance
        )

        # All indices will use the same final pixel mask.
        common_valid = (
            initial_valid_pixels
            & reflectance_valid
        )

        # Each normalized-difference denominator must also
        # be safely above the numerical epsilon.
        denominator_ndvi = nir + red
        denominator_ndmi = nir + swir16
        denominator_nbr = nir + swir22

        denominator_valid = (
            (denominator_ndvi > DENOMINATOR_EPSILON)
            & (denominator_ndmi > DENOMINATOR_EPSILON)
            & (denominator_nbr > DENOMINATOR_EPSILON)
        )

        common_valid &= denominator_valid

        if not common_valid.any():
            raise RuntimeError(
                "No valid pixels remain after reflectance checks."
            )

        print("\nREFLECTANCE QUALITY CHECK")
        print(
            "Pixels inside boundary:",
            int(inside_boundary.sum())
        )
        print(
            "Initial valid pixels:",
            int(initial_valid_pixels.sum())
        )
        print(
            "Pixels with finite reflectance:",
            int(
                (
                    initial_valid_pixels
                    & finite_reflectance
                ).sum()
            )
        )
        print(
            "Pixels with all positive reflectance:",
            int(
                (
                    initial_valid_pixels
                    & finite_reflectance
                    & positive_reflectance
                ).sum()
            )
        )
        print(
            "Final common valid pixels:",
            int(common_valid.sum())
        )
        print(
            "Pixels excluded by reflectance checks:",
            int(
                (
                    initial_valid_pixels
                    & ~common_valid
                ).sum()
            )
        )

        # -------------------------------------------------
        # CALCULATE SPECTRAL INDICES
        # -------------------------------------------------

        def normalized_difference(a, b):
            denominator = a + b

            result = np.full(
                a.shape,
                OUTPUT_NODATA,
                dtype=np.float32
            )

            result[common_valid] = (
                (a[common_valid] - b[common_valid])
                / denominator[common_valid]
            )

            return result

        ndvi = normalized_difference(nir, red)
        ndmi = normalized_difference(nir, swir16)
        nbr = normalized_difference(nir, swir22)

        indices = [ndvi, ndmi, nbr]
        names = ["NDVI", "NDMI", "NBR"]

        # -------------------------------------------------
        # VALIDATE INDEX RANGES
        # -------------------------------------------------

        print("\nVALIDATED INDEX STATISTICS")

        for name, array in zip(names, indices):
            values = array[common_valid]

            if not np.isfinite(values).all():
                raise RuntimeError(
                    f"{name} contains non-finite valid values."
                )

            minimum = float(values.min())
            maximum = float(values.max())

            print(
                name,
                "| valid:", len(values),
                "| min:", round(minimum, 6),
                "| max:", round(maximum, 6),
                "| mean:", round(float(values.mean()), 6)
            )

            # With strictly positive inputs, normalized
            # differences must lie between -1 and +1.
            # Allow only a tiny floating-point tolerance.
            if minimum < -1.00001 or maximum > 1.00001:
                raise RuntimeError(
                    f"{name} is outside the theoretical range "
                    "[-1, +1]. Do not use this raster."
                )

        # -------------------------------------------------
        # SAVE VALIDATED GEOTIFF
        # -------------------------------------------------

        output_path = OUTPUT_DIR / (
            f"S2_{MONTH}_{TILE}_indices_20m_validated.tif"
        )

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
            "predictor": 3
        }

        print("\nSaving:", output_path)

        with rasterio.open(
            output_path,
            "w",
            **profile
        ) as dst:

            for band_number, array in enumerate(indices, start=1):
                dst.write(array, band_number)
                dst.set_band_description(
                    band_number,
                    names[band_number - 1]
                )

            dst.update_tags(
                scene_id=SCENE_ID,
                tile=TILE,
                month=MONTH,
                acquisition_datetime=str(
                    item.properties.get("datetime")
                ),
                processing_baseline=str(
                    item.properties.get("s2:processing_baseline")
                ),
                boa_quantification=str(quantification),
                boa_offsets=json.dumps({
                    band: offsets[BAND_IDS[band]]
                    for band in BANDS
                }),
                resolution_m="20",
                scl_invalid_classes=",".join(
                    map(str, INVALID_SCL)
                ),
                reflectance_mask=(
                    "All four calibrated reflectances finite and > 0"
                ),
                denominator_epsilon=str(DENOMINATOR_EPSILON),
                common_valid_pixel_mask="true",
                forest_mask_applied="false",
                calibration=(
                    "(DN + BOA_ADD_OFFSET) / "
                    "BOA_QUANTIFICATION_VALUE"
                )
            )

        print("\nSCENE PROCESSING COMPLETE.")
        print("Output:", output_path)
        print("Final valid pixels:", int(common_valid.sum()))
        print("Forest mask applied: NO")
