
import planetary_computer
import rasterio
import pystac_client
import numpy as np

from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window


# --------------------------------------------------
# 1. CONNECT TO PLANETARY COMPUTER
# --------------------------------------------------

print("Connecting to Planetary Computer...", flush=True)

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

scene_id = "S2A_MSIL2A_20261022T053241_R105_T43RGN_20261022T102211"

search = catalog.search(
    collections=["sentinel-2-l2a"],
    ids=[scene_id]
)

items = list(search.items())

if not items:
    raise RuntimeError("Sentinel-2 scene not found.")

item = planetary_computer.sign(items[0])


# --------------------------------------------------
# 2. DEFINE COMMON 20 M REFERENCE GRID
# --------------------------------------------------

print("\nOpening reference band B11...", flush=True)

with rasterio.open(item.assets["B11"].href) as reference:

    reference_crs = reference.crs
    reference_transform = reference.transform
    reference_width = reference.width
    reference_height = reference.height

    print("Reference CRS:", reference_crs)
    print("Reference resolution:", reference.res)
    print(
        "Reference dimensions:",
        reference.width,
        "x",
        reference.height
    )

    # Small test window on the B11 grid
    window = Window(
        col_off=1000,
        row_off=1000,
        width=512,
        height=512
    )

    # Read B11
    swir1 = reference.read(
        1,
        window=window
    ).astype("float32")

    # Read B12 on the same native grid
    with rasterio.open(item.assets["B12"].href) as src:
        if (
            src.crs != reference_crs
            or src.transform != reference_transform
        ):
            raise RuntimeError("B12 does not match B11 reference grid.")

        swir2 = src.read(
            1,
            window=window
        ).astype("float32")

    # Read SCL on the same native grid
    with rasterio.open(item.assets["SCL"].href) as src:
        if (
            src.crs != reference_crs
            or src.transform != reference_transform
        ):
            raise RuntimeError("SCL does not match B11 reference grid.")

        scl = src.read(
            1,
            window=window
        )

    # Align B04 and B08 to the B11 reference grid
    aligned_bands = {}

    for band in ["B04", "B08"]:
        print(f"Aligning {band} to 20 m grid...", flush=True)

        with rasterio.open(item.assets[band].href) as src:

            with WarpedVRT(
                src,
                crs=reference_crs,
                transform=reference_transform,
                width=reference_width,
                height=reference_height,
                resampling=Resampling.average
            ) as vrt:

                aligned_bands[band] = vrt.read(
                    1,
                    window=window
                ).astype("float32")

    red = aligned_bands["B04"]
    nir = aligned_bands["B08"]


# --------------------------------------------------
# 3. VALIDATE ARRAY ALIGNMENT
# --------------------------------------------------

print("\nARRAY ALIGNMENT CHECK")
print("=" * 40)

for name, array in [
    ("B04", red),
    ("B08", nir),
    ("B11", swir1),
    ("B12", swir2),
    ("SCL", scl)
]:
    print(f"{name}: shape={array.shape}")

expected_shape = (512, 512)

if not all(
    array.shape == expected_shape
    for array in [red, nir, swir1, swir2, scl]
):
    raise RuntimeError("Band arrays are not aligned in shape.")

print("All bands use the same 20 m reference grid.")


# --------------------------------------------------
# 4. CREATE SCL QUALITY MASK
# --------------------------------------------------

invalid_classes = [0, 1, 3, 7, 8, 9, 10, 11]

valid_mask = ~np.isin(
    scl,
    invalid_classes
)

# Exclude zero or invalid spectral denominators
ndvi_denominator = nir + red
ndmi_denominator = nir + swir1
nbr_denominator = nir + swir2


# --------------------------------------------------
# 5. CALCULATE SPECTRAL INDICES
# --------------------------------------------------

def calculate_index(a, b, mask):

    denominator = a + b

    result = np.full(
        a.shape,
        np.nan,
        dtype="float32"
    )

    valid = mask & np.isfinite(a) & np.isfinite(b)
    valid &= denominator != 0

    result[valid] = (
        (a[valid] - b[valid]) /
        denominator[valid]
    )

    return result


ndvi = calculate_index(nir, red, valid_mask)
ndmi = calculate_index(nir, swir1, valid_mask)
nbr = calculate_index(nir, swir2, valid_mask)


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\nALIGNED SENTINEL-2 INDEX RESULTS")
print("=" * 40)

for name, index in [
    ("NDVI", ndvi),
    ("NDMI", ndmi),
    ("NBR", nbr)
]:

    values = index[np.isfinite(index)]

    if values.size:
        print(
            f"{name}: "
            f"valid={values.size}, "
            f"min={values.min():.4f}, "
            f"max={values.max():.4f}, "
            f"mean={values.mean():.4f}"
        )
    else:
        print(f"{name}: no valid pixels")


# --------------------------------------------------
# 7. QUALITY MASK SUMMARY
# --------------------------------------------------

total_pixels = scl.size
valid_pixels = np.count_nonzero(valid_mask)
excluded_pixels = total_pixels - valid_pixels

print("\nQUALITY MASK SUMMARY")
print("=" * 40)
print("Total pixels:", total_pixels)
print("Valid pixels:", valid_pixels)
print("Excluded pixels:", excluded_pixels)

print(
    f"Valid coverage: "
    f"{valid_pixels / total_pixels * 100:.2f}%"
)

print("\nSCL CLASS DISTRIBUTION")

classes, counts = np.unique(
    scl,
    return_counts=True
)

for class_id, count in zip(classes, counts):
    print(
        f"Class {class_id}: "
        f"{count} pixels "
        f"({count / total_pixels * 100:.2f}%)"
    )

print("\nAligned index test completed.")
