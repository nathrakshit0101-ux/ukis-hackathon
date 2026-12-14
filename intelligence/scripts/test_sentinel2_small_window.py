
import planetary_computer
import rasterio
import pystac_client
import numpy as np

# Connect to Microsoft Planetary Computer
print("Connecting to Planetary Computer...", flush=True)

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

# Retrieve the selected Sentinel-2 scene
scene_id = "S2A_MSIL2A_20261022T053241_R105_T43RGN_20261022T102211"

search = catalog.search(
    collections=["sentinel-2-l2a"],
    ids=[scene_id]
)

items = list(search.items())

if not items:
    raise RuntimeError("Selected Sentinel-2 scene was not found.")

item = planetary_computer.sign(items[0])

# Read a small 512 x 512 window from each band
bands = ["B04", "B08", "B11", "B12", "SCL"]
arrays = {}

for band in bands:
    print(f"\nReading {band}...", flush=True)

    with rasterio.open(item.assets[band].href) as src:
        print(f"Resolution: {src.res}", flush=True)

        window = rasterio.windows.Window(
            col_off=1000,
            row_off=1000,
            width=512,
            height=512
        )

        data = src.read(
            1,
            window=window,
            out_shape=(512, 512),
            resampling=(
                rasterio.enums.Resampling.nearest
                if band == "SCL"
                else rasterio.enums.Resampling.average
            )
        )

        arrays[band] = data

    print(f"Read successful: {data.shape}", flush=True)

# Build SCL quality mask
invalid_classes = [0, 1, 3, 7, 8, 9, 10, 11]

valid_mask = ~np.isin(
    arrays["SCL"],
    invalid_classes
)

# Prepare spectral bands
red = arrays["B04"].astype("float32")
nir = arrays["B08"].astype("float32")
swir1 = arrays["B11"].astype("float32")
swir2 = arrays["B12"].astype("float32")

# Calculate normalized spectral indices
def calculate_index(a, b):
    denominator = a + b

    result = np.full(
        a.shape,
        np.nan,
        dtype="float32"
    )

    valid = denominator != 0

    result[valid] = (
        (a[valid] - b[valid]) / denominator[valid]
    )

    return result

ndvi = calculate_index(nir, red)
ndmi = calculate_index(nir, swir1)
nbr = calculate_index(nir, swir2)

# Apply SCL quality mask
ndvi[~valid_mask] = np.nan
ndmi[~valid_mask] = np.nan
nbr[~valid_mask] = np.nan

# Display spectral index statistics
print("\nSENTINEL-2 INDEX RESULTS")
print("=" * 40)

for name, index in [
    ("NDVI", ndvi),
    ("NDMI", ndmi),
    ("NBR", nbr)
]:
    valid_values = index[np.isfinite(index)]

    if valid_values.size:
        print(
            f"{name}: "
            f"valid={valid_values.size}, "
            f"min={valid_values.min():.4f}, "
            f"max={valid_values.max():.4f}, "
            f"mean={valid_values.mean():.4f}"
        )
    else:
        print(f"{name}: no valid pixels")

# Display SCL class distribution
print("\nSCL CLASS DISTRIBUTION")
print("=" * 40)

classes, counts = np.unique(
    arrays["SCL"],
    return_counts=True
)

scl_meanings = {
    0: "No data",
    1: "Saturated or defective",
    2: "Dark area pixels",
    3: "Cloud shadows",
    4: "Vegetation",
    5: "Bare soil",
    6: "Water",
    7: "Unclassified",
    8: "Cloud medium probability",
    9: "Cloud high probability",
    10: "Thin cirrus",
    11: "Snow or ice"
}

for class_id, count in zip(classes, counts):
    meaning = scl_meanings.get(int(class_id), "Unknown")
    percentage = count / arrays["SCL"].size * 100

    print(
        f"Class {class_id}: {meaning} | "
        f"Pixels: {count} | "
        f"Percentage: {percentage:.2f}%"
    )

# Display quality mask statistics
print("\nQUALITY MASK RESULTS")
print("=" * 40)

total_pixels = valid_mask.size
valid_pixels = np.count_nonzero(valid_mask)
excluded_pixels = total_pixels - valid_pixels

print(f"Total pixels: {total_pixels}")
print(f"Valid pixels: {valid_pixels}")
print(f"Excluded pixels: {excluded_pixels}")
print(
    f"Valid coverage: "
    f"{valid_pixels / total_pixels * 100:.2f}%"
)

print("\nSmall-window test completed successfully.")
