
import json
import numpy as np
import rasterio
import planetary_computer

from pystac_client import Client
from rasterio.mask import mask
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from shapely.geometry import shape

SCENE_ID = (
    "S2A_MSIL2A_20261022T053241_R105_T43RGN_20261022T102211"
)

BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"

with open(BOUNDARY_FILE, encoding="utf-8") as f:
    boundary = shape(json.load(f)["features"][0]["geometry"])

client = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

item = next(
    client.search(
        collections=["sentinel-2-l2a"],
        ids=[SCENE_ID]
    ).items()
)

item = planetary_computer.sign(item)

def read_crop(dataset, geometry):
    data, _ = mask(
        dataset,
        [geometry],
        crop=True,
        filled=False
    )
    return np.ma.asarray(data[0]).astype(np.float32).filled(np.nan)

with rasterio.open(item.assets["SCL"].href) as scl_src:

    geometry = transform_geom(
        "EPSG:4326",
        scl_src.crs,
        boundary.__geo_interface__
    )

    # Read the 20 m classification layer.
    scl = read_crop(scl_src, geometry)

    # Resample 10 m bands onto the exact SCL grid.
    with rasterio.open(item.assets["B04"].href) as src:
        with WarpedVRT(
            src,
            crs=scl_src.crs,
            transform=scl_src.transform,
            width=scl_src.width,
            height=scl_src.height,
            resampling=Resampling.average
        ) as vrt:
            red = read_crop(vrt, geometry)

    with rasterio.open(item.assets["B08"].href) as src:
        with WarpedVRT(
            src,
            crs=scl_src.crs,
            transform=scl_src.transform,
            width=scl_src.width,
            height=scl_src.height,
            resampling=Resampling.average
        ) as vrt:
            nir = read_crop(vrt, geometry)

    # Read native 20 m SWIR bands.
    with rasterio.open(item.assets["B11"].href) as src:
        swir1 = read_crop(src, geometry)

    with rasterio.open(item.assets["B12"].href) as src:
        swir2 = read_crop(src, geometry)

# Verify exact alignment.
arrays = [red, nir, swir1, swir2, scl]

if len({a.shape for a in arrays}) != 1:
    raise RuntimeError(
        f"Band alignment failed: {[a.shape for a in arrays]}"
    )

# Exclude invalid, shadow, cloud, snow and unclassified pixels.
excluded_classes = [0, 1, 2, 3, 7, 8, 9, 10, 11]

valid = (
    np.isfinite(red)
    & np.isfinite(nir)
    & np.isfinite(swir1)
    & np.isfinite(swir2)
    & ~np.isin(scl, excluded_classes)
)

# Calculate normalized difference indices.
def normalized_difference(a, b):
    denominator = a + b

    result = np.full(a.shape, np.nan, dtype=np.float32)

    np.divide(
        a - b,
        denominator,
        out=result,
        where=(denominator != 0) & np.isfinite(denominator)
    )

    return result

ndvi = normalized_difference(nir, red)
ndmi = normalized_difference(nir, swir1)
nbr = normalized_difference(nir, swir2)

valid &= (
    np.isfinite(ndvi)
    & np.isfinite(ndmi)
    & np.isfinite(nbr)
)

vegetation = valid & (scl == 4)

print("\nSENTINEL-2 INDEX PROCESSING TEST")
print("=" * 55)
print("Scene:", SCENE_ID)
print("Processing resolution: 20 metres")
print("Array shape:", red.shape)
print("Total crop pixels:", red.size)
print("Valid pixels:", int(valid.sum()))
print("Valid percentage:", round(valid.mean() * 100, 2))
print("SCL vegetation pixels:", int(vegetation.sum()))

for name, index in [
    ("NDVI", ndvi),
    ("NDMI", ndmi),
    ("NBR", nbr)
]:
    values = index[vegetation]

    if len(values) == 0:
        print(name, "No valid vegetation pixels")
        continue

    print(f"\n{name} — SCL vegetation pixels")
    print("Count:", len(values))
    print("Minimum:", round(float(np.min(values)), 4))
    print("Median:", round(float(np.median(values)), 4))
    print("Mean:", round(float(np.mean(values)), 4))
    print("Maximum:", round(float(np.max(values)), 4))

print("\nIndex processing test complete.")
