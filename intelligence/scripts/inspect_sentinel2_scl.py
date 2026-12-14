
import json
import numpy as np
import rasterio
import planetary_computer

from pystac_client import Client
from rasterio.mask import mask
from rasterio.warp import transform_geom
from shapely.geometry import shape

BOUNDARY_FILE = "intelligence/data/raw/uttarakhand_boundary.geojson"

SCENE_ID = (
    "S2A_MSIL2A_20261022T053241_R105_T43RGN_20261022T102211"
)

with open(BOUNDARY_FILE, encoding="utf-8") as f:
    boundary = shape(json.load(f)["features"][0]["geometry"])

client = Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1"
)

search = client.search(
    collections=["sentinel-2-l2a"],
    ids=[SCENE_ID]
)

item = next(search.items())
item = planetary_computer.sign(item)

asset = item.assets["SCL"]

with rasterio.open(asset.href) as src:
    boundary_raster = transform_geom(
        "EPSG:4326",
        src.crs,
        boundary.__geo_interface__
    )

    image, transform_affine = mask(
        src,
        [boundary_raster],
        crop=True,
        filled=False
    )

    scl = image[0].compressed()

print("\nSENTINEL-2 SCL QUALITY INSPECTION")
print("=" * 50)

print("Scene:", SCENE_ID)
print("SCL resolution:", src.res)
print("Pixels inside boundary crop:", len(scl))

classes, counts = np.unique(scl, return_counts=True)

class_names = {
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
    11: "Snow or ice",
}

print("\nSCL class distribution:")

for cls, count in zip(classes, counts):
    percentage = count / len(scl) * 100

    print(
        f"Class {int(cls):2d} | "
        f"{class_names.get(int(cls), 'Unknown')} | "
        f"{count:,} pixels | {percentage:.2f}%"
    )

print("\nPixel-quality inspection complete.")
