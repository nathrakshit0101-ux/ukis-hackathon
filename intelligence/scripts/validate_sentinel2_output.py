
from pathlib import Path

import numpy as np
import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]

RASTER = (
    BASE_DIR
    / "data/processed/sentinel2/"
    / "S2_2026-10_43RGN_indices_20m_validated.tif"
)

EXPECTED_BANDS = ["NDVI", "NDMI", "NBR"]

print("=" * 55)
print("SENTINEL-2 OUTPUT VALIDATION")
print("=" * 55)

if not RASTER.exists():
    raise FileNotFoundError(RASTER)

with rasterio.open(RASTER) as src:
    print("CRS:", src.crs)
    print("Resolution:", src.res)
    print("Dimensions:", src.width, "x", src.height)
    print("Band count:", src.count)
    print("Data type:", src.dtypes)
    print("NoData:", src.nodata)
    print("Band descriptions:", src.descriptions)

    assert src.count == 3, "Expected exactly 3 index bands."
    assert list(src.descriptions) == EXPECTED_BANDS
    assert src.crs is not None
    assert src.nodata == -9999.0

    for band_number, name in enumerate(EXPECTED_BANDS, start=1):
        data = src.read(band_number)

        valid = (
            np.isfinite(data)
            & (data != src.nodata)
        )

        values = data[valid]

        if values.size == 0:
            raise RuntimeError(f"{name} has no valid pixels.")

        print("\n", name)
        print("Valid pixels:", values.size)
        print("NoData pixels:", int((~valid).sum()))
        print("Minimum:", float(values.min()))
        print("Maximum:", float(values.max()))
        print("Mean:", float(values.mean()))
        print("Non-finite valid pixels:", int((~np.isfinite(values)).sum()))

        if values.min() < -1.00001 or values.max() > 1.00001:
            raise RuntimeError(f"{name} failed range validation.")

print("\nOUTPUT VALIDATION PASSED.")
