
from pathlib import Path

import numpy as np
import rasterio

path = (
    Path(__file__).resolve().parents[1]
    / "data/processed/sentinel2/S2_2026-10_43RGN_indices_20m.tif"
)

with rasterio.open(path) as src:
    print("CRS:", src.crs)
    print("Resolution:", src.res)
    print("Dimensions:", src.width, "x", src.height)
    print("NoData:", src.nodata)

    for band_number, name in enumerate(
        ["NDVI", "NDMI", "NBR"], start=1
    ):
        data = src.read(band_number)

        valid = (
            np.isfinite(data)
            & (data != src.nodata)
        )

        values = data[valid]

        print("\n", "=" * 45)
        print(name)
        print("=" * 45)

        print("Valid pixels:", len(values))
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))

        print(
            "Percentiles:",
            np.percentile(values, [1, 5, 25, 50, 75, 95, 99])
        )

        print("Values below -1:", np.sum(values < -1))
        print("Values above +1:", np.sum(values > 1))

        print("Non-finite pixels:", np.sum(~np.isfinite(data)))

print("\nDiagnostic inspection complete.")
