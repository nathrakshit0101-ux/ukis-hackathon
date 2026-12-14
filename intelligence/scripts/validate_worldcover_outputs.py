
from pathlib import Path
from collections import Counter

import numpy as np
import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "worldcover"

TILES = [
    "N27E075",
    "N27E078",
    "N30E075",
    "N30E078",
]

EXPECTED_CLASSES = {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}

print("=" * 60)
print("WORLDCOVER OUTPUT VALIDATION")
print("=" * 60)

total_valid = 0
combined_counts = Counter()
all_passed = True

for tile in TILES:
    path = OUTPUT_DIR / f"WorldCover_2021_{tile}_Uttarakhand.tif"

    print(f"\nChecking: {tile}")

    if not path.exists():
        print("ERROR: File is missing.")
        all_passed = False
        continue

    try:
        with rasterio.open(path) as src:
            print(f"  CRS: {src.crs}")
            print(f"  Dimensions: {src.width} x {src.height}")
            print(f"  Bands: {src.count}")
            print(f"  Data type: {src.dtypes[0]}")
            print(f"  NoData: {src.nodata}")
            print(f"  Resolution: {src.res}")

            if src.count != 1:
                print("  ERROR: Expected one band.")
                all_passed = False
                continue

            if src.crs is None or src.dtypes[0] != "uint8":
                print("  ERROR: Unexpected CRS or data type.")
                all_passed = False
                continue

            counts = Counter()
            valid_pixels = 0

            for _, window in src.block_windows(1):
                data = src.read(1, window=window)
                valid = data != 0

                values = data[valid]

                if values.size:
                    unique, frequencies = np.unique(
                        values, return_counts=True
                    )

                    for value, frequency in zip(unique, frequencies):
                        counts[int(value)] += int(frequency)

                    valid_pixels += int(values.size)

            unexpected = set(counts) - EXPECTED_CLASSES

            if unexpected:
                print(f"  ERROR: Unexpected class values: {sorted(unexpected)}")
                all_passed = False

            if valid_pixels == 0:
                print("  ERROR: No valid pixels found.")
                all_passed = False

            print(f"  Valid pixels: {valid_pixels:,}")
            print(f"  Class counts: {dict(sorted(counts.items()))}")

            total_valid += valid_pixels
            combined_counts.update(counts)

    except Exception as exc:
        print(f"  ERROR: {exc}")
        all_passed = False

print("\n" + "=" * 60)
print("COMBINED VALIDATION SUMMARY")
print("=" * 60)
print(f"Total valid pixels: {total_valid:,}")

for land_class, count in sorted(combined_counts.items()):
    print(f"Class {land_class}: {count:,}")

if all_passed and len(combined_counts) > 0:
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED - inspect errors above")
