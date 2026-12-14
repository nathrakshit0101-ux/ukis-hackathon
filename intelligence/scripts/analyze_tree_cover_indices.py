
from pathlib import Path

import csv
import numpy as np
import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]

SENTINEL_DIR = BASE_DIR / "data" / "processed" / "sentinel2"

INDEX_FILE = (
    SENTINEL_DIR /
    "S2_2026-10_43RGN_indices_20m_validated.tif"
)

MASK_FILE = (
    SENTINEL_DIR /
    "reference_masks" /
    "WorldCover_2021_tree_cover_reference_43RGN_20m.tif"
)

OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = (
    OUTPUT_DIR /
    "tree_cover_reference_spectral_statistics_43RGN.csv"
)

PERCENTILES = [5, 25, 50, 75, 95]

print("=" * 65)
print("TREE-COVER REFERENCE SPECTRAL ANALYSIS")
print("=" * 65)

with rasterio.open(INDEX_FILE) as indices, rasterio.open(MASK_FILE) as mask:

    if (
        indices.crs != mask.crs
        or indices.transform != mask.transform
        or indices.width != mask.width
        or indices.height != mask.height
    ):
        raise RuntimeError("Index and reference-mask grids do not match.")

    ndvi = indices.read(1)
    ndmi = indices.read(2)
    nbr = indices.read(3)

    tree_reference = mask.read(1)
    source_coverage = mask.read(2)

    index_valid = (
        np.isfinite(ndvi)
        & np.isfinite(ndmi)
        & np.isfinite(nbr)
        & (ndvi != indices.nodata)
        & (ndmi != indices.nodata)
        & (nbr != indices.nodata)
    )

    tree_group = (
        (tree_reference == 1)
        & (source_coverage == 1)
        & index_valid
    )

    other_group = (
        (tree_reference == 0)
        & (source_coverage == 1)
        & index_valid
    )

    all_covered = tree_group | other_group

    groups = {
        "WorldCover_2021_tree_cover_reference": tree_group,
        "WorldCover_2021_other_land_cover": other_group,
        "All_WorldCover_covered_valid_pixels": all_covered,
    }

    index_arrays = {
        "NDVI": ndvi,
        "NDMI": ndmi,
        "NBR": nbr,
    }

    print("\nPIXEL COUNTS")
    print(f"Tree-cover reference: {int(tree_group.sum()):,}")
    print(f"Other land cover: {int(other_group.sum()):,}")
    print(f"All covered valid pixels: {int(all_covered.sum()):,}")

    rows = []

    for group_name, group_mask in groups.items():
        print("\n" + "-" * 65)
        print(group_name)
        print("-" * 65)

        for index_name, array in index_arrays.items():
            values = array[group_mask].astype(np.float64)

            if values.size == 0:
                raise RuntimeError(
                    f"No valid values for {group_name}, {index_name}"
                )

            percentiles = np.percentile(values, PERCENTILES)

            row = {
                "reference_group": group_name,
                "index": index_name,
                "pixel_count": int(values.size),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "p05": float(percentiles[0]),
                "p25": float(percentiles[1]),
                "median": float(percentiles[2]),
                "p75": float(percentiles[3]),
                "p95": float(percentiles[4]),
                "max": float(np.max(values)),
            }

            rows.append(row)

            print(f"\n{index_name}")
            print(f"  Count:  {row['pixel_count']:,}")
            print(f"  Mean:   {row['mean']:.4f}")
            print(f"  Std:    {row['std']:.4f}")
            print(f"  Min:    {row['min']:.4f}")
            print(f"  P05:    {row['p05']:.4f}")
            print(f"  P25:    {row['p25']:.4f}")
            print(f"  Median: {row['median']:.4f}")
            print(f"  P75:    {row['p75']:.4f}")
            print(f"  P95:    {row['p95']:.4f}")
            print(f"  Max:    {row['max']:.4f}")

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 65)
print("SPECTRAL ANALYSIS COMPLETE")
print(f"Saved statistics: {OUTPUT_CSV}")
print("=" * 65)
