
from pathlib import Path

import numpy as np
import rasterio

BASE_DIR = Path(__file__).resolve().parents[1]

MASK_FILE = (
    BASE_DIR / "data" / "processed" / "sentinel2" /
    "reference_masks" /
    "WorldCover_2021_tree_cover_reference_43RGN_20m.tif"
)

INDEX_FILE = (
    BASE_DIR / "data" / "processed" / "sentinel2" /
    "S2_2026-10_43RGN_indices_20m_validated.tif"
)

print("=" * 65)
print("INDEPENDENT WORLD COVER REFERENCE MASK VALIDATION")
print("=" * 65)

with rasterio.open(MASK_FILE) as mask_src, rasterio.open(INDEX_FILE) as index_src:

    # Verify exact grid alignment.
    checks = {
        "CRS matches": mask_src.crs == index_src.crs,
        "Width matches": mask_src.width == index_src.width,
        "Height matches": mask_src.height == index_src.height,
        "Transform matches": mask_src.transform == index_src.transform,
        "Resolution matches": mask_src.res == index_src.res,
        "Two mask bands": mask_src.count == 2,
        "uint8 data": mask_src.dtypes == ("uint8", "uint8"),
        "NoData is 255": mask_src.nodata == 255,
    }

    print("\nGRID AND FORMAT CHECKS")
    for name, passed in checks.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise RuntimeError("Grid or format validation failed.")

    tree = mask_src.read(1)
    coverage = mask_src.read(2)

    ndvi = index_src.read(1)
    index_valid = ndvi != index_src.nodata

    # Allowed values.
    valid_tree_values = {0, 1, 255}
    valid_coverage_values = {1, 255}

    tree_values = set(np.unique(tree).tolist())
    coverage_values = set(np.unique(coverage).tolist())

    print("\nVALUE CHECKS")
    print(f"  Tree mask values: {sorted(tree_values)}")
    print(f"  Coverage values: {sorted(coverage_values)}")

    values_pass = (
        tree_values.issubset(valid_tree_values)
        and coverage_values.issubset(valid_coverage_values)
    )

    print(f"  Allowed values: {'PASS' if values_pass else 'FAIL'}")

    if not values_pass:
        raise RuntimeError("Unexpected mask values detected.")

    covered = coverage == 1
    tree_pixels = tree == 1
    other_pixels = tree == 0
    no_coverage = coverage == 255

    print("\nPIXEL COUNTS")
    print(f"  Total pixels: {tree.size:,}")
    print(f"  WorldCover-covered: {int(covered.sum()):,}")
    print(f"  Tree-cover reference: {int(tree_pixels.sum()):,}")
    print(f"  Other land cover: {int(other_pixels.sum()):,}")
    print(f"  No WorldCover coverage: {int(no_coverage.sum()):,}")
    print(f"  Valid NDVI pixels: {int(index_valid.sum()):,}")

    # Tree and other land-cover pixels must be within source coverage.
    classification_pass = (
        np.all(tree_pixels <= covered)
        and np.all(other_pixels <= covered)
        and np.all(tree[no_coverage] == 255)
    )

    print(
        "\n  Classification/coverage consistency: "
        f"{'PASS' if classification_pass else 'FAIL'}"
    )

    # Report overlap with valid Sentinel-2 NDVI, without assuming
    # that all covered pixels are inside the administrative boundary.
    common = covered & index_valid
    print(f"\n  WorldCover-covered AND valid NDVI: {int(common.sum()):,}")
    print(f"  Tree-cover AND valid NDVI: {int((tree_pixels & index_valid).sum()):,}")

    # Print metadata tags for source provenance.
    print("\nPROVENANCE TAGS")
    for key, value in mask_src.tags().items():
        print(f"  {key}: {value}")

    if classification_pass:
        print("\nREFERENCE MASK VALIDATION PASSED")
    else:
        raise RuntimeError("Reference mask validation failed.")
