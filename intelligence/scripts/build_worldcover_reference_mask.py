
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

BASE_DIR = Path(__file__).resolve().parents[1]

WORLDCOVER_DIR = BASE_DIR / "data" / "processed" / "worldcover"
SENTINEL_DIR = BASE_DIR / "data" / "processed" / "sentinel2"

WORLD_COVER_TILES = [
    "N27E075",
    "N27E078",
    "N30E075",
    "N30E078",
]

SENTINEL_TILES = [
    "43RGN",
    "43RGP",
    "43RGQ",
    "44RKT",
    "44RLS",
    "44RLU",
]

OUTPUT_DIR = SENTINEL_DIR / "reference_masks"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NODATA = 255


def build_reference_mask(tile):
    print("\n" + "=" * 65)
    print(f"BUILDING WORLDCOVER REFERENCE MASK: {tile}")
    print("=" * 65)

    target_file = (
        SENTINEL_DIR /
        f"S2_2026-10_{tile}_indices_20m_validated.tif"
    )

    if not target_file.exists():
        print(f"SKIPPED: October target not found: {target_file}")
        return False

    output_file = (
        OUTPUT_DIR /
        f"WorldCover_2021_tree_cover_reference_{tile}_20m.tif"
    )

    with rasterio.open(target_file) as target:
        target_crs = target.crs
        target_transform = target.transform
        width = target.width
        height = target.height

        if target_crs is None:
            raise ValueError(f"Target CRS missing for {tile}")

        print(f"Target CRS: {target_crs}")
        print(f"Dimensions: {width} x {height}")

        # Zero means no WorldCover source coverage.
        class_grid = np.zeros((height, width), dtype=np.uint8)

        # Track coverage independently from the class values.
        coverage_grid = np.zeros((height, width), dtype=bool)

        for source_tile in WORLD_COVER_TILES:
            source_file = (
                WORLDCOVER_DIR /
                f"WorldCover_2021_{source_tile}_Uttarakhand.tif"
            )

            if not source_file.exists():
                raise FileNotFoundError(source_file)

            print(f"Reading {source_tile}...")

            with rasterio.open(source_file) as source:
                if source.crs is None or source.count != 1:
                    raise ValueError(
                        f"Invalid WorldCover raster: {source_file}"
                    )

                source_classes = source.read(1)
                source_valid = (
                    (source_classes != 0) &
                    (source.read_masks(1) > 0)
                )

                # Reproject classes and validity separately.
                # Nearest-neighbour preserves categorical class IDs.
                destination_classes = np.zeros(
                    (height, width), dtype=np.uint8
                )
                destination_valid = np.zeros(
                    (height, width), dtype=np.uint8
                )

                reproject(
                    source=source_classes,
                    destination=destination_classes,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=0,
                    dst_transform=target_transform,
                    dst_crs=target_crs,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )

                reproject(
                    source=source_valid.astype(np.uint8),
                    destination=destination_valid,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=0,
                    dst_transform=target_transform,
                    dst_crs=target_crs,
                    dst_nodata=0,
                    resampling=Resampling.nearest,
                )

                valid = (destination_valid == 1) & (
                    destination_classes != 0
                )

                # Only fill pixels not already covered by a source.
                new_pixels = valid & ~coverage_grid

                class_grid[new_pixels] = (
                    destination_classes[new_pixels]
                )
                coverage_grid[new_pixels] = True

        tree_cover = coverage_grid & (class_grid == 10)
        other_cover = coverage_grid & (class_grid != 10)

        mask = np.full((height, width), NODATA, dtype=np.uint8)
        coverage = np.full((height, width), NODATA, dtype=np.uint8)

        mask[coverage_grid] = tree_cover[coverage_grid].astype(
            np.uint8
        )
        coverage[coverage_grid] = 1

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 2,
            "dtype": "uint8",
            "crs": target_crs,
            "transform": target_transform,
            "nodata": NODATA,
            "compress": "DEFLATE",
            "predictor": 2,
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
            "BIGTIFF": "IF_SAFER",
        }

        with rasterio.open(output_file, "w", **profile) as dst:
            dst.write(mask, 1)
            dst.write(coverage, 2)

            dst.set_band_description(
                1,
                "WorldCover 2021 class 10 tree-cover reference"
            )
            dst.set_band_description(
                2,
                "WorldCover source coverage"
            )

            dst.update_tags(
                source="ESA WorldCover v200",
                reference_year="2021",
                original_class=10,
                original_class_meaning="Tree cover",
                target_grid=f"Sentinel-2 2026-10 {tile}",
                target_crs=str(target_crs),
                resampling="Nearest neighbour",
                forest_mask_applied="false",
                interpretation=(
                    "Historical tree-cover reference; not an official "
                    "forest boundary or 2026 forest map."
                ),
            )

    print("\nREFERENCE MASK SUMMARY")
    print(f"Total target pixels: {width * height:,}")
    print(f"WorldCover-covered pixels: {int(coverage_grid.sum()):,}")
    print(f"Tree-cover pixels: {int(tree_cover.sum()):,}")
    print(f"Other valid classes: {int(other_cover.sum()):,}")
    print(f"Pixels without coverage: {int((~coverage_grid).sum()):,}")
    print(f"Saved: {output_file}")

    return True


def main():
    successful = []
    skipped = []
    failed = []

    for tile in SENTINEL_TILES:
        try:
            if build_reference_mask(tile):
                successful.append(tile)
            else:
                skipped.append(tile)
        except Exception as exc:
            failed.append((tile, str(exc)))
            print(f"\nERROR for {tile}: {exc}")

    print("\n" + "=" * 65)
    print("WORLDCOVER MASK GENERATION SUMMARY")
    print("=" * 65)
    print(f"Successful: {len(successful)}")
    print(f"Skipped: {len(skipped)}")
    print(f"Failed: {len(failed)}")

    print("\nSuccessful tiles:", ", ".join(successful) or "None")
    print("Skipped tiles:", ", ".join(skipped) or "None")

    if failed:
        print("\nFailures:")
        for tile, error in failed:
            print(f"{tile}: {error}")

    print("\nMASK GENERATION FINISHED.")


if __name__ == "__main__":
    main()
