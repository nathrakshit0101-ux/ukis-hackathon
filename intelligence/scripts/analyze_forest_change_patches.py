
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from scipy import ndimage
from pyproj import Transformer


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    BASE_DIR / "data" / "processed" / "forest_health"
    / "agreement_maps"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "forest_health"
    / "connected_patches"
)

REPORT_DIR = BASE_DIR / "reports"

TILES = [
    "43RGN",
    "43RGP",
    "43RGQ",
    "44RKT",
    "44RLS",
    "44RLU",
]

# 8-neighbour connectivity: edge-touching and corner-touching pixels.
CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)

TARGET_CRS = "EPSG:4326"


def get_input_path(tile):
    path = (
        INPUT_DIR
        / f"MultiIndexChangeAgreement_2026-10_to_2026-11_{tile}_20m.tif"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Agreement raster not found: {path}"
        )

    return path


def process_tile(tile):
    print("\n" + "=" * 68)
    print(f"CONNECTED PATCH ANALYSIS: {tile}")
    print("=" * 68)

    input_path = get_input_path(tile)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    patch_raster_path = (
        OUTPUT_DIR
        / f"ThreeIndexDecline_PatchLabels_{tile}_20m.tif"
    )

    patch_csv_path = (
        OUTPUT_DIR
        / f"ThreeIndexDecline_Patches_{tile}.csv"
    )

    with rasterio.open(input_path) as src:

        if src.count < 2:
            raise ValueError(
                f"{tile}: expected two agreement bands"
            )

        if src.crs is None:
            raise ValueError(
                f"{tile}: missing CRS"
            )

        # Band 2 is restricted to valid WorldCover 2021 tree-cover
        # reference pixels. Class 4 means all three indices declined.
        agreement = src.read(2)

        tree_reference_valid = agreement > 0
        class_four = agreement == 4

        if np.any(agreement > 4):
            raise ValueError(
                f"{tile}: unexpected agreement class above 4"
            )

        total_tree_reference_pixels = int(
            tree_reference_valid.sum()
        )

        class_four_pixels = int(class_four.sum())

        pixel_area_m2 = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        )

        pixel_area_ha = pixel_area_m2 / 10000.0

        # Label connected groups of class-4 pixels.
        labels, patch_count = ndimage.label(
            class_four,
            structure=CONNECTIVITY_8,
        )

        labels = labels.astype(np.uint32, copy=False)

        # Count pixels belonging to each patch.
        patch_sizes = np.bincount(
            labels.ravel(),
            minlength=patch_count + 1,
        )

        # Ignore background label 0.
        patch_sizes = patch_sizes[1:]

        if int(patch_sizes.sum()) != class_four_pixels:
            raise RuntimeError(
                f"{tile}: patch pixel accounting failed"
            )

        objects = ndimage.find_objects(
            labels,
            max_label=patch_count,
        )

        transformer = Transformer.from_crs(
            src.crs,
            TARGET_CRS,
            always_xy=True,
        )

        patch_rows = []

        for patch_id, patch_slice in enumerate(objects, start=1):

            if patch_slice is None:
                continue

            row_slice, col_slice = patch_slice

            local_labels = labels[patch_slice]

            local_rows, local_cols = np.nonzero(
                local_labels == patch_id
            )

            if local_rows.size == 0:
                continue

            global_rows = local_rows + row_slice.start
            global_cols = local_cols + col_slice.start

            centroid_row = float(global_rows.mean())
            centroid_col = float(global_cols.mean())

            centroid_x, centroid_y = xy(
                src.transform,
                centroid_row,
                centroid_col,
                offset="center",
            )

            longitude, latitude = transformer.transform(
                centroid_x,
                centroid_y,
            )

            pixel_count = int(patch_sizes[patch_id - 1])

            min_row = int(global_rows.min())
            max_row = int(global_rows.max())

            min_col = int(global_cols.min())
            max_col = int(global_cols.max())

            patch_rows.append({
                "tile": tile,
                "patch_id": patch_id,
                "pixel_count": pixel_count,
                "area_hectares": round(
                    pixel_count * pixel_area_ha,
                    6,
                ),
                "centroid_x": float(centroid_x),
                "centroid_y": float(centroid_y),
                "centroid_longitude": float(longitude),
                "centroid_latitude": float(latitude),
                "min_row": min_row,
                "max_row": max_row,
                "min_col": min_col,
                "max_col": max_col,
                "bbox_width_pixels": max_col - min_col + 1,
                "bbox_height_pixels": max_row - min_row + 1,
            })

        patch_df = pd.DataFrame(patch_rows)

        if not patch_df.empty:
            patch_df = patch_df.sort_values(
                ["pixel_count", "patch_id"],
                ascending=[False, True],
            )

            patch_df.to_csv(
                patch_csv_path,
                index=False,
            )
        else:
            patch_df = pd.DataFrame(columns=[
                "tile",
                "patch_id",
                "pixel_count",
                "area_hectares",
                "centroid_x",
                "centroid_y",
                "centroid_longitude",
                "centroid_latitude",
                "min_row",
                "max_row",
                "min_col",
                "max_col",
                "bbox_width_pixels",
                "bbox_height_pixels",
            ])

            patch_df.to_csv(
                patch_csv_path,
                index=False,
            )

        # Write a raster with unique patch IDs.
        profile = src.profile.copy()

        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint32",
            nodata=0,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )

        with rasterio.open(
            patch_raster_path,
            "w",
            **profile,
        ) as dst:

            dst.set_band_description(
                1,
                "8-neighbour connected-component IDs for simultaneous NDVI NDMI NBR decline",
            )

            dst.write(labels, 1)

        largest_patch_pixels = (
            int(patch_sizes.max())
            if patch_sizes.size else 0
        )

        median_patch_pixels = (
            float(np.median(patch_sizes))
            if patch_sizes.size else 0.0
        )

        total_patch_area_ha = (
            class_four_pixels * pixel_area_ha
        )

        largest_patch_area_ha = (
            largest_patch_pixels * pixel_area_ha
        )

        class_four_percent = (
            class_four_pixels / total_tree_reference_pixels * 100
            if total_tree_reference_pixels else 0.0
        )

        summary = {
            "tile": tile,
            "crs": str(src.crs),
            "raster_width": src.width,
            "raster_height": src.height,
            "pixel_area_m2": pixel_area_m2,
            "tree_reference_valid_pixels": total_tree_reference_pixels,
            "class_4_pixels": class_four_pixels,
            "class_4_percent_of_tree_reference": class_four_percent,
            "connected_patch_count": int(patch_count),
            "total_class_4_area_hectares": total_patch_area_ha,
            "largest_patch_pixels": largest_patch_pixels,
            "largest_patch_area_hectares": largest_patch_area_ha,
            "median_patch_pixels": median_patch_pixels,
            "median_patch_area_hectares": (
                median_patch_pixels * pixel_area_ha
            ),
            "patch_pixel_accounting": (
                "PASS"
                if int(patch_sizes.sum()) == class_four_pixels
                else "FAIL"
            ),
            "patch_csv": patch_csv_path.name,
            "patch_raster": patch_raster_path.name,
        }

    print(f"Class-4 pixels: {class_four_pixels:,}")
    print(f"Connected patches: {patch_count:,}")
    print(
        f"Total class-4 area: {total_patch_area_ha:,.2f} hectares"
    )
    print(
        f"Largest patch: {largest_patch_area_ha:,.2f} hectares"
    )
    print(f"Saved patch CSV: {patch_csv_path.name}")
    print(f"Saved patch raster: {patch_raster_path.name}")

    return patch_rows, summary


def main():
    print("=" * 68)
    print("VANDRISHTI AI - FOREST CHANGE CONNECTED PATCH ANALYSIS")
    print("=" * 68)

    all_patch_rows = []
    summaries = []
    failures = []

    for tile in TILES:
        try:
            rows, summary = process_tile(tile)

            all_patch_rows.extend(rows)
            summaries.append(summary)

        except Exception as exc:
            failures.append({
                "tile": tile,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            print(f"\nFAILED {tile}: {exc}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    combined_csv = (
        OUTPUT_DIR / "all_tiles_three_index_decline_patches.csv"
    )

    summary_csv = (
        OUTPUT_DIR / "connected_patch_tile_summary.csv"
    )

    report_path = (
        REPORT_DIR / "forest_change_connected_patch_validation.txt"
    )

    if all_patch_rows:
        pd.DataFrame(all_patch_rows).to_csv(
            combined_csv,
            index=False,
        )

    if summaries:
        pd.DataFrame(summaries).to_csv(
            summary_csv,
            index=False,
        )

    lines = [
        "=" * 68,
        "VANDRISHTI AI - CONNECTED PATCH VALIDATION REPORT",
        "=" * 68,
        "",
        f"Tiles requested: {len(TILES)}",
        f"Successfully processed: {len(summaries)}",
        f"Failed: {len(failures)}",
        "",
        "METHOD",
        "Input: multi-index agreement raster band 2.",
        "Population: valid WorldCover 2021 tree-cover reference pixels.",
        "Target class: class 4, where NDVI, NDMI and NBR all declined.",
        "Connectivity: 8-neighbour connectivity.",
        "Every connected component is retained, including single pixels.",
        "Patch area = pixel count multiplied by affine pixel area.",
        "Centroids are reported in native CRS and EPSG:4326.",
        "",
        "SUCCESSFULLY PROCESSED TILES",
    ]

    for item in summaries:
        lines.append(
            f"{item['tile']}: "
            f"{item['connected_patch_count']:,} patches; "
            f"{item['class_4_pixels']:,} class-4 pixels; "
            f"{item['total_class_4_area_hectares']:,.2f} ha; "
            f"largest patch={item['largest_patch_area_hectares']:,.2f} ha; "
            f"accounting={item['patch_pixel_accounting']}"
        )

    lines.extend([
        "",
        "FAILED TILES",
    ])

    if failures:
        for item in failures:
            lines.append(
                f"{item['tile']}: {item['error']}"
            )
    else:
        lines.append("None")

    lines.extend([
        "",
        "LIMITATIONS",
        "A connected patch is a spatial grouping of spectral-change pixels,",
        "not a confirmed forest-damage event or degradation polygon.",
        "Patch boundaries depend on the 20m raster grid and 8-neighbour rule.",
        "Patches are identified separately per tile; components crossing",
        "tile boundaries are not merged.",
        "WorldCover 2021 is a historical reference, not 2026 ground truth.",
        "Seasonality, acquisition timing, terrain, illumination and",
        "residual atmospheric effects can influence spectral differences.",
        "",
        f"Combined patch CSV: {combined_csv}",
        f"Tile summary CSV: {summary_csv}",
        f"Output directory: {OUTPUT_DIR}",
        "",
        "STATUS: "
        + (
            "COMPLETED WITH FAILURES"
            if failures
            else "COMPLETED"
        ),
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
