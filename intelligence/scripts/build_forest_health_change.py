
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd
import rasterio


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "data" / "processed" / "sentinel2"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "forest_health"
REPORT_DIR = BASE_DIR / "reports"

MONTHS = ("2026-10", "2026-11")

INDEX_NAMES = {
    1: "NDVI",
    2: "NDMI",
    3: "NBR",
}

NODATA_FALLBACK = -9999.0
BLOCK_SIZE = 512


def find_index_rasters():
    pattern = re.compile(
        r"S2_(2026-10|2026-11)_([A-Z0-9]+)_indices_20m_validated\.tif$"
    )

    found = {}

    for path in INPUT_DIR.glob("*_indices_20m_validated.tif"):
        match = pattern.match(path.name)

        if not match:
            continue

        month, tile = match.groups()
        found[(tile, month)] = path

    return found


def find_worldcover_mask(tile):
    mask_dir = INPUT_DIR / "reference_masks"

    if not mask_dir.exists():
        return None

    candidates = list(
        mask_dir.glob(
            f"WorldCover_2021_tree_cover_reference_{tile}_20m.tif"
        )
    )

    if not candidates:
        return None

    if len(candidates) > 1:
        raise ValueError(
            f"Multiple WorldCover masks found for tile {tile}"
        )

    return candidates[0]


def same_grid(a, b):
    return (
        a.crs == b.crs
        and a.width == b.width
        and a.height == b.height
        and a.transform == b.transform
    )


def read_worldcover_mask(path, reference):
    if path is None:
        return None, "NOT_AVAILABLE"

    with rasterio.open(path) as mask_ds:
        if mask_ds.count < 2:
            raise ValueError(
                f"WorldCover mask must have at least 2 bands: {path.name}"
            )

        if not same_grid(reference, mask_ds):
            raise ValueError(
                f"WorldCover mask grid does not match Sentinel grid: "
                f"{path.name}"
            )

        tree = mask_ds.read(1)
        coverage = mask_ds.read(2)

        # Band 1: tree cover = 1, other = 0, NoData = 255
        # Band 2: source coverage = 1, NoData = 255
        valid_reference = (
            (coverage == 1)
            & np.isin(tree, [0, 1])
        )

        tree_cover = valid_reference & (tree == 1)

        return tree_cover, "AVAILABLE"


def calculate_statistics(values):
    values = values[np.isfinite(values)]

    if values.size == 0:
        return {
            "pixel_count": 0,
            "mean": np.nan,
            "median": np.nan,
            "std": np.nan,
            "p05": np.nan,
            "p95": np.nan,
            "minimum": np.nan,
            "maximum": np.nan,
            "negative_change_percent": np.nan,
            "positive_change_percent": np.nan,
        }

    return {
        "pixel_count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "negative_change_percent": float(
            np.mean(values < 0) * 100
        ),
        "positive_change_percent": float(
            np.mean(values > 0) * 100
        ),
    }


def process_tile(tile, october_path, november_path):
    print("\n" + "=" * 68)
    print(f"FOREST-HEALTH CHANGE ANALYSIS: {tile}")
    print("=" * 68)

    output_path = (
        OUTPUT_DIR
        / f"ForestHealthChange_2026-10_to_2026-11_{tile}_20m.tif"
    )

    worldcover_path = find_worldcover_mask(tile)

    with rasterio.open(october_path) as oct_ds, \
         rasterio.open(november_path) as nov_ds:

        if not same_grid(oct_ds, nov_ds):
            raise ValueError(
                f"October and November grids do not match for {tile}"
            )

        if oct_ds.count < 3 or nov_ds.count < 3:
            raise ValueError(
                f"Expected three index bands for tile {tile}"
            )

        if oct_ds.crs is None:
            raise ValueError(f"Missing CRS for tile {tile}")

        tree_cover_mask, worldcover_status = read_worldcover_mask(
            worldcover_path,
            oct_ds,
        )

        profile = oct_ds.profile.copy()
        profile.update(
            driver="GTiff",
            count=3,
            dtype="float32",
            nodata=NODATA_FALLBACK,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )

        stats = {
            name: {
                "all_valid": [],
                "tree_cover": [],
            }
            for name in INDEX_NAMES.values()
        }

        total_pixels = 0
        valid_pixels = 0
        tree_reference_pixels = 0
        tree_valid_pixels = 0

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with rasterio.open(output_path, "w", **profile) as out_ds:

            for band_number, index_name in INDEX_NAMES.items():
                out_ds.set_band_description(
                    band_number,
                    f"{index_name}_November_minus_October",
                )

            for row in range(0, oct_ds.height, BLOCK_SIZE):
                for col in range(0, oct_ds.width, BLOCK_SIZE):

                    height = min(BLOCK_SIZE, oct_ds.height - row)
                    width = min(BLOCK_SIZE, oct_ds.width - col)

                    window = rasterio.windows.Window(
                        col,
                        row,
                        width,
                        height,
                    )

                    oct_values = oct_ds.read(
                        window=window,
                        masked=True,
                    )

                    nov_values = nov_ds.read(
                        window=window,
                        masked=True,
                    )

                    oct_data = np.asarray(
                        oct_values.filled(np.nan),
                        dtype=np.float32,
                    )

                    nov_data = np.asarray(
                        nov_values.filled(np.nan),
                        dtype=np.float32,
                    )

                    # Require all three bands in both months to be valid.
                    valid = (
                        np.all(np.isfinite(oct_data), axis=0)
                        & np.all(np.isfinite(nov_data), axis=0)
                        & np.all((oct_data >= -1.001) & (oct_data <= 1.001), axis=0)
                        & np.all((nov_data >= -1.001) & (nov_data <= 1.001), axis=0)
                    )

                    total_pixels += height * width
                    valid_pixels += int(valid.sum())

                    if tree_cover_mask is not None:
                        tree_window = tree_cover_mask[
                            row:row + height,
                            col:col + width,
                        ]

                        tree_reference_pixels += int(tree_window.sum())
                        valid_tree = valid & tree_window
                        tree_valid_pixels += int(valid_tree.sum())
                    else:
                        valid_tree = None

                    for band_number, index_name in INDEX_NAMES.items():
                        band_index = band_number - 1

                        difference = (
                            nov_data[band_index]
                            - oct_data[band_index]
                        )

                        difference[~valid] = NODATA_FALLBACK

                        out_ds.write(
                            difference.astype(np.float32),
                            band_number,
                            window=window,
                        )

                        all_values = difference[valid]

                        if all_values.size:
                            stats[index_name]["all_valid"].append(
                                all_values.copy()
                            )

                        if valid_tree is not None:
                            tree_values = difference[valid_tree]

                            if tree_values.size:
                                stats[index_name]["tree_cover"].append(
                                    tree_values.copy()
                                )

                print(
                    f"  Processed rows through "
                    f"{min(row + BLOCK_SIZE, oct_ds.height)}"
                    f"/{oct_ds.height}",
                    end="\r",
                )

    rows = []

    for index_name in INDEX_NAMES.values():
        all_parts = stats[index_name]["all_valid"]

        all_values = (
            np.concatenate(all_parts)
            if all_parts
            else np.array([], dtype=np.float32)
        )

        all_summary = calculate_statistics(all_values)

        rows.append({
            "tile": tile,
            "comparison_period": "2026-10_to_2026-11",
            "index": index_name,
            "population": "ALL_VALID_PIXELS",
            "worldcover_reference": worldcover_status,
            **all_summary,
        })

        if worldcover_status == "AVAILABLE":
            tree_parts = stats[index_name]["tree_cover"]

            tree_values = (
                np.concatenate(tree_parts)
                if tree_parts
                else np.array([], dtype=np.float32)
            )

            tree_summary = calculate_statistics(tree_values)

            rows.append({
                "tile": tile,
                "comparison_period": "2026-10_to_2026-11",
                "index": index_name,
                "population": "WORLDcover_2021_TREE_COVER_REFERENCE",
                "worldcover_reference": worldcover_status,
                **tree_summary,
            })

    summary = {
        "tile": tile,
        "october_file": october_path.name,
        "november_file": november_path.name,
        "output_raster": output_path.name,
        "crs": str(oct_ds.crs),
        "width": oct_ds.width,
        "height": oct_ds.height,
        "resolution_x_m": float(oct_ds.res[0]),
        "resolution_y_m": float(oct_ds.res[1]),
        "total_raster_pixels": total_pixels,
        "valid_comparison_pixels": valid_pixels,
        "valid_comparison_percent": (
            valid_pixels / total_pixels * 100
            if total_pixels else 0
        ),
        "worldcover_reference": worldcover_status,
        "worldcover_tree_reference_pixels": tree_reference_pixels,
        "valid_tree_reference_pixels": tree_valid_pixels,
    }

    print(f"\nSaved change raster: {output_path.name}")
    print(f"Valid comparison pixels: {valid_pixels:,}")
    print(f"WorldCover reference: {worldcover_status}")

    return rows, summary


def main():
    print("=" * 68)
    print("VANDRISHTI AI - FOREST HEALTH TEMPORAL CHANGE ANALYSIS")
    print("=" * 68)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Sentinel-2 input directory not found: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    found = find_index_rasters()

    tiles = sorted({
        tile
        for tile, month in found
    })

    matched_tiles = [
        tile for tile in tiles
        if (tile, MONTHS[0]) in found
        and (tile, MONTHS[1]) in found
    ]

    incomplete_tiles = [
        tile for tile in tiles
        if not (
            (tile, MONTHS[0]) in found
            and (tile, MONTHS[1]) in found
        )
    ]

    print(f"Tiles with at least one output: {len(tiles)}")
    print(f"Matched October-November pairs: {len(matched_tiles)}")
    print(f"Incomplete tile pairs: {len(incomplete_tiles)}")

    if not matched_tiles:
        raise RuntimeError(
            "No matching October-November tile pairs found."
        )

    all_rows = []
    tile_summaries = []
    failures = []

    for tile in matched_tiles:
        try:
            rows, summary = process_tile(
                tile,
                found[(tile, MONTHS[0])],
                found[(tile, MONTHS[1])],
            )

            all_rows.extend(rows)
            tile_summaries.append(summary)

        except Exception as exc:
            failures.append({
                "tile": tile,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

            print(f"\nFAILED {tile}: {exc}")

    summary_csv = (
        OUTPUT_DIR / "forest_health_change_statistics.csv"
    )

    tile_csv = (
        OUTPUT_DIR / "forest_health_change_tile_validation.csv"
    )

    failure_txt = (
        REPORT_DIR / "forest_health_change_failures.txt"
    )

    if all_rows:
        pd.DataFrame(all_rows).to_csv(
            summary_csv,
            index=False,
        )

    if tile_summaries:
        pd.DataFrame(tile_summaries).to_csv(
            tile_csv,
            index=False,
        )

    report_lines = [
        "=" * 68,
        "VANDRISHTI AI - FOREST HEALTH CHANGE VALIDATION REPORT",
        "=" * 68,
        "",
        f"Sentinel-2 tiles found: {len(tiles)}",
        f"Matched month pairs: {len(matched_tiles)}",
        f"Successfully processed tiles: {len(tile_summaries)}",
        f"Failed tiles: {len(failures)}",
        "",
        "SUCCESSFULLY PROCESSED TILES",
        *(
            f"{item['tile']}: {item['valid_comparison_pixels']:,} "
            f"valid comparison pixels; "
            f"WorldCover={item['worldcover_reference']}"
            for item in tile_summaries
        ),
        "",
        "INCOMPLETE TILE PAIRS",
        *(incomplete_tiles or ["None"]),
        "",
        "FAILED TILES",
        *(
            f"{item['tile']}: {item['error']}"
            for item in failures
        ),
        "",
        "METHOD AND LIMITATIONS",
        "Change = November index minus October index.",
        "Only pixels valid in all three bands in both months are compared.",
        "The input Sentinel-2 processor applies its SCL-based pixel mask.",
        "WorldCover 2021 tree cover is a historical reference, not 2026",
        "ground truth or a definitive forest boundary.",
        "Spectral declines do not independently establish degradation,",
        "deforestation, or fire damage.",
        "This is a two-date spectral change analysis, not a trained ML model.",
        "",
        f"Statistics CSV: {summary_csv}",
        f"Tile validation CSV: {tile_csv}",
        f"Change raster directory: {OUTPUT_DIR}",
        "",
        "STATUS: "
        + (
            "COMPLETED WITH FAILURES"
            if failures
            else "COMPLETED"
        ),
    ]

    failure_txt.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
