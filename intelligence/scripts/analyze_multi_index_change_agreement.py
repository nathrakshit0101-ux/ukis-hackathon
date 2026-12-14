
from pathlib import Path
from contextlib import ExitStack
import re
import traceback

import numpy as np
import pandas as pd
import rasterio


BASE_DIR = Path(__file__).resolve().parents[1]

CHANGE_DIR = BASE_DIR / "data" / "processed" / "forest_health"
SENTINEL_DIR = BASE_DIR / "data" / "processed" / "sentinel2"
MASK_DIR = SENTINEL_DIR / "reference_masks"
SCENE_CSV = BASE_DIR / "data" / "interim" / "sentinel2_selected_scenes.csv"

OUTPUT_DIR = CHANGE_DIR / "agreement_maps"
REPORT_DIR = BASE_DIR / "reports"

INDEX_NAMES = ["NDVI", "NDMI", "NBR"]

BLOCK_SIZE = 512
NODATA = 255

CHANGE_PATTERN = re.compile(
    r"^ForestHealthChange_2026-10_to_2026-11_([A-Z0-9]+)_20m\.tif$"
)

CLASS_LABELS = {
    1: "ZERO_INDICES_DECLINED",
    2: "ONE_INDEX_DECLINED",
    3: "TWO_INDICES_DECLINED",
    4: "THREE_INDICES_DECLINED",
}


def same_grid(a, b):
    return (
        a.crs == b.crs
        and a.width == b.width
        and a.height == b.height
        and a.transform == b.transform
    )


def discover_tiles():
    if not CHANGE_DIR.exists():
        raise FileNotFoundError(
            f"Forest-health change directory not found: {CHANGE_DIR}"
        )

    found = {}

    for path in CHANGE_DIR.glob(
        "ForestHealthChange_2026-10_to_2026-11_*_20m.tif"
    ):
        match = CHANGE_PATTERN.match(path.name)

        if match is None:
            continue

        tile = match.group(1)

        if tile in found:
            raise ValueError(
                f"Multiple change rasters found for tile {tile}"
            )

        found[tile] = path

    if not found:
        raise FileNotFoundError(
            "No October-November forest-health change rasters found."
        )

    return dict(sorted(found.items()))


def get_scene_dates():
    if not SCENE_CSV.exists():
        raise FileNotFoundError(
            f"Scene selection file not found: {SCENE_CSV}"
        )

    df = pd.read_csv(SCENE_CSV)

    required = {"tile", "month", "date"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in selected-scene CSV: {sorted(missing)}"
        )

    dates = {}

    for _, row in df.iterrows():
        key = (
            str(row["tile"]).strip(),
            str(row["month"]).strip(),
        )

        if key in dates:
            raise ValueError(
                f"Duplicate selected-scene date record: {key}"
            )

        date = pd.to_datetime(
            row["date"],
            utc=True,
            errors="coerce",
        )

        if pd.isna(date):
            raise ValueError(
                f"Invalid acquisition date for {key}"
            )

        dates[key] = date

    return dates


def get_input_paths(tile, change_path):
    mask_path = (
        MASK_DIR
        / f"WorldCover_2021_tree_cover_reference_{tile}_20m.tif"
    )

    if not change_path.exists():
        raise FileNotFoundError(
            f"Change raster missing: {change_path}"
        )

    if mask_path.exists():
        return change_path, mask_path

    return change_path, None


def process_tile(tile, change_path, scene_dates):
    print("\n" + "=" * 68)
    print(f"MULTI-INDEX CHANGE AGREEMENT: {tile}")
    print("=" * 68)

    change_path, mask_path = get_input_paths(
        tile,
        change_path,
    )

    worldcover_status = (
        "AVAILABLE"
        if mask_path is not None
        else "NOT_AVAILABLE"
    )

    october_date = scene_dates.get((tile, "2026-10"))
    november_date = scene_dates.get((tile, "2026-11"))

    if october_date is None or november_date is None:
        raise ValueError(
            f"Missing October or November acquisition date for {tile}"
        )

    interval_days = (
        november_date - october_date
    ).total_seconds() / 86400

    if interval_days <= 0:
        raise ValueError(
            f"Invalid acquisition order for {tile}"
        )

    output_path = (
        OUTPUT_DIR
        / f"MultiIndexChangeAgreement_2026-10_to_2026-11_{tile}_20m.tif"
    )

    counts_all = {
        category: 0 for category in CLASS_LABELS
    }

    counts_tree = {
        category: 0 for category in CLASS_LABELS
    }

    total_pixels = 0
    valid_pixels = 0
    tree_reference_pixels = 0
    valid_tree_pixels = 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:

        change_ds = stack.enter_context(
            rasterio.open(change_path)
        )

        mask_ds = None

        if mask_path is not None:
            mask_ds = stack.enter_context(
                rasterio.open(mask_path)
            )

        if change_ds.count != 3:
            raise ValueError(
                f"{tile}: expected 3 change bands, "
                f"found {change_ds.count}"
            )

        if change_ds.crs is None:
            raise ValueError(
                f"{tile}: missing CRS"
            )

        if mask_ds is not None:

            if mask_ds.count < 2:
                raise ValueError(
                    f"{tile}: WorldCover mask requires 2 bands"
                )

            if not same_grid(change_ds, mask_ds):
                raise ValueError(
                    f"{tile}: WorldCover and change raster grids differ"
                )

        pixel_area_m2 = abs(
            change_ds.transform.a * change_ds.transform.e
            - change_ds.transform.b * change_ds.transform.d
        )

        if pixel_area_m2 <= 0:
            raise ValueError(
                f"{tile}: invalid pixel area"
            )

        pixel_area_ha = pixel_area_m2 / 10000.0
        crs_string = str(change_ds.crs)

        profile = change_ds.profile.copy()

        profile.update(
            driver="GTiff",
            count=2,
            dtype="uint8",
            nodata=NODATA,
            compress="deflate",
            predictor=2,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            BIGTIFF="IF_SAFER",
        )

        with rasterio.open(
            output_path,
            "w",
            **profile,
        ) as out_ds:

            out_ds.set_band_description(
                1,
                "Multi-index decline agreement across all valid pixels",
            )

            out_ds.set_band_description(
                2,
                "Agreement within WorldCover 2021 tree-cover reference; "
                "NoData if reference unavailable",
            )

            out_ds.update_tags(
                tile=tile,
                comparison_period="2026-10_to_2026-11",
                worldcover_reference_status=worldcover_status,
                classification_method=(
                    "Count of negative changes among NDVI, NDMI and NBR"
                ),
                class_1=CLASS_LABELS[1],
                class_2=CLASS_LABELS[2],
                class_3=CLASS_LABELS[3],
                class_4=CLASS_LABELS[4],
                nodata_semantics="255=NoData; 0=outside reference population",
            )

            for row in range(
                0,
                change_ds.height,
                BLOCK_SIZE,
            ):

                for col in range(
                    0,
                    change_ds.width,
                    BLOCK_SIZE,
                ):

                    height = min(
                        BLOCK_SIZE,
                        change_ds.height - row,
                    )

                    width = min(
                        BLOCK_SIZE,
                        change_ds.width - col,
                    )

                    window = rasterio.windows.Window(
                        col,
                        row,
                        width,
                        height,
                    )

                    change_masked = change_ds.read(
                        window=window,
                        masked=True,
                    )

                    change_data = np.asarray(
                        change_masked.filled(np.nan),
                        dtype=np.float32,
                    )

                    valid = (
                        np.all(
                            np.isfinite(change_data),
                            axis=0,
                        )
                        & np.all(
                            np.abs(change_data) <= 2.01,
                            axis=0,
                        )
                    )

                    total_pixels += height * width
                    valid_pixels += int(valid.sum())

                    negative_count = np.sum(
                        change_data < 0,
                        axis=0,
                    )

                    # Band 1:
                    # 1-4 = classification
                    # 255 = invalid comparison pixel

                    agreement_all = np.full(
                        (height, width),
                        NODATA,
                        dtype=np.uint8,
                    )

                    agreement_all[valid] = (
                        negative_count[valid] + 1
                    ).astype(np.uint8)

                    out_ds.write(
                        agreement_all,
                        1,
                        window=window,
                    )

                    # Band 2:
                    # 1-4 = tree-reference classification
                    # 0 = valid comparison pixel outside tree reference
                    # 255 = NoData or unavailable reference

                    agreement_tree = np.full(
                        (height, width),
                        NODATA,
                        dtype=np.uint8,
                    )

                    if mask_ds is not None:

                        tree = mask_ds.read(
                            1,
                            window=window,
                        )

                        coverage = mask_ds.read(
                            2,
                            window=window,
                        )

                        valid_reference = (
                            (coverage == 1)
                            & np.isin(tree, [0, 1])
                        )

                        tree_reference = (
                            valid_reference
                            & (tree == 1)
                        )

                        tree_reference_pixels += int(
                            tree_reference.sum()
                        )

                        valid_tree = (
                            valid
                            & tree_reference
                        )

                        valid_tree_pixels += int(
                            valid_tree.sum()
                        )

                        # Valid comparison pixels outside
                        # the tree-cover reference receive 0.
                        agreement_tree[valid] = 0

                        agreement_tree[valid_tree] = (
                            negative_count[valid_tree] + 1
                        ).astype(np.uint8)

                        for category in CLASS_LABELS:

                            counts_tree[category] += int(
                                np.count_nonzero(
                                    agreement_tree == category
                                )
                            )

                    out_ds.write(
                        agreement_tree,
                        2,
                        window=window,
                    )

                    for category in CLASS_LABELS:

                        counts_all[category] += int(
                            np.count_nonzero(
                                agreement_all == category
                            )
                        )

                print(
                    f"  Processed rows "
                    f"{min(row + BLOCK_SIZE, change_ds.height)}"
                    f"/{change_ds.height}",
                    end="\r",
                )

    # Independent accounting checks.

    if sum(counts_all.values()) != valid_pixels:
        raise RuntimeError(
            f"{tile}: all-pixel class counts do not match valid pixels"
        )

    if mask_path is not None:

        if sum(counts_tree.values()) != valid_tree_pixels:
            raise RuntimeError(
                f"{tile}: tree-cover class counts do not match "
                "valid tree pixels"
            )

        if valid_tree_pixels > valid_pixels:
            raise RuntimeError(
                f"{tile}: valid tree pixels exceed all valid pixels"
            )

        if tree_reference_pixels > total_pixels:
            raise RuntimeError(
                f"{tile}: tree-reference pixels exceed total pixels"
            )

    rows = []

    populations = [
        (
            "ALL_VALID_PIXELS",
            counts_all,
            valid_pixels,
        )
    ]

    if mask_path is not None:
        populations.append(
            (
                "WORLDcover_2021_TREE_COVER_REFERENCE",
                counts_tree,
                valid_tree_pixels,
            )
        )

    for population, counts, denominator in populations:

        for category, label in CLASS_LABELS.items():

            count = counts[category]

            rows.append({
                "tile": tile,
                "comparison_period": "2026-10_to_2026-11",
                "october_acquisition_utc": october_date.isoformat(),
                "november_acquisition_utc": november_date.isoformat(),
                "acquisition_interval_days": round(
                    interval_days,
                    3,
                ),
                "worldcover_reference_status": worldcover_status,
                "population": population,
                "agreement_class": category,
                "agreement_label": label,
                "pixel_count": count,
                "area_hectares": round(
                    count * pixel_area_ha,
                    4,
                ),
                "percentage_of_population": (
                    round(
                        count / denominator * 100,
                        4,
                    )
                    if denominator
                    else np.nan
                ),
                "pixel_area_m2": pixel_area_m2,
            })

    summary = {
        "tile": tile,
        "october_acquisition_utc": october_date.isoformat(),
        "november_acquisition_utc": november_date.isoformat(),
        "acquisition_interval_days": round(
            interval_days,
            3,
        ),
        "crs": crs_string,
        "pixel_area_m2": pixel_area_m2,
        "total_pixels": total_pixels,
        "valid_comparison_pixels": valid_pixels,
        "worldcover_reference_status": worldcover_status,
        "tree_reference_pixels": (
            tree_reference_pixels
            if mask_path is not None
            else np.nan
        ),
        "valid_tree_reference_pixels": (
            valid_tree_pixels
            if mask_path is not None
            else np.nan
        ),
        "all_class_counts_sum": sum(counts_all.values()),
        "tree_class_counts_sum": (
            sum(counts_tree.values())
            if mask_path is not None
            else np.nan
        ),
        "all_three_declined_pixels": counts_all[4],
        "all_three_declined_tree_pixels": (
            counts_tree[4]
            if mask_path is not None
            else np.nan
        ),
        "all_three_declined_tree_percent": (
            counts_tree[4] / valid_tree_pixels * 100
            if mask_path is not None and valid_tree_pixels
            else np.nan
        ),
        "output_raster": output_path.name,
        "validation": "PASS",
    }

    print(f"\nSaved: {output_path.name}")
    print(f"Valid comparison pixels: {valid_pixels:,}")
    print(f"WorldCover reference: {worldcover_status}")

    if mask_path is not None:
        print(
            f"Valid tree-reference pixels: {valid_tree_pixels:,}"
        )
        print(
            "All-three-declined tree-reference pixels: "
            f"{counts_tree[4]:,}"
        )
    else:
        print(
            "Tree-reference classification: NOT AVAILABLE"
        )

    return rows, summary


def main():
    print("=" * 68)
    print("VANDRISHTI AI - MULTI-INDEX CHANGE AGREEMENT ANALYSIS")
    print("=" * 68)

    found = discover_tiles()
    scene_dates = get_scene_dates()

    tiles = list(found.keys())

    print(f"Change rasters discovered: {len(tiles)}")
    print("Tiles:", ", ".join(tiles))

    all_rows = []
    tile_summaries = []
    failures = []

    for tile, change_path in found.items():

        try:
            rows, summary = process_tile(
                tile,
                change_path,
                scene_dates,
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

    if all_rows:

        summary_path = (
            CHANGE_DIR
            / "multi_index_change_agreement_statistics.csv"
        )

        pd.DataFrame(all_rows).to_csv(
            summary_path,
            index=False,
        )

    if tile_summaries:

        tile_path = (
            CHANGE_DIR
            / "multi_index_change_agreement_tile_validation.csv"
        )

        pd.DataFrame(tile_summaries).to_csv(
            tile_path,
            index=False,
        )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        REPORT_DIR
        / "multi_index_change_agreement_validation.txt"
    )

    available_masks = sum(
        item["worldcover_reference_status"] == "AVAILABLE"
        for item in tile_summaries
    )

    unavailable_masks = sum(
        item["worldcover_reference_status"] == "NOT_AVAILABLE"
        for item in tile_summaries
    )

    lines = [
        "=" * 68,
        "VANDRISHTI AI - MULTI-INDEX CHANGE AGREEMENT REPORT",
        "=" * 68,
        "",
        f"Tiles discovered: {len(tiles)}",
        f"Successfully processed: {len(tile_summaries)}",
        f"Failed: {len(failures)}",
        f"WorldCover available: {available_masks}",
        f"WorldCover unavailable: {unavailable_masks}",
        "",
        "AGREEMENT CLASS DEFINITIONS",
        "1 = Zero indices declined",
        "2 = One index declined",
        "3 = Two indices declined",
        "4 = All three indices declined",
        "255 = NoData",
        "",
        "BAND DEFINITIONS",
        "Band 1: all valid comparison pixels.",
        "Band 2: valid WorldCover tree-cover reference pixels.",
        "Band 2 is entirely NoData where WorldCover is unavailable.",
        "",
        "SUCCESSFULLY PROCESSED TILES",
    ]

    for item in tile_summaries:

        lines.append(
            f"{item['tile']}: "
            f"{item['valid_comparison_pixels']:,} valid pixels; "
            f"WorldCover={item['worldcover_reference_status']}; "
            f"interval={item['acquisition_interval_days']} days; "
            f"validation={item['validation']}"
        )

        if item["worldcover_reference_status"] == "AVAILABLE":

            lines.append(
                f"  Valid tree-reference pixels: "
                f"{item['valid_tree_reference_pixels']:,}; "
                f"all-three-declined: "
                f"{item['all_three_declined_tree_pixels']:,}"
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
        "METHOD",
        "Each valid pixel is classified by the number of negative",
        "spectral changes among NDVI, NDMI and NBR.",
        "Change values are November minus October.",
        "Class 4 means all three indices declined.",
        "Pixel areas are calculated from the raster affine transform.",
        "",
        "LIMITATIONS",
        "Negative spectral change is not proof of forest degradation,",
        "deforestation, fire damage or tree mortality.",
        "WorldCover 2021 is a historical land-cover reference, not",
        "2026 ground truth or a definitive forest boundary.",
        "Tiles without WorldCover have no tree-reference classification.",
        "Acquisition intervals vary by tile.",
        "Seasonality, illumination, atmosphere, terrain and residual",
        "cloud or shadow effects may influence spectral differences.",
        "Class 4 is not a risk score.",
        "This analysis is not a trained or ground-validated ML model.",
        "",
        "OUTPUT DIRECTORY",
        str(OUTPUT_DIR),
        "",
        "STATISTICS CSV",
        str(CHANGE_DIR / "multi_index_change_agreement_statistics.csv"),
        "",
        "TILE VALIDATION CSV",
        str(CHANGE_DIR / "multi_index_change_agreement_tile_validation.csv"),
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
