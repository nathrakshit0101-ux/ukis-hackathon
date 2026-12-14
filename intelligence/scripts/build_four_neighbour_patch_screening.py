
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage


BASE_DIR = Path(__file__).resolve().parents[1]

PATCH_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "forest_health"
    / "connected_patches"
)

REPORT_DIR = BASE_DIR / "reports"

PATCH_PATTERN = re.compile(
    r"^four_neighbour_patches_([A-Z0-9]+)\.csv$"
)

MIN_AREA_HA = 100.0
MIN_FILL_RATIO = 0.25
MAX_ASPECT_RATIO = 3.0


def discover_tiles():
    if not PATCH_DIR.exists():
        raise FileNotFoundError(
            f"Patch directory not found: {PATCH_DIR}"
        )

    found = {}

    for csv_path in PATCH_DIR.glob(
        "four_neighbour_patches_*.csv"
    ):
        match = PATCH_PATTERN.match(csv_path.name)

        if match is None:
            continue

        tile = match.group(1)

        if tile in found:
            raise ValueError(
                f"Multiple patch CSV files found for {tile}"
            )

        raster_path = (
            PATCH_DIR
            / f"FourNeighbour_ThreeIndexDecline_PatchLabels_{tile}_20m.tif"
        )

        found[tile] = {
            "csv": csv_path,
            "raster": raster_path,
        }

    if not found:
        raise FileNotFoundError(
            "No four-neighbour patch CSV files were discovered."
        )

    return dict(sorted(found.items()))


def process_tile(tile, csv_path, raster_path):
    print(f"\nScreening {tile}...")

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Patch CSV missing: {csv_path}"
        )

    if not raster_path.exists():
        raise FileNotFoundError(
            f"Patch label raster missing: {raster_path}"
        )

    patch_table = pd.read_csv(csv_path)

    required_columns = {
        "tile",
        "patch_id",
        "pixel_count",
        "area_hectares",
        "connectivity",
        "signal",
        "worldcover_reference_status",
    }

    missing = required_columns - set(patch_table.columns)

    if missing:
        raise ValueError(
            f"{tile}: missing patch CSV columns: {sorted(missing)}"
        )

    if not patch_table.empty:

        if not (patch_table["tile"] == tile).all():
            raise ValueError(
                f"{tile}: patch CSV contains another tile identifier"
            )

        if patch_table["patch_id"].duplicated().any():
            raise RuntimeError(
                f"{tile}: duplicate patch IDs detected"
            )

        if not (
            patch_table["connectivity"] == "4_NEIGHBOUR"
        ).all():
            raise ValueError(
                f"{tile}: unexpected connectivity in patch CSV"
            )

        if not (
            patch_table["signal"]
            == "THREE_INDEX_SIMULTANEOUS_DECLINE"
        ).all():
            raise ValueError(
                f"{tile}: unexpected signal in patch CSV"
            )

        patch_ids = patch_table["patch_id"].to_numpy(
            dtype=np.int64
        )

        if not np.array_equal(
            patch_ids,
            np.arange(1, len(patch_table) + 1),
        ):
            raise RuntimeError(
                f"{tile}: patch IDs are not consecutive from 1"
            )

        pixel_counts = patch_table["pixel_count"].to_numpy(
            dtype=np.int64
        )

        if (pixel_counts <= 0).any():
            raise RuntimeError(
                f"{tile}: non-positive patch pixel count detected"
            )

        if not np.isfinite(
            patch_table[
                ["area_hectares"]
            ].to_numpy(dtype=np.float64)
        ).all():
            raise RuntimeError(
                f"{tile}: non-finite patch area detected"
            )

        if (patch_table["area_hectares"] <= 0).any():
            raise RuntimeError(
                f"{tile}: non-positive patch area detected"
            )

        reference_values = (
            patch_table["worldcover_reference_status"]
            .dropna()
            .unique()
        )

        if len(reference_values) > 1:
            raise RuntimeError(
                f"{tile}: inconsistent WorldCover status in patch CSV"
            )

        worldcover_status = (
            str(reference_values[0])
            if len(reference_values)
            else "UNKNOWN"
        )

    else:
        pixel_counts = np.array([], dtype=np.int64)

        worldcover_status = "UNKNOWN"

    with rasterio.open(raster_path) as src:

        if src.count != 1:
            raise RuntimeError(
                f"{tile}: expected one-band patch-label raster"
            )

        if src.crs is None:
            raise RuntimeError(
                f"{tile}: patch raster has no CRS"
            )

        labels = src.read(1)

        raster_worldcover_status = src.tags().get(
            "worldcover_reference_status",
            "UNKNOWN",
        )

        if (
            worldcover_status != "UNKNOWN"
            and raster_worldcover_status != worldcover_status
        ):
            raise RuntimeError(
                f"{tile}: WorldCover status differs between "
                "patch CSV and raster metadata"
            )

        if worldcover_status == "UNKNOWN":
            worldcover_status = raster_worldcover_status

        raster_patch_count = int(labels.max())

        if raster_patch_count != len(patch_table):
            raise RuntimeError(
                f"{tile}: raster maximum label "
                f"({raster_patch_count}) differs from CSV "
                f"patch count ({len(patch_table)})"
            )

        if not np.isin(
            labels,
            np.arange(
                0,
                len(patch_table) + 1,
                dtype=np.uint32,
            ),
        ).all():
            raise RuntimeError(
                f"{tile}: unexpected label values in raster"
            )

        if raster_patch_count > 0:

            objects = ndimage.find_objects(
                labels,
                max_label=raster_patch_count,
            )

            if len(objects) != raster_patch_count:
                raise RuntimeError(
                    f"{tile}: raster object count mismatch"
                )

            fill_ratios = np.zeros(
                raster_patch_count,
                dtype=np.float64,
            )

            aspect_ratios = np.zeros(
                raster_patch_count,
                dtype=np.float64,
            )

            bbox_rows = np.zeros(
                raster_patch_count,
                dtype=np.int32,
            )

            bbox_cols = np.zeros(
                raster_patch_count,
                dtype=np.int32,
            )

            for index, slices in enumerate(objects):

                if slices is None:
                    raise RuntimeError(
                        f"{tile}: missing bounding box for "
                        f"patch {index + 1}"
                    )

                row_slice, col_slice = slices

                height = (
                    row_slice.stop - row_slice.start
                )

                width = (
                    col_slice.stop - col_slice.start
                )

                if height <= 0 or width <= 0:
                    raise RuntimeError(
                        f"{tile}: invalid bounding box for "
                        f"patch {index + 1}"
                    )

                bbox_area = height * width

                bbox_rows[index] = height
                bbox_cols[index] = width

                fill_ratios[index] = (
                    pixel_counts[index] / bbox_area
                )

                aspect_ratios[index] = (
                    max(height, width) / min(height, width)
                )

        else:

            if np.count_nonzero(labels):
                raise RuntimeError(
                    f"{tile}: unexpected non-zero labels"
                )

            fill_ratios = np.array([], dtype=np.float64)
            aspect_ratios = np.array([], dtype=np.float64)
            bbox_rows = np.array([], dtype=np.int32)
            bbox_cols = np.array([], dtype=np.int32)

        raster_counts = np.bincount(
            labels.ravel().astype(np.int64),
            minlength=raster_patch_count + 1,
        )[1:]

        if not np.array_equal(
            raster_counts,
            pixel_counts,
        ):
            raise RuntimeError(
                f"{tile}: raster and CSV patch pixel counts differ"
            )

        pixel_area_m2 = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        )

        if pixel_area_m2 <= 0:
            raise RuntimeError(
                f"{tile}: invalid raster pixel area"
            )

        expected_area_ha = (
            pixel_counts * pixel_area_m2 / 10000.0
        )

        if not np.allclose(
            expected_area_ha,
            patch_table["area_hectares"].to_numpy(
                dtype=np.float64
            ),
            rtol=1e-5,
            atol=1e-5,
        ):
            raise RuntimeError(
                f"{tile}: patch area differs from raster pixel area"
            )

    patch_table["bbox_height_pixels"] = bbox_rows
    patch_table["bbox_width_pixels"] = bbox_cols
    patch_table["bbox_fill_ratio"] = fill_ratios
    patch_table["aspect_ratio"] = aspect_ratios

    large = (
        patch_table["area_hectares"] >= MIN_AREA_HA
    )

    compact = (
        large
        & (patch_table["bbox_fill_ratio"] >= MIN_FILL_RATIO)
        & (patch_table["aspect_ratio"] <= MAX_ASPECT_RATIO)
    )

    patch_table["screening_category"] = np.select(
        [
            compact,
            large,
        ],
        [
            "LARGE_COMPACT",
            "LARGE_IRREGULAR",
        ],
        default="REVIEW",
    )

    patch_table["minimum_area_threshold_ha"] = MIN_AREA_HA
    patch_table["minimum_fill_ratio"] = MIN_FILL_RATIO
    patch_table["maximum_aspect_ratio"] = MAX_ASPECT_RATIO
    patch_table["screening_connectivity"] = "4_NEIGHBOUR"

    patch_table["worldcover_reference_status"] = (
        worldcover_status
    )

    if not np.isfinite(
        patch_table[
            ["bbox_fill_ratio", "aspect_ratio"]
        ].to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(
            f"{tile}: non-finite shape metrics detected"
        )

    if (
        (patch_table["bbox_fill_ratio"] <= 0).any()
        or (patch_table["bbox_fill_ratio"] > 1).any()
        or (patch_table["aspect_ratio"] < 1).any()
    ):
        raise RuntimeError(
            f"{tile}: shape metric range validation failed"
        )

    category_counts = (
        patch_table["screening_category"]
        .value_counts()
        .to_dict()
    )

    large_compact = category_counts.get(
        "LARGE_COMPACT",
        0,
    )

    large_irregular = category_counts.get(
        "LARGE_IRREGULAR",
        0,
    )

    review = category_counts.get(
        "REVIEW",
        0,
    )

    summary = {
        "tile": tile,
        "patch_count": len(patch_table),
        "large_compact": large_compact,
        "large_irregular": large_irregular,
        "review": review,
        "large_patch_count": (
            large_compact + large_irregular
        ),
        "worldcover_reference_status": worldcover_status,
        "status": "PASS",
    }

    print(
        f"  WorldCover: {worldcover_status} | "
        f"Patches: {len(patch_table):,} | "
        f"Compact: {large_compact:,} | "
        f"Irregular: {large_irregular:,} | "
        f"Review: {review:,} | PASS"
    )

    return patch_table, summary


def main():
    PATCH_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_tables = []
    tile_summaries = []
    failures = []

    print("=" * 68)
    print("VANDRISHTI AI - FOUR-NEIGHBOUR PATCH SCREENING")
    print("=" * 68)

    discovered = discover_tiles()

    print(f"Patch CSV files discovered: {len(discovered)}")
    print("Tiles:", ", ".join(discovered.keys()))

    for tile, paths in discovered.items():

        try:
            patch_table, summary = process_tile(
                tile,
                paths["csv"],
                paths["raster"],
            )

            all_tables.append(patch_table)
            tile_summaries.append(summary)

        except Exception as exc:

            failures.append({
                "tile": tile,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })

            print(
                f"  FAILED: {type(exc).__name__}: {exc}"
            )

    if all_tables:

        combined = pd.concat(
            all_tables,
            ignore_index=True,
        )

        combined_path = (
            PATCH_DIR / "four_neighbour_patch_screening.csv"
        )

        combined.to_csv(
            combined_path,
            index=False,
        )

        summary = pd.DataFrame(tile_summaries)

        summary.to_csv(
            PATCH_DIR / "four_neighbour_screening_summary.csv",
            index=False,
        )

        if not combined.empty:

            category_summary = (
                combined.groupby("screening_category")
                .agg(
                    patch_count=("patch_id", "count"),
                    total_area_hectares=(
                        "area_hectares",
                        "sum",
                    ),
                )
                .reset_index()
            )

        else:

            category_summary = pd.DataFrame(
                columns=[
                    "screening_category",
                    "patch_count",
                    "total_area_hectares",
                ]
            )

        category_summary.to_csv(
            PATCH_DIR / "four_neighbour_screening_categories.csv",
            index=False,
        )

    total_patches = sum(
        item["patch_count"]
        for item in tile_summaries
    )

    total_compact = sum(
        item["large_compact"]
        for item in tile_summaries
    )

    total_irregular = sum(
        item["large_irregular"]
        for item in tile_summaries
    )

    total_review = sum(
        item["review"]
        for item in tile_summaries
    )

    total_large = (
        total_compact + total_irregular
    )

    report = [
        "=" * 68,
        "FOUR-NEIGHBOUR PATCH SCREENING VALIDATION",
        "=" * 68,
        f"Tiles discovered: {len(discovered)}",
        f"Successful tiles: {len(tile_summaries)}",
        f"Failed tiles: {len(failures)}",
        f"Total patches screened: {total_patches:,}",
        f"Large compact: {total_compact:,}",
        f"Large irregular: {total_irregular:,}",
        f"Large candidate patches: {total_large:,}",
        f"Review: {total_review:,}",
        f"Minimum large-patch area: {MIN_AREA_HA} ha",
        f"Minimum fill ratio: {MIN_FILL_RATIO}",
        f"Maximum aspect ratio: {MAX_ASPECT_RATIO}",
        "",
        "SUCCESSFUL TILES",
    ]

    for item in tile_summaries:

        report.append(
            f"{item['tile']}: "
            f"{item['patch_count']:,} patches; "
            f"compact={item['large_compact']:,}; "
            f"irregular={item['large_irregular']:,}; "
            f"review={item['review']:,}; "
            f"WorldCover={item['worldcover_reference_status']}; "
            f"{item['status']}"
        )

    report.extend([
        "",
        "FAILURES",
    ])

    if failures:

        for item in failures:
            report.append(
                f"{item['tile']}: {item['error']}"
            )

    else:
        report.append("None")

    report.extend([
        "",
        "SCREENING METHOD",
        "Minimum area: 100 hectares.",
        "Minimum bounding-box fill ratio: 0.25.",
        "Maximum bounding-box aspect ratio: 3.0.",
        "Large compact: all three thresholds satisfied.",
        "Large irregular: area threshold satisfied, but at least",
        "one shape threshold not satisfied.",
        "Review: area below 100 hectares.",
        "",
        "INTERPRETATION",
        "These are candidate spectral-change patches, not confirmed",
        "forest damage, deforestation, fire damage or tree mortality.",
        "Only patches within the available WorldCover 2021 tree-cover",
        "reference are included in this screening.",
        "Tiles without WorldCover do not contribute candidate patches.",
        "WorldCover 2021 is historical reference data, not 2026 ground truth.",
        "",
        "OUTPUT DIRECTORY",
        str(PATCH_DIR),
        "",
        "STATUS: "
        + (
            "COMPLETED WITH FAILURES"
            if failures
            else "COMPLETED"
        ),
    ])

    report_path = (
        REPORT_DIR
        / "four_neighbour_patch_screening_validation.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
