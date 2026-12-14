
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage


BASE_DIR = Path(__file__).resolve().parents[1]

AGREEMENT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "forest_health"
    / "agreement_maps"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "forest_health"
    / "connected_patches"
)

REPORT_DIR = BASE_DIR / "reports"

AGREEMENT_PATTERN = re.compile(
    r"^MultiIndexChangeAgreement_2026-10_to_2026-11_"
    r"([A-Z0-9]+)_20m\.tif$"
)

STRUCTURE_4 = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.uint8,
)


def discover_tiles():
    if not AGREEMENT_DIR.exists():
        raise FileNotFoundError(
            f"Agreement directory not found: {AGREEMENT_DIR}"
        )

    found = {}

    for path in AGREEMENT_DIR.glob(
        "MultiIndexChangeAgreement_2026-10_to_2026-11_*_20m.tif"
    ):
        match = AGREEMENT_PATTERN.match(path.name)

        if match is None:
            continue

        tile = match.group(1)

        if tile in found:
            raise ValueError(
                f"Multiple agreement rasters found for {tile}"
            )

        found[tile] = path

    if not found:
        raise FileNotFoundError(
            "No October-November multi-index agreement rasters found."
        )

    return dict(sorted(found.items()))


def process_tile(tile, source):
    print(f"\nProcessing {tile}...")

    label_path = (
        OUTPUT_DIR
        / f"FourNeighbour_ThreeIndexDecline_PatchLabels_{tile}_20m.tif"
    )

    csv_path = (
        OUTPUT_DIR
        / f"four_neighbour_patches_{tile}.csv"
    )

    with rasterio.open(source) as src:

        if src.count < 2:
            raise ValueError(
                f"{tile}: agreement raster must contain two bands"
            )

        if src.crs is None:
            raise ValueError(
                f"{tile}: agreement raster has no CRS"
            )

        if src.nodata != 255:
            raise ValueError(
                f"{tile}: expected agreement NoData=255, "
                f"found {src.nodata}"
            )

        worldcover_status = src.tags().get(
            "worldcover_reference_status",
            "UNKNOWN",
        )

        agreement = src.read(2)

        # Only class 4 in band 2 is eligible:
        # all three indices declined within the
        # WorldCover 2021 tree-cover reference.
        #
        # Band 2 is entirely NoData for tiles where
        # the WorldCover reference is unavailable.

        candidate_mask = agreement == 4

        candidate_pixels = int(
            np.count_nonzero(candidate_mask)
        )

        labels, patch_count = ndimage.label(
            candidate_mask,
            structure=STRUCTURE_4,
        )

        if patch_count > np.iinfo(np.uint32).max:
            raise OverflowError(
                f"{tile}: patch count exceeds uint32 capacity"
            )

        labels = labels.astype(
            np.uint32,
            copy=False,
        )

        pixel_area_m2 = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        )

        if pixel_area_m2 <= 0:
            raise ValueError(
                f"{tile}: invalid pixel area"
            )

        pixel_area_ha = pixel_area_m2 / 10000.0

        counts = np.bincount(
            labels.ravel(),
            minlength=patch_count + 1,
        )

        pixel_counts = counts[1:]

        patch_table = pd.DataFrame({
            "tile": tile,
            "patch_id": np.arange(
                1,
                patch_count + 1,
                dtype=np.uint32,
            ),
            "pixel_count": pixel_counts,
            "area_hectares": pixel_counts * pixel_area_ha,
            "connectivity": "4_NEIGHBOUR",
            "signal": "THREE_INDEX_SIMULTANEOUS_DECLINE",
            "worldcover_reference_status": worldcover_status,
        })

        # Independent pixel accounting checks.

        labelled_pixels = int(
            np.count_nonzero(labels)
        )

        accounted_pixels = int(
            patch_table["pixel_count"].sum()
        )

        if not (
            candidate_pixels
            == labelled_pixels
            == accounted_pixels
        ):
            raise RuntimeError(
                f"{tile}: pixel accounting validation failed"
            )

        if patch_table["patch_id"].duplicated().any():
            raise RuntimeError(
                f"{tile}: duplicate patch IDs detected"
            )

        if patch_count and (
            int(patch_table["pixel_count"].min()) < 1
        ):
            raise RuntimeError(
                f"{tile}: invalid zero-pixel patch detected"
            )

        largest_ha = (
            float(patch_table["area_hectares"].max())
            if patch_count
            else 0.0
        )

        median_ha = (
            float(patch_table["area_hectares"].median())
            if patch_count
            else 0.0
        )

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
            label_path,
            "w",
            **profile,
        ) as dst:

            dst.write(
                labels,
                1,
            )

            dst.set_band_description(
                1,
                "Four-neighbour connected patch ID for "
                "three-index decline candidates",
            )

            dst.update_tags(
                tile=tile,
                connectivity="FOUR_NEIGHBOUR",
                signal="THREE_INDEX_SIMULTANEOUS_DECLINE",
                source_band="2",
                source_class="4",
                worldcover_reference_status=worldcover_status,
                interpretation=(
                    "Spectral-change candidates, not confirmed damage"
                ),
            )

        patch_table.to_csv(
            csv_path,
            index=False,
        )

        summary = {
            "tile": tile,
            "three_index_decline_pixels": candidate_pixels,
            "four_neighbour_patch_count": int(patch_count),
            "total_area_hectares": (
                candidate_pixels * pixel_area_ha
            ),
            "median_patch_area_hectares": median_ha,
            "largest_patch_area_hectares": largest_ha,
            "worldcover_reference_status": worldcover_status,
            "pixel_accounting": "PASS",
            "connectivity": "4_NEIGHBOUR",
            "output_raster": label_path.name,
            "output_csv": csv_path.name,
        }

    print(
        f"  WorldCover: {worldcover_status} | "
        f"Pixels: {candidate_pixels:,} | "
        f"Patches: {patch_count:,} | "
        f"Largest: {largest_ha:,.2f} ha | PASS"
    )

    return summary, patch_table


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summaries = []
    successful_patch_tables = []
    failures = []

    print("=" * 68)
    print("VANDRISHTI AI - FOUR-NEIGHBOUR PATCH LABELS")
    print("=" * 68)

    discovered = discover_tiles()

    print(f"Agreement rasters discovered: {len(discovered)}")
    print("Tiles:", ", ".join(discovered.keys()))

    for tile, source in discovered.items():

        try:
            summary, patch_table = process_tile(
                tile,
                source,
            )

            summaries.append(summary)
            successful_patch_tables.append(patch_table)

        except Exception as exc:

            failures.append({
                "tile": tile,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })

            print(
                f"  FAILED: {type(exc).__name__}: {exc}"
            )

    if summaries:

        pd.DataFrame(summaries).to_csv(
            OUTPUT_DIR / "four_neighbour_patch_summary.csv",
            index=False,
        )

    if successful_patch_tables:

        pd.concat(
            successful_patch_tables,
            ignore_index=True,
        ).to_csv(
            OUTPUT_DIR / "all_tiles_four_neighbour_patches.csv",
            index=False,
        )

    total_patches = sum(
        item["four_neighbour_patch_count"]
        for item in summaries
    )

    total_candidate_pixels = sum(
        item["three_index_decline_pixels"]
        for item in summaries
    )

    total_candidate_area = sum(
        item["total_area_hectares"]
        for item in summaries
    )

    report = [
        "=" * 68,
        "FOUR-NEIGHBOUR PATCH LABEL VALIDATION",
        "=" * 68,
        f"Tiles discovered: {len(discovered)}",
        f"Successful tiles: {len(summaries)}",
        f"Failed tiles: {len(failures)}",
        f"Total four-neighbour patches: {total_patches:,}",
        f"Total candidate pixels: {total_candidate_pixels:,}",
        f"Total candidate area: {total_candidate_area:,.4f} ha",
        "",
        "SUCCESSFUL TILES",
    ]

    for item in summaries:

        report.append(
            f"{item['tile']}: "
            f"{item['four_neighbour_patch_count']:,} patches; "
            f"{item['three_index_decline_pixels']:,} pixels; "
            f"largest={item['largest_patch_area_hectares']:,.2f} ha; "
            f"WorldCover={item['worldcover_reference_status']}; "
            f"{item['pixel_accounting']}"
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
        "METHOD",
        "Source: Multi-index change agreement raster, band 2.",
        "Candidate class: 4 (all three indices declined).",
        "Connectivity: FOUR-NEIGHBOUR.",
        "Each connected component receives a tile-local patch ID.",
        "Only WorldCover tree-reference pixels are labelled.",
        "Tiles without WorldCover have zero eligible pixels.",
        "",
        "INTERPRETATION AND LIMITATIONS",
        "The signal represents simultaneous negative change in",
        "NDVI, NDMI and NBR within the historical tree-cover reference.",
        "It does not confirm forest degradation, deforestation,",
        "fire damage or tree mortality.",
        "WorldCover 2021 is a historical reference, not 2026 ground truth.",
        "Patch IDs are unique only within each tile.",
        "The combined CSV must use tile and patch_id together as its key.",
        "",
        "OUTPUT DIRECTORY",
        str(OUTPUT_DIR),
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
        / "four_neighbour_patch_label_validation.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
