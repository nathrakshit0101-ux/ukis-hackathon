
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    BASE_DIR / "data" / "processed" / "forest_health"
    / "connected_patches"
)

OUTPUT_DIR = INPUT_DIR
REPORT_DIR = BASE_DIR / "reports"

TILES = [
    "43RGN", "43RGP", "43RGQ",
    "44RKT", "44RLS", "44RLU",
]

MIN_LARGE_AREA_HA = 100.0
MIN_COMPACT_FILL_RATIO = 0.25
MAX_COMPACT_ASPECT_RATIO = 3.0


def process_tile(tile):
    path = INPUT_DIR / f"ThreeIndexDecline_PatchLabels_{tile}_20m.tif"

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        labels = src.read(1)

        height, width = labels.shape

        max_label = int(labels.max())

        if max_label == 0:
            return []

        counts = np.bincount(
            labels.ravel(),
            minlength=max_label + 1,
        )

        patch_ids = np.flatnonzero(counts[1:]) + 1

        # Find each patch's bounding rectangle.
        objects = ndimage_find_objects(labels, max_label)

        # Calculate centroid coordinates efficiently, row by row.
        row_sums = np.zeros(max_label + 1, dtype=np.float64)
        col_sums = np.zeros(max_label + 1, dtype=np.float64)

        for row_index in range(height):
            row_labels = labels[row_index]
            present = row_labels > 0

            if not np.any(present):
                continue

            row_ids = row_labels[present]

            row_counts = np.bincount(
                row_ids,
                minlength=max_label + 1,
            )

            row_sums += row_counts * row_index

            col_sums += np.bincount(
                row_ids,
                weights=np.flatnonzero(present),
                minlength=max_label + 1,
            )

        pixel_area_ha = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        ) / 10000.0

        pixel_width_m = abs(src.transform.a)
        pixel_height_m = abs(src.transform.e)

        transformer = Transformer.from_crs(
            src.crs,
            "EPSG:4326",
            always_xy=True,
        )

        records = []

        for patch_id in patch_ids:
            patch_id = int(patch_id)
            pixel_count = int(counts[patch_id])

            bounds = objects[patch_id - 1]

            if bounds is None:
                continue

            row_slice, col_slice = bounds

            bbox_height = row_slice.stop - row_slice.start
            bbox_width = col_slice.stop - col_slice.start

            bbox_pixel_count = bbox_height * bbox_width

            fill_ratio = (
                pixel_count / bbox_pixel_count
                if bbox_pixel_count else 0.0
            )

            aspect_ratio = (
                max(bbox_width, bbox_height)
                / min(bbox_width, bbox_height)
            )

            area_ha = pixel_count * pixel_area_ha

            if area_ha < MIN_LARGE_AREA_HA:
                category = "REVIEW"
            elif (
                fill_ratio >= MIN_COMPACT_FILL_RATIO
                and aspect_ratio <= MAX_COMPACT_ASPECT_RATIO
            ):
                category = "LARGE_COMPACT"
            else:
                category = "LARGE_IRREGULAR"

            centroid_row = row_sums[patch_id] / pixel_count
            centroid_col = col_sums[patch_id] / pixel_count

            x, y = rasterio.transform.xy(
                src.transform,
                centroid_row,
                centroid_col,
                offset="center",
            )

            longitude, latitude = transformer.transform(x, y)

            records.append({
                "tile": tile,
                "patch_id": patch_id,
                "pixel_count": pixel_count,
                "area_hectares": area_ha,
                "bbox_width_km": bbox_width * pixel_width_m / 1000,
                "bbox_height_km": bbox_height * pixel_height_m / 1000,
                "bbox_area_hectares": (
                    bbox_pixel_count * pixel_area_ha
                ),
                "bbox_fill_ratio": fill_ratio,
                "bbox_aspect_ratio": aspect_ratio,
                "centroid_longitude": longitude,
                "centroid_latitude": latitude,
                "screening_category": category,
                "connectivity": "4_NEIGHBOUR",
                "change_signal": "ALL_THREE_INDICES_DECLINED",
                "interpretation": (
                    "GEOMETRIC_SCREENING_ONLY_NOT_CONFIRMED_DAMAGE"
                ),
            })

    if sum(item["pixel_count"] for item in records) != int(
        np.count_nonzero(labels)
    ):
        raise RuntimeError(
            f"{tile}: patch pixel accounting failed"
        )

    return records


def ndimage_find_objects(labels, max_label):
    from scipy import ndimage

    return ndimage.find_objects(
        labels,
        max_label=max_label,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    failures = []

    print("=" * 68)
    print("VANDRISHTI AI - FOREST CHANGE PATCH SCREENING")
    print("=" * 68)

    for tile in TILES:
        print(f"\nProcessing {tile}...")

        try:
            records = process_tile(tile)
            all_records.extend(records)

            print(f"  Patches screened: {len(records):,}")

        except Exception as exc:
            failures.append((tile, repr(exc)))
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    if all_records:
        df = pd.DataFrame(all_records)

        output_csv = (
            OUTPUT_DIR / "forest_change_patch_screening.csv"
        )

        df.to_csv(output_csv, index=False)

        print("\nSCREENING SUMMARY")
        print(
            df.groupby(
                ["tile", "screening_category"]
            ).agg(
                patch_count=("patch_id", "count"),
                total_area_ha=("area_hectares", "sum"),
            ).round(2).to_string()
        )

        print(f"\nTotal patches: {len(df):,}")
        print(f"Saved: {output_csv}")

    report_lines = [
        "=" * 68,
        "VANDRISHTI AI - FOREST CHANGE PATCH SCREENING REPORT",
        "=" * 68,
        "",
        f"Tiles requested: {len(TILES)}",
        f"Successful tiles: {len(TILES) - len(failures)}",
        f"Failed tiles: {len(failures)}",
        f"Total patches screened: {len(all_records):,}",
        "",
        "SCREENING CRITERIA",
        f"Large area threshold: {MIN_LARGE_AREA_HA} ha",
        f"Compact fill ratio threshold: {MIN_COMPACT_FILL_RATIO}",
        f"Compact aspect ratio maximum: {MAX_COMPACT_ASPECT_RATIO}",
        "",
        "CATEGORIES",
        "LARGE_COMPACT: large area and meets both geometry criteria.",
        "LARGE_IRREGULAR: large area but fails at least one geometry criterion.",
        "REVIEW: area below the large-area threshold.",
        "",
        "IMPORTANT LIMITATIONS",
        "These are project-defined geometric screening labels.",
        "They are not ecological thresholds, trained ML predictions,",
        "confirmed forest damage, deforestation, or fire detections.",
        "The input represents November-minus-October spectral change",
        "within a 2021 WorldCover tree-cover reference mask.",
        "",
        "FAILURES",
    ]

    if failures:
        report_lines.extend(
            f"{tile}: {error}" for tile, error in failures
        )
    else:
        report_lines.append("None")

    report_lines.extend([
        "",
        "STATUS: "
        + (
            "COMPLETED WITH FAILURES"
            if failures else "COMPLETED"
        ),
    ])

    report_path = (
        REPORT_DIR / "forest_change_patch_screening_report.txt"
    )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report_lines))


if __name__ == "__main__":
    main()
