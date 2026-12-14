
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage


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

CONNECTIVITY = {
    "4_NEIGHBOUR": np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ], dtype=np.uint8),

    "8_NEIGHBOUR": np.ones(
        (3, 3),
        dtype=np.uint8,
    ),
}

THRESHOLDS_HA = [10, 100, 1000]


def analyse_connectivity(tile, connectivity_name, structure):
    input_path = (
        INPUT_DIR
        / f"MultiIndexChangeAgreement_2026-10_to_2026-11_{tile}_20m.tif"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    with rasterio.open(input_path) as src:

        agreement = src.read(2)

        # Class 4 = all three indices declined,
        # restricted to valid WorldCover tree-reference pixels.
        class_four = agreement == 4

        class_four_pixels = int(class_four.sum())

        pixel_area_m2 = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        )

        pixel_area_ha = pixel_area_m2 / 10000.0

        labels, patch_count = ndimage.label(
            class_four,
            structure=structure,
        )

        sizes = np.bincount(
            labels.ravel(),
        )[1:]

        if int(sizes.sum()) != class_four_pixels:
            raise RuntimeError(
                f"{tile} {connectivity_name}: "
                "patch accounting does not match class-4 pixels"
            )

        areas = sizes.astype(np.float64) * pixel_area_ha

        total_area = float(areas.sum())

        largest_area = (
            float(areas.max())
            if areas.size else 0.0
        )

        top_five_area = float(
            np.sort(areas)[-5:].sum()
        ) if areas.size else 0.0

        result = {
            "tile": tile,
            "connectivity": connectivity_name,
            "class_4_pixels": class_four_pixels,
            "patch_count": int(patch_count),
            "total_class_4_area_ha": total_area,
            "largest_patch_ha": largest_area,
            "median_patch_ha": (
                float(np.median(areas))
                if areas.size else 0.0
            ),
            "top_5_area_ha": top_five_area,
            "top_5_area_percent": (
                top_five_area / total_area * 100
                if total_area else 0.0
            ),
            "accounting": "PASS",
        }

        for threshold in THRESHOLDS_HA:
            selected = areas[areas >= threshold]

            result[f"patches_ge_{threshold}ha"] = int(
                selected.size
            )

            result[f"area_ge_{threshold}ha"] = float(
                selected.sum()
            )

    return result


def main():
    print("=" * 68)
    print("VANDRISHTI AI - PATCH CONNECTIVITY SENSITIVITY ANALYSIS")
    print("=" * 68)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    failures = []

    for tile in TILES:
        print(f"\nProcessing {tile}")

        for connectivity_name, structure in CONNECTIVITY.items():
            try:
                result = analyse_connectivity(
                    tile,
                    connectivity_name,
                    structure,
                )

                results.append(result)

                print(
                    f"  {connectivity_name}: "
                    f"{result['patch_count']:,} patches; "
                    f"largest={result['largest_patch_ha']:,.2f} ha; "
                    f"top-five share={result['top_5_area_percent']:.2f}%"
                )

            except Exception as exc:
                failures.append({
                    "tile": tile,
                    "connectivity": connectivity_name,
                    "error": str(exc),
                })

                print(
                    f"  FAILED {connectivity_name}: {exc}"
                )

    if results:
        df = pd.DataFrame(results)

        output_csv = (
            OUTPUT_DIR
            / "patch_connectivity_sensitivity_comparison.csv"
        )

        df.to_csv(output_csv, index=False)

        print("\nCOMPARISON SUMMARY")

        columns = [
            "tile",
            "connectivity",
            "patch_count",
            "largest_patch_ha",
            "top_5_area_percent",
            "patches_ge_100ha",
            "area_ge_100ha",
        ]

        print(
            df[columns].round(2).to_string(index=False)
        )

    report_path = (
        REPORT_DIR
        / "patch_connectivity_sensitivity_report.txt"
    )

    lines = [
        "=" * 68,
        "VANDRISHTI AI - PATCH CONNECTIVITY SENSITIVITY REPORT",
        "=" * 68,
        "",
        f"Tiles requested: {len(TILES)}",
        f"Successful analyses: {len(results)}",
        f"Failed analyses: {len(failures)}",
        "",
        "METHOD",
        "Input: agreement raster band 2.",
        "Target: class 4, all three indices declined.",
        "4-neighbour: edge-sharing pixels are connected.",
        "8-neighbour: edge- or corner-sharing pixels are connected.",
        "Patch area uses raster affine pixel area.",
        "",
        "RESULTS",
    ]

    for result in results:
        lines.append(
            f"{result['tile']} {result['connectivity']}: "
            f"{result['patch_count']:,} patches; "
            f"largest={result['largest_patch_ha']:,.2f} ha; "
            f"top-five share={result['top_5_area_percent']:.2f}%; "
            f"accounting={result['accounting']}"
        )

    lines.extend([
        "",
        "FAILURES",
    ])

    if failures:
        for item in failures:
            lines.append(
                f"{item['tile']} {item['connectivity']}: "
                f"{item['error']}"
            )
    else:
        lines.append("None")

    lines.extend([
        "",
        "INTERPRETATION",
        "Connectivity changes the grouping of pixels, not the",
        "underlying class-4 pixel population or total class-4 area.",
        "8-neighbour connectivity can merge regions that touch only",
        "at corners. 4-neighbour connectivity is more restrictive.",
        "Neither connectivity rule establishes forest damage.",
        "",
        "STATUS: "
        + (
            "COMPLETED WITH FAILURES"
            if failures else "COMPLETED"
        ),
    ])

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
