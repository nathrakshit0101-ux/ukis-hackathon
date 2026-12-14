
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer


BASE_DIR = Path(__file__).resolve().parents[1]

PATCH_DIR = (
    BASE_DIR / "data" / "processed" / "forest_health"
    / "connected_patches"
)

OUTPUT_DIR = PATCH_DIR
REPORT_DIR = BASE_DIR / "reports"

TILES = [
    "43RGN", "43RGP", "43RGQ",
    "44RKT", "44RLS", "44RLU",
]

TOP_N = 20


def inspect_tile(tile):
    path = PATCH_DIR / f"ThreeIndexDecline_PatchLabels_{tile}_20m.tif"

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        labels = src.read(1)

        values, counts = np.unique(
            labels[labels > 0],
            return_counts=True,
        )

        if len(values) == 0:
            return []

        order = np.argsort(counts)[::-1][:TOP_N]

        transformer = Transformer.from_crs(
            src.crs,
            "EPSG:4326",
            always_xy=True,
        )

        pixel_area_ha = abs(
            src.transform.a * src.transform.e
            - src.transform.b * src.transform.d
        ) / 10000.0

        records = []

        for index in order:
            patch_id = int(values[index])
            pixel_count = int(counts[index])

            rows, cols = np.where(labels == patch_id)

            row_min = int(rows.min())
            row_max = int(rows.max())
            col_min = int(cols.min())
            col_max = int(cols.max())

            height = row_max - row_min + 1
            width = col_max - col_min + 1

            bbox_pixels = width * height
            fill_ratio = pixel_count / bbox_pixels

            aspect_ratio = max(width, height) / min(width, height)

            centroid_row = float(rows.mean())
            centroid_col = float(cols.mean())

            x, y = rasterio.transform.xy(
                src.transform,
                centroid_row,
                centroid_col,
                offset="center",
            )

            lon, lat = transformer.transform(x, y)

            records.append({
                "tile": tile,
                "patch_id": patch_id,
                "pixel_count": pixel_count,
                "area_hectares": pixel_count * pixel_area_ha,
                "bbox_width_pixels": width,
                "bbox_height_pixels": height,
                "bbox_width_km": width * abs(src.transform.a) / 1000,
                "bbox_height_km": height * abs(src.transform.e) / 1000,
                "bbox_area_hectares": bbox_pixels * pixel_area_ha,
                "bbox_fill_ratio": fill_ratio,
                "bbox_aspect_ratio": aspect_ratio,
                "centroid_longitude": lon,
                "centroid_latitude": lat,
            })

    return records


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    failures = []

    print("=" * 68)
    print("VANDRISHTI AI - LARGEST PATCH GEOMETRY INSPECTION")
    print("=" * 68)
    print("Using existing 4-neighbour patch-label rasters")

    for tile in TILES:
        print(f"\nInspecting {tile}...")

        try:
            records = inspect_tile(tile)
            all_records.extend(records)

            for item in records[:5]:
                print(
                    f"  Patch {item['patch_id']}: "
                    f"{item['area_hectares']:,.2f} ha | "
                    f"fill={item['bbox_fill_ratio']:.3f} | "
                    f"aspect={item['bbox_aspect_ratio']:.2f}"
                )

            print(f"  Inspected: {len(records)} components")

        except Exception as exc:
            failures.append((tile, repr(exc)))
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    if all_records:
        df = pd.DataFrame(all_records)

        output = OUTPUT_DIR / "largest_four_neighbour_patch_geometry.csv"
        df.to_csv(output, index=False)

        print("\nGEOMETRY SUMMARY")
        print(
            df.groupby("tile").agg(
                inspected_patches=("patch_id", "count"),
                largest_area_ha=("area_hectares", "max"),
                minimum_fill_ratio=("bbox_fill_ratio", "min"),
                median_fill_ratio=("bbox_fill_ratio", "median"),
                maximum_aspect_ratio=("bbox_aspect_ratio", "max"),
            ).round(3).to_string()
        )

        print(f"\nSaved: {output}")

    report = [
        "VANDRISHTI AI - LARGEST PATCH GEOMETRY REPORT",
        "",
        "Connectivity: 4-neighbour",
        "Input: existing connected-component label rasters",
        f"Successful tiles: {len(TILES) - len(failures)}",
        f"Failed tiles: {len(failures)}",
        "",
        "Fill ratio = patch pixels / bounding-box pixels.",
        "Aspect ratio = longer bounding-box dimension / shorter dimension.",
        "These metrics describe geometry, not forest damage.",
        "",
        "FAILURES:",
    ]

    report.extend(
        [f"{tile}: {error}" for tile, error in failures]
        if failures else ["None"]
    )

    report_path = REPORT_DIR / "largest_change_patch_geometry_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()
