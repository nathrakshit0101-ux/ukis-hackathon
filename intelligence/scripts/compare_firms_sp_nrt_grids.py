
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_monthly_grid_source_summary.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "reports"
    / "firms_sp_nrt_grid_comparison.csv"
)


def main():
    data = pd.read_csv(INPUT_FILE, low_memory=False)

    source_grids = (
        data.groupby("data_source")["grid_id"]
        .agg(lambda values: set(values))
    )

    sp = source_grids.get("VIIRS_NOAA21_SP", set())
    nrt = source_grids.get("VIIRS_NOAA21_NRT", set())

    shared = sp & nrt
    sp_only = sp - nrt
    nrt_only = nrt - sp

    print("=" * 70)
    print("VANDRISHTI AI - SP / NRT SPATIAL OVERLAP")
    print("=" * 70)

    print(f"\nSP grid cells: {len(sp)}")
    print(f"NRT grid cells: {len(nrt)}")
    print(f"Shared grid cells: {len(shared)}")
    print(f"SP-only grid cells: {len(sp_only)}")
    print(f"NRT-only grid cells: {len(nrt_only)}")

    if nrt:
        print(
            "\nNRT cells also detected in SP:",
            f"{len(shared) / len(nrt) * 100:.2f}%"
        )

    if sp:
        print(
            "SP cells also detected in NRT:",
            f"{len(shared) / len(sp) * 100:.2f}%"
        )

    rows = []

    for grid_id in sorted(sp | nrt):
        rows.append({
            "grid_id": grid_id,
            "detected_in_sp": grid_id in sp,
            "detected_in_nrt": grid_id in nrt,
            "spatial_overlap_category": (
                "Both SP and NRT"
                if grid_id in shared
                else "SP only"
                if grid_id in sp
                else "NRT only"
            ),
        })

    result = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nOVERLAP CATEGORY COUNTS")
    print(
        result["spatial_overlap_category"]
        .value_counts()
        .to_string()
    )

    print("\nOutput:")
    print(OUTPUT_FILE)

    print("\nInterpretation:")
    print(
        "Spatial overlap indicates detections in the same 5 km cells "
        "during the two source periods. It does not establish "
        "simultaneous detections or a confirmed recurring fire."
    )


if __name__ == "__main__":
    main()
