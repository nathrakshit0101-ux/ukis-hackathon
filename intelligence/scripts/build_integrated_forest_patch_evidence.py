
"""
VANDRISHTI AI
INTEGRATED FOREST PATCH EVIDENCE

Combines:
1. Recent exact-coordinate FIRMS observation-to-patch associations.
2. Historical FIRMS 5 km grid-to-patch evidence.

This is an evidence integration layer, NOT a fire-risk prediction.
"""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "integrated_intelligence"
REPORT_DIR = ROOT / "reports"

HISTORICAL_FILE = (
    DATA_DIR / "forest_patch_historical_evidence_summary.csv"
)

RECENT_FILE = (
    DATA_DIR / "recent_patch_forest_observation_summary.csv"
)

OUTPUT_FILE = (
    DATA_DIR / "integrated_forest_patch_evidence.csv"
)

REPORT_FILE = (
    REPORT_DIR / "integrated_forest_patch_evidence_validation.txt"
)


def parse_boolean_column(series):
    """Normalize CSV boolean values without treating missing values as True."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )


def main():
    print("Loading historical patch evidence...")
    historical = pd.read_csv(HISTORICAL_FILE)

    print("Loading recent observation patch evidence...")
    recent = pd.read_csv(RECENT_FILE)

    required_historical = {
        "tile",
        "patch_id",
        "area_hectares",
        "screening_category",
        "overlapping_grid_cells",
        "sp_grid_observations",
        "nrt_grid_observations",
        "sp_grid_months_sum",
        "nrt_grid_months_sum",
        "overlap_area_hectares",
        "historical_sp_overlap",
        "recent_nrt_overlap",
        "evidence_interpretation",
    }

    required_recent = {
        "tile",
        "patch_id",
        "area_hectares",
        "screening_category",
        "recent_observation_patch_pairs",
        "unique_recent_events",
        "observations_inside_patch",
        "observations_within_1km",
        "observations_within_5km",
        "observations_within_10km",
        "nearest_observation_distance_metres",
    }

    missing_historical = required_historical - set(historical.columns)
    missing_recent = required_recent - set(recent.columns)

    if missing_historical:
        raise ValueError(
            f"Historical file missing columns: {sorted(missing_historical)}"
        )

    if missing_recent:
        raise ValueError(
            f"Recent file missing columns: {sorted(missing_recent)}"
        )

    # Normalize matching keys.
    for df in (historical, recent):
        df["tile"] = df["tile"].astype(str).str.strip()
        df["patch_id"] = (
            pd.to_numeric(df["patch_id"], errors="raise")
            .astype("int64")
        )

    key_columns = ["tile", "patch_id"]

    if historical.duplicated(key_columns).any():
        raise ValueError("Duplicate patch keys in historical summary.")

    if recent.duplicated(key_columns).any():
        raise ValueError("Duplicate patch keys in recent summary.")

    print("Merging patch summaries...")
    merged = historical.merge(
        recent,
        on=key_columns,
        how="outer",
        suffixes=("_historical", "_recent"),
        indicator=True,
        validate="one_to_one",
    )

    merge_counts = merged["_merge"].value_counts().to_dict()

    # Both source summaries should cover the same 216 patches.
    all_matched = (merged["_merge"] == "both").all()

    if not all_matched:
        unmatched = merged.loc[
            merged["_merge"] != "both",
            key_columns + ["_merge"],
        ]
        print("\nUnmatched patch records:")
        print(unmatched.to_string(index=False))

    merged.drop(columns=["_merge"], inplace=True)

    # Verify that shared patch attributes agree.
    area_difference = (
        merged["area_hectares_historical"]
        - merged["area_hectares_recent"]
    ).abs()

    area_consistent = area_difference.le(0.01).all()

    category_consistent = (
        merged["screening_category_historical"].astype(str)
        == merged["screening_category_recent"].astype(str)
    ).all()

    # Keep one common area/category field after checking consistency.
    merged["area_hectares"] = merged["area_hectares_historical"]
    merged["screening_category"] = (
        merged["screening_category_historical"]
    )

    merged.drop(
        columns=[
            "area_hectares_historical",
            "area_hectares_recent",
            "screening_category_historical",
            "screening_category_recent",
        ],
        inplace=True,
    )

    # Normalize historical evidence flags.
    merged["historical_sp_overlap"] = parse_boolean_column(
        merged["historical_sp_overlap"]
    )

    merged["recent_nrt_overlap"] = parse_boolean_column(
        merged["recent_nrt_overlap"]
    )

    # Numeric count fields: missing means no recorded association.
    count_columns = [
        "overlapping_grid_cells",
        "sp_grid_observations",
        "nrt_grid_observations",
        "sp_grid_months_sum",
        "nrt_grid_months_sum",
        "overlap_area_hectares",
        "recent_observation_patch_pairs",
        "unique_recent_events",
        "observations_inside_patch",
        "observations_within_1km",
        "observations_within_5km",
        "observations_within_10km",
    ]

    for column in count_columns:
        merged[column] = (
            pd.to_numeric(merged[column], errors="coerce")
            .fillna(0)
        )

    # Preserve nearest distance as missing when no recent association exists.
    merged["nearest_observation_distance_metres"] = pd.to_numeric(
        merged["nearest_observation_distance_metres"],
        errors="coerce",
    )

    # Independent evidence dimensions.
    merged["historical_grid_evidence_status"] = "NO_OVERLAPPING_GRID_EVIDENCE"

    merged.loc[
        merged["historical_sp_overlap"],
        "historical_grid_evidence_status",
    ] = "HISTORICAL_SP_GRID_OVERLAP"

    merged.loc[
        merged["recent_nrt_overlap"],
        "historical_grid_evidence_status",
    ] = "HISTORICAL_SP_AND_RECENT_NRT_GRID_OVERLAP"

    merged.loc[
        (~merged["historical_sp_overlap"])
        & merged["recent_nrt_overlap"],
        "historical_grid_evidence_status",
    ] = "RECENT_NRT_GRID_OVERLAP_ONLY"

    # Recent observation proximity class.
    merged["recent_observation_proximity_class"] = (
        "NO_RECENT_OBSERVATION_WITHIN_10KM"
    )

    merged.loc[
        merged["observations_within_10km"] > 0,
        "recent_observation_proximity_class",
    ] = "RECENT_OBSERVATION_WITHIN_10KM"

    merged.loc[
        merged["observations_within_5km"] > 0,
        "recent_observation_proximity_class",
    ] = "RECENT_OBSERVATION_WITHIN_5KM"

    merged.loc[
        merged["observations_within_1km"] > 0,
        "recent_observation_proximity_class",
    ] = "RECENT_OBSERVATION_WITHIN_1KM"

    merged.loc[
        merged["observations_inside_patch"] > 0,
        "recent_observation_proximity_class",
    ] = "RECENT_OBSERVATION_INSIDE_PATCH"

    # Explicit evidence interpretation.
    merged["integrated_evidence_interpretation"] = (
        "Historical grid-cell evidence and recent observation proximity "
        "are separate contextual signals. Neither confirms fire damage, "
        "causation, or active fire."
    )

    # Arrange the output for convenient review.
    output_columns = [
        "tile",
        "patch_id",
        "area_hectares",
        "screening_category",
        "historical_grid_evidence_status",
        "overlapping_grid_cells",
        "sp_grid_observations",
        "nrt_grid_observations",
        "sp_grid_months_sum",
        "nrt_grid_months_sum",
        "overlap_area_hectares",
        "historical_sp_overlap",
        "recent_nrt_overlap",
        "recent_observation_proximity_class",
        "recent_observation_patch_pairs",
        "unique_recent_events",
        "observations_inside_patch",
        "observations_within_1km",
        "observations_within_5km",
        "observations_within_10km",
        "nearest_observation_distance_metres",
        "integrated_evidence_interpretation",
    ]

    merged = merged[output_columns].sort_values(
        ["tile", "patch_id"]
    ).reset_index(drop=True)

    # Validation.
    checks = {
        "Historical summary contains 216 patches": len(historical) == 216,
        "Recent summary contains 216 patches": len(recent) == 216,
        "Merged output contains 216 patches": len(merged) == 216,
        "Every patch matched in both summaries": all_matched,
        "Merged patch identifiers are unique": not merged.duplicated(
            key_columns
        ).any(),
        "Patch areas agree between source summaries": area_consistent,
        "Screening categories agree": category_consistent,
        "All patch areas are positive": (
            merged["area_hectares"] > 0
        ).all(),
        "Recent proximity counts are non-negative": (
            merged[
                [
                    "observations_inside_patch",
                    "observations_within_1km",
                    "observations_within_5km",
                    "observations_within_10km",
                ]
            ] >= 0
        ).all().all(),
        "Nearest distances are non-negative when present": (
            merged["nearest_observation_distance_metres"]
            .dropna()
            .ge(0)
            .all()
        ),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    merged.to_csv(OUTPUT_FILE, index=False)

    report_lines = [
        "=" * 70,
        "INTEGRATED FOREST PATCH EVIDENCE",
        "=" * 70,
        "",
        f"Historical patch records: {len(historical)}",
        f"Recent patch records: {len(recent)}",
        f"Integrated patch records: {len(merged)}",
        f"Merge results: {merge_counts}",
        "",
        "EVIDENCE SUMMARY",
        "-" * 70,
        (
            "Patches with historical SP grid overlap: "
            f"{int(merged['historical_sp_overlap'].sum())}"
        ),
        (
            "Patches with recent NRT grid overlap: "
            f"{int(merged['recent_nrt_overlap'].sum())}"
        ),
        (
            "Patches with observations inside: "
            f"{int((merged['observations_inside_patch'] > 0).sum())}"
        ),
        (
            "Patches with observations within 1 km: "
            f"{int((merged['observations_within_1km'] > 0).sum())}"
        ),
        (
            "Patches with observations within 5 km: "
            f"{int((merged['observations_within_5km'] > 0).sum())}"
        ),
        (
            "Patches with observations within 10 km: "
            f"{int((merged['observations_within_10km'] > 0).sum())}"
        ),
        "",
        "RECENT OBSERVATION PROXIMITY CLASSES",
        "-" * 70,
    ]

    class_counts = (
        merged["recent_observation_proximity_class"]
        .value_counts()
        .sort_index()
    )

    for label, count in class_counts.items():
        report_lines.append(f"{label}: {count}")

    report_lines.extend([
        "",
        "VALIDATION CHECKS",
        "-" * 70,
    ])

    for description, passed in checks.items():
        report_lines.append(
            f"{description}: {'PASS' if passed else 'FAIL'}"
        )

    report_lines.extend([
        "",
        "INTERPRETATION LIMITATIONS",
        "-" * 70,
        "- Historical FIRMS counts are contextual 5 km grid-cell totals.",
        "- Recent observation counts are observation-patch associations.",
        "- Event counts are patch-specific and may repeat across patches.",
        "- Spatial proximity does not establish fire causation.",
        "- FIRMS thermal anomalies are not independently verified fires.",
        "- Sentinel-2 spectral-change patches are not confirmed damage.",
        "- This output is not a fire-risk prediction.",
        "",
        f"Validation result: "
        f"{'PASS' if all(checks.values()) else 'FAIL'}",
    ])

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("INTEGRATED PATCH EVIDENCE BUILD COMPLETE")
    print("=" * 70)

    print(f"Integrated patches: {len(merged)}")

    print("\nRecent observation proximity:")
    print(class_counts.to_string())

    print("\nValidation:")
    for description, passed in checks.items():
        print(
            f"{'PASS' if passed else 'FAIL'}: {description}"
        )

    print("\nOutputs:")
    print(OUTPUT_FILE)
    print(REPORT_FILE)

    if not all(checks.values()):
        raise RuntimeError(
            "One or more integrated evidence validation checks failed."
        )


if __name__ == "__main__":
    main()
