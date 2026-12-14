
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "integrated_intelligence"
)

REPORT_DIR = BASE_DIR / "reports"

INPUT_FILE = DATA_DIR / "consolidated_forest_patch_evidence.csv"

OUTPUT_FILE = (
    DATA_DIR / "forest_patch_evidence_prioritisation.csv"
)

REPORT_FILE = (
    REPORT_DIR / "forest_patch_evidence_prioritisation_validation.txt"
)


def add_check(checks, name, condition, details=""):
    passed = bool(condition)

    checks.append({
        "name": name,
        "passed": passed,
        "details": details
    })

    print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if details:
        print(f"  {details}")


def classify_patch(row):
    proximity = str(
        row["recent_observation_proximity_class"]
    ).strip()

    nrt_count = pd.to_numeric(
        pd.Series([row["nrt_grid_observations"]]),
        errors="coerce"
    ).fillna(0).iloc[0]

    historical_status = str(
        row["historical_grid_evidence_status"]
    ).strip()

    if proximity == "RECENT_OBSERVATION_INSIDE_PATCH":
        return (
            "P1_DIRECT_OBSERVATION_INSIDE_PATCH",
            1,
            "Recent individual FIRMS observations fall inside the "
            "candidate forest patch. Highest priority for field verification."
        )

    if proximity == "RECENT_OBSERVATION_WITHIN_1KM":
        return (
            "P2_OBSERVATION_WITHIN_1KM",
            2,
            "Recent individual FIRMS observations occur within 1 km "
            "of the patch. Prioritise spatial and field verification."
        )

    if proximity == "RECENT_OBSERVATION_WITHIN_5KM":
        return (
            "P3_OBSERVATION_WITHIN_5KM",
            3,
            "Recent individual FIRMS observations occur within 1–5 km "
            "of the patch. Review as a nearby contextual signal."
        )

    if proximity == "RECENT_OBSERVATION_WITHIN_10KM":
        return (
            "P4_OBSERVATION_WITHIN_10KM",
            4,
            "Recent individual FIRMS observations occur within 5–10 km "
            "of the patch. Retain for broader spatial review."
        )

    if nrt_count > 0:
        return (
            "P5_RECENT_NRT_GRID_SIGNAL",
            5,
            "Recent NRT FIRMS detections occur in overlapping 5 km grid "
            "cells, but no individual recent observation is within 10 km. "
            "Verify grid-level spatial context."
        )

    if historical_status == "HISTORICAL_SP_GRID_OVERLAP":
        return (
            "P6_HISTORICAL_CONTEXT_ONLY",
            6,
            "Historical SP FIRMS evidence overlaps contextual grid cells, "
            "but no recent individual observation or recent NRT grid "
            "evidence is associated with this patch."
        )

    return (
        "P7_NO_OVERLAPPING_GRID_EVIDENCE",
        7,
        "No overlapping historical or recent FIRMS grid evidence and "
        "no recent individual observation within 10 km in the available "
        "analysis dataset."
    )


def main():
    print("=" * 75)
    print("FOREST THREAT EVIDENCE PRIORITISATION ENGINE")
    print("=" * 75)

    df = pd.read_csv(INPUT_FILE)

    print(f"\nInput patches: {len(df)}")

    required_columns = [
        "tile",
        "patch_id",
        "historical_grid_evidence_status",
        "recent_observation_proximity_class",
        "nrt_grid_observations",
        "observations_inside_patch",
        "screening_category",
        "weather_context_status"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required input columns: {missing}"
        )

    if df[["tile", "patch_id"]].duplicated().any():
        raise ValueError("Duplicate patch keys in input.")

    print("\nClassifying patches...")

    classifications = df.apply(
        classify_patch,
        axis=1,
        result_type="expand"
    )

    classifications.columns = [
        "review_tier",
        "review_priority_rank",
        "review_reason"
    ]

    result = pd.concat(
        [df.reset_index(drop=True), classifications],
        axis=1
    )

    result["recent_nrt_grid_signal"] = (
        pd.to_numeric(
            result["nrt_grid_observations"],
            errors="coerce"
        ).fillna(0) > 0
    )

    result["review_interpretation"] = (
        "Evidence-based review priority only. This classification "
        "does not represent fire probability, confirmed forest damage, "
        "or a predictive model."
    )

    checks = []

    print("\nRunning validation checks...")

    add_check(
        checks,
        "input_contains_216_patches",
        len(df) == 216,
        f"Input rows: {len(df)}"
    )

    add_check(
        checks,
        "output_preserves_all_patches",
        len(result) == len(df)
    )

    add_check(
        checks,
        "patch_keys_remain_unique",
        not result[["tile", "patch_id"]].duplicated().any()
    )

    add_check(
        checks,
        "all_patches_have_review_tier",
        result["review_tier"].notna().all()
    )

    add_check(
        checks,
        "all_patches_have_review_reason",
        result["review_reason"].notna().all()
    )

    add_check(
        checks,
        "priority_ranks_are_between_1_and_7",
        result["review_priority_rank"].between(1, 7).all()
    )

    add_check(
        checks,
        "all_seven_review_tiers_represented",
        result["review_tier"].nunique() == 7,
        f"Distinct tiers: {result['review_tier'].nunique()}"
    )

    inside_count = (
        result["observations_inside_patch"] > 0
    ).sum()

    p1_count = (
        result["review_priority_rank"] == 1
    ).sum()

    add_check(
        checks,
        "inside_patch_observations_classified_as_p1",
        inside_count == p1_count,
        f"Inside-patch observations: {inside_count}; P1 patches: {p1_count}"
    )

    nrt_without_nearby = (
        result["recent_nrt_grid_signal"]
        & result["recent_observation_proximity_class"].eq(
            "NO_RECENT_OBSERVATION_WITHIN_10KM"
        )
    ).sum()

    p5_count = (
        result["review_priority_rank"] == 5
    ).sum()

    add_check(
        checks,
        "nrt_grid_only_patches_retained_as_p5",
        nrt_without_nearby == p5_count,
        f"NRT grid-only patches: {nrt_without_nearby}; P5 patches: {p5_count}"
    )

    no_recent_nrt = (
        ~result["recent_nrt_grid_signal"]
    ).sum()

    add_check(
        checks,
        "recent_nrt_signal_flag_consistent",
        (
            result["recent_nrt_grid_signal"]
            == (
                pd.to_numeric(
                    result["nrt_grid_observations"],
                    errors="coerce"
                ).fillna(0) > 0
            )
        ).all(),
        f"Patches with NRT grid signal: "
        f"{int(result['recent_nrt_grid_signal'].sum())}"
    )

    add_check(
        checks,
        "all_records_have_non_prediction_interpretation",
        result["review_interpretation"].notna().all()
    )

    add_check(
        checks,
        "weather_context_preserved",
        "weather_context_status" in result.columns
    )

    print("\nReview tier distribution:")

    distribution = (
        result.groupby(
            ["review_priority_rank", "review_tier"],
            dropna=False
        )
        .size()
        .reset_index(name="patch_count")
        .sort_values("review_priority_rank")
    )

    print(distribution.to_string(index=False))

    print("\nWriting output...")

    result.to_csv(OUTPUT_FILE, index=False)

    passed = sum(check["passed"] for check in checks)
    failed = len(checks) - passed

    lines = [
        "FOREST THREAT EVIDENCE PRIORITISATION VALIDATION",
        "=" * 70,
        "",
        f"Input: {INPUT_FILE.name}",
        f"Output: {OUTPUT_FILE.name}",
        f"Input patches: {len(df)}",
        f"Output patches: {len(result)}",
        "",
        "REVIEW TIER DISTRIBUTION",
        "-" * 70,
    ]

    for _, row in distribution.iterrows():
        lines.append(
            f"{row['review_tier']}: {row['patch_count']}"
        )

    lines.extend([
        "",
        "VALIDATION CHECKS",
        "-" * 70,
    ])

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        lines.append(f"{check['name']}: {status}")

        if check["details"]:
            lines.append(f"  {check['details']}")

    lines.extend([
        "",
        f"Checks passed: {passed}/{len(checks)}",
        f"Checks failed: {failed}",
        "",
        "METHODOLOGY",
        "-" * 70,
        "P1: Recent individual observation inside patch.",
        "P2: Recent individual observation within 1 km.",
        "P3: Recent individual observation within 1-5 km.",
        "P4: Recent individual observation within 5-10 km.",
        "P5: Recent NRT grid evidence but no individual observation "
        "within 10 km.",
        "P6: Historical SP grid evidence only, without recent NRT "
        "grid evidence or recent observation within 10 km.",
        "P7: No overlapping historical or recent FIRMS grid evidence.",
        "",
        "LIMITATIONS",
        "-" * 70,
        "These are review-priority categories, not risk probabilities.",
        "FIRMS thermal anomalies are not verified fire incidents.",
        "Grid-level evidence does not establish an observation inside "
        "a specific patch.",
        "Spatial proximity does not establish causation.",
        "Spectral change candidates are not confirmed forest damage.",
        "Patch geometry categories do not indicate damage severity.",
        "Weather context is supplementary and is not used to assign tiers.",
        "Missing evidence does not prove the absence of a threat.",
        "",
        "FINAL STATUS: " + (
            "PASS" if failed == 0 else "FAIL"
        )
    ])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(f"Patches classified: {len(result)}")
    print(f"Validation checks: {passed}/{len(checks)} passed")
    print(f"Failed checks: {failed}")
    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")

    if failed:
        raise RuntimeError(
            "Prioritisation validation failed."
        )

    print("\nPRIORITISATION ENGINE: PASS")


if __name__ == "__main__":
    main()
