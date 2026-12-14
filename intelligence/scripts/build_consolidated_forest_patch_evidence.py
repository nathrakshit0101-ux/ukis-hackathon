
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "integrated_intelligence"
)

REPORT_DIR = BASE_DIR / "reports"

BASE_FILE = DATA_DIR / "integrated_forest_patch_evidence.csv"
WEATHER_FILE = DATA_DIR / "forest_patch_weather_context_summary.csv"

OUTPUT_FILE = DATA_DIR / "consolidated_forest_patch_evidence.csv"
REPORT_FILE = REPORT_DIR / "consolidated_forest_patch_evidence_validation.txt"

KEYS = ["tile", "patch_id"]


def record_check(checks, name, condition, details=""):
    passed = bool(condition)

    checks.append({
        "name": name,
        "passed": passed,
        "details": details
    })

    status = "PASS" if passed else "FAIL"
    print(f"{name}: {status}")

    if details:
        print(f"  {details}")


def compare_values(left, right):
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        a = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float)

        both_missing = np.isnan(a) & np.isnan(b)
        both_present = np.isfinite(a) & np.isfinite(b)

        equal = both_missing | (
            both_present & np.isclose(a, b, rtol=1e-10, atol=1e-10)
        )

        return bool(equal.all())

    left = left.astype("string")
    right = right.astype("string")

    return bool(
        (left.eq(right) | (left.isna() & right.isna())).all()
    )


def main():
    print("=" * 75)
    print("CONSOLIDATED FOREST PATCH EVIDENCE")
    print("=" * 75)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading input datasets...")

    base = pd.read_csv(BASE_FILE)
    weather = pd.read_csv(WEATHER_FILE)

    print(f"Integrated evidence rows: {len(base):,}")
    print(f"Weather summary rows: {len(weather):,}")

    checks = []

    print("\nChecking required columns...")

    required_base = KEYS + [
        "area_hectares",
        "screening_category",
        "integrated_evidence_interpretation"
    ]

    required_weather = KEYS + [
        "weather_grid_day_records",
        "weather_context_status"
    ]

    record_check(
        checks,
        "base_required_columns_present",
        set(required_base).issubset(base.columns)
    )

    record_check(
        checks,
        "weather_required_columns_present",
        set(required_weather).issubset(weather.columns)
    )

    if not set(required_base).issubset(base.columns):
        raise ValueError("Base dataset is missing required columns.")

    if not set(required_weather).issubset(weather.columns):
        raise ValueError("Weather dataset is missing required columns.")

    base = base.copy()
    weather = weather.copy()

    for frame in (base, weather):
        for key in KEYS:
            frame[key] = frame[key].astype(str).str.strip()

    print("\nChecking patch keys...")

    record_check(
        checks,
        "base_patch_keys_unique",
        not base.duplicated(KEYS).any()
    )

    record_check(
        checks,
        "weather_patch_keys_unique",
        not weather.duplicated(KEYS).any()
    )

    if base.duplicated(KEYS).any() or weather.duplicated(KEYS).any():
        raise ValueError("Duplicate patch keys found.")

    base_keys = set(map(tuple, base[KEYS].to_numpy()))
    weather_keys = set(map(tuple, weather[KEYS].to_numpy()))

    record_check(
        checks,
        "all_base_patches_have_weather_summary_record",
        base_keys.issubset(weather_keys),
        f"Unmatched base patches: {len(base_keys - weather_keys)}"
    )

    record_check(
        checks,
        "patch_key_sets_match",
        base_keys == weather_keys,
        f"Base-only: {len(base_keys - weather_keys)}; "
        f"Weather-only: {len(weather_keys - base_keys)}"
    )

    if not base_keys.issubset(weather_keys):
        raise ValueError(
            "Some base patches have no corresponding weather summary row."
        )

    print("\nComparing shared columns...")

    shared_columns = [
        column
        for column in weather.columns
        if column in base.columns and column not in KEYS
    ]

    shared_results = []

    for column in shared_columns:
        comparison = base[KEYS + [column]].merge(
            weather[KEYS + [column]],
            on=KEYS,
            how="inner",
            suffixes=("_base", "_weather"),
            validate="one_to_one"
        )

        equal = compare_values(
            comparison[f"{column}_base"],
            comparison[f"{column}_weather"]
        )

        shared_results.append(equal)

        print(
            f"{column}: {'MATCH' if equal else 'MISMATCH'}"
        )

    record_check(
        checks,
        "all_shared_columns_match",
        all(shared_results),
        f"Shared columns checked: {len(shared_columns)}"
    )

    if not all(shared_results):
        raise ValueError(
            "Shared fields differ between the two input datasets."
        )

    weather_only_columns = [
        column
        for column in weather.columns
        if column not in KEYS and column not in base.columns
    ]

    print("\nPreparing consolidation...")

    print(f"Base columns: {len(base.columns)}")
    print(f"Shared columns: {len(shared_columns)}")
    print(f"Weather-only columns to add: {len(weather_only_columns)}")

    weather_addition = weather[KEYS + weather_only_columns]

    consolidated = base.merge(
        weather_addition,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    print("\nRunning final validation...")

    record_check(
        checks,
        "consolidated_row_count_preserved",
        len(consolidated) == len(base),
        f"Expected: {len(base)}; actual: {len(consolidated)}"
    )

    record_check(
        checks,
        "all_base_patch_keys_preserved",
        set(map(tuple, consolidated[KEYS].to_numpy())) == base_keys
    )

    record_check(
        checks,
        "consolidated_patch_keys_unique",
        not consolidated.duplicated(KEYS).any()
    )

    record_check(
        checks,
        "no_duplicate_column_names",
        consolidated.columns.is_unique
    )

    record_check(
        checks,
        "all_base_columns_preserved",
        set(base.columns).issubset(consolidated.columns)
    )

    record_check(
        checks,
        "all_weather_only_columns_added",
        set(weather_only_columns).issubset(consolidated.columns)
    )

    record_check(
        checks,
        "weather_record_counts_nonnegative",
        (
            pd.to_numeric(
                consolidated["weather_grid_day_records"],
                errors="coerce"
            ).dropna() >= 0
        ).all()
    )

    weather_counts = pd.to_numeric(
        consolidated["weather_grid_day_records"],
        errors="coerce"
    )

    weather_status = (
        consolidated["weather_context_status"]
        .astype("string")
        .str.upper()
    )

    no_match = weather_status.eq("NO_MATCHING_WEATHER_RECORD")

    status_consistent = (
        (weather_counts.eq(0) & no_match)
        | (weather_counts.gt(0) & ~no_match)
    )

    record_check(
        checks,
        "weather_context_status_consistent",
        bool(status_consistent.all()),
        f"Patches without matching weather: {int(no_match.sum())}"
    )

    print("\nWriting consolidated dataset...")

    consolidated.to_csv(OUTPUT_FILE, index=False)

    passed_count = sum(check["passed"] for check in checks)
    failed_count = len(checks) - passed_count

    lines = [
        "CONSOLIDATED FOREST PATCH EVIDENCE - VALIDATION REPORT",
        "=" * 65,
        "",
        f"Base input: {BASE_FILE.name}",
        f"Weather input: {WEATHER_FILE.name}",
        f"Output: {OUTPUT_FILE.name}",
        "",
        f"Base rows: {len(base)}",
        f"Weather rows: {len(weather)}",
        f"Consolidated rows: {len(consolidated)}",
        f"Base columns: {len(base.columns)}",
        f"Shared columns: {len(shared_columns)}",
        f"Weather-only columns added: {len(weather_only_columns)}",
        f"Final columns: {len(consolidated.columns)}",
        "",
        "SHARED COLUMNS",
        "-" * 65,
    ]

    lines.extend(shared_columns)

    lines.extend([
        "",
        "VALIDATION CHECKS",
        "-" * 65,
    ])

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        lines.append(f"{check['name']}: {status}")

        if check["details"]:
            lines.append(f"  {check['details']}")

    lines.extend([
        "",
        f"Checks passed: {passed_count}/{len(checks)}",
        f"Checks failed: {failed_count}",
        "",
        "WEATHER COVERAGE",
        "-" * 65,
        f"Patches with weather context: {int(weather_counts.gt(0).sum())}",
        f"Patches without matching weather: {int(no_match.sum())}",
        "",
        "INTERPRETATION AND LIMITATIONS",
        "-" * 65,
        "This dataset consolidates separate evidence dimensions.",
        "It does not calculate a fire-risk score or predict forest damage.",
        "Satellite thermal anomalies are not verified fire incidents.",
        "Spectral change candidates are not confirmed forest degradation.",
        "Weather values summarize available detection grid-days only.",
        "ERA5 values are model-derived estimates, not local station readings.",
        "Missing weather context is retained rather than imputed.",
        "Spatial proximity does not establish causation.",
        "",
        "FINAL STATUS: " + (
            "PASS" if failed_count == 0 else "FAIL"
        ),
    ])

    REPORT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("FINAL SUMMARY")
    print("=" * 75)

    print(f"Consolidated patches: {len(consolidated)}")
    print(f"Final columns: {len(consolidated.columns)}")
    print(f"Validation checks: {passed_count}/{len(checks)} passed")
    print(f"Failed checks: {failed_count}")

    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")

    if failed_count:
        raise RuntimeError(
            "Consolidation completed but one or more checks failed."
        )

    print("\nCONSOLIDATION VALIDATION: PASS")


if __name__ == "__main__":
    main()
