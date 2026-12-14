
"""
VANDRISHTI AI
INCREMENTAL FIXED-BASELINE FIRE-WEATHER INDEX

Purpose:
    1. Read the extended ERA5 weather-feature dataset.
    2. Build reference distributions using ONLY 2023-03-01 to 2025-12-31.
    3. Score all dates against those frozen baseline distributions.
    4. Compare historical scores against the existing fixed-baseline index.
    5. Save a separate, versioned output through 2026-11-29.
    6. Preserve the original index and report.

Important:
    This is relative environmental screening, not calibrated fire
    probability, confirmed fire occurrence, or a forecast.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-29_incremental.csv"
)

ORIGINAL_INDEX_FILE = (
    BASE_DIR / "data" / "processed"
    / "fire_weather_fixed_baseline_index_2023-03-01_2026-11-25.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "fire_weather_fixed_baseline_index_2023-03-01_2026-11-29_incremental.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "fire_weather_fixed_baseline_index_incremental_validation.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

BASELINE_START = pd.Timestamp("2023-03-01")
BASELINE_END = pd.Timestamp("2025-12-31")

EXPECTED_LOCATIONS = 78
EXPECTED_INPUT_END = pd.Timestamp("2026-11-29")

MIN_REFERENCE_OBSERVATIONS = 100

VARIABLES = {
    "heat": {
        "temperature_7d_mean": 1,
    },
    "atmospheric_dryness": {
        "vapour_pressure_deficit_7d_mean": 1,
        "relative_humidity_7d_mean": -1,
    },
    "fuel_dryness": {
        "precipitation_7d_sum_mm": -1,
        "precipitation_14d_sum_mm": -1,
        "days_since_rain_ge_1mm": 1,
    },
    "wind": {
        "wind_speed_7d_mean": 1,
    },
}

COMPONENT_COLUMNS = {
    "heat": "heat_component",
    "atmospheric_dryness": "atmospheric_dryness_component",
    "fuel_dryness": "fuel_dryness_component",
    "wind": "wind_component",
}

COMPONENT_OUTPUT_COLUMNS = list(COMPONENT_COLUMNS.values())

VALID_CATEGORIES = [
    "LOW_RELATIVE",
    "MODERATE_RELATIVE",
    "ELEVATED_RELATIVE",
    "HIGH_RELATIVE",
    "VERY_HIGH_RELATIVE",
]

REQUIRED_COLUMNS = {
    "date",
    "location_id",
    "season",
    "temperature_7d_mean",
    "vapour_pressure_deficit_7d_mean",
    "relative_humidity_7d_mean",
    "precipitation_7d_sum_mm",
    "precipitation_14d_sum_mm",
    "days_since_rain_ge_1mm",
    "wind_speed_7d_mean",
}

HISTORICAL_COMPARISON_COLUMNS = [
    *COMPONENT_OUTPUT_COLUMNS,
    "relative_hazard_index",
    "baseline_composite_percentile",
]


# ============================================================
# SAFE OUTPUT HELPERS
# ============================================================

def atomic_csv_write(dataframe, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        dataframe.to_csv(temporary_path, index=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_json_write(data, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".json.tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(
                data,
                handle,
                indent=2,
                ensure_ascii=False,
                default=lambda value: (
                    value.item()
                    if isinstance(value, np.generic)
                    else str(value)
                ),
            )

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()


# ============================================================
# SCORING FUNCTIONS
# ============================================================

def empirical_percentile(value, reference):
    """Calculate a mid-rank empirical percentile."""

    if pd.isna(value):
        return np.nan

    reference = np.asarray(reference, dtype=float)
    reference = reference[np.isfinite(reference)]

    if len(reference) == 0:
        return np.nan

    left = np.searchsorted(reference, value, side="left")
    right = np.searchsorted(reference, value, side="right")

    return float(
        ((left + right) / (2 * len(reference))) * 100
    )


def assign_category(percentile):
    if pd.isna(percentile):
        return "NOT_AVAILABLE"

    if percentile < 20:
        return "LOW_RELATIVE"

    if percentile < 40:
        return "MODERATE_RELATIVE"

    if percentile < 60:
        return "ELEVATED_RELATIVE"

    if percentile < 80:
        return "HIGH_RELATIVE"

    return "VERY_HIGH_RELATIVE"


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_and_validate_input():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if not ORIGINAL_INDEX_FILE.exists():
        raise FileNotFoundError(
            "Original fixed-baseline index is required for "
            "historical consistency verification:\n"
            f"{ORIGINAL_INDEX_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))

    if missing:
        raise ValueError(
            f"Extended feature file is missing columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise",
    ).dt.normalize()

    df["location_id"] = df["location_id"].astype(str)

    if df["location_id"].isna().any():
        raise ValueError("Missing location IDs found.")

    if df["season"].isna().any():
        raise ValueError("Missing season values found.")

    if df.duplicated(["location_id", "date"]).any():
        raise ValueError("Duplicate location/date records found.")

    if df["location_id"].nunique() != EXPECTED_LOCATIONS:
        raise ValueError(
            f"Expected {EXPECTED_LOCATIONS} locations; "
            f"found {df['location_id'].nunique()}."
        )

    if df["date"].min() != pd.Timestamp("2023-03-01"):
        raise ValueError("Unexpected feature dataset start date.")

    if df["date"].max() != EXPECTED_INPUT_END:
        raise ValueError(
            f"Expected endpoint {EXPECTED_INPUT_END.date()}, "
            f"found {df['date'].max().date()}."
        )

    df = df.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    return df


# ============================================================
# FROZEN BASELINE REFERENCES
# ============================================================

def build_reference_distributions(baseline):
    """
    Build location-season distributions using baseline rows only.
    """

    references = {}

    grouped = baseline.groupby(
        ["location_id", "season"],
        observed=True,
        sort=False,
    )

    for (location, season), group in grouped:

        key = (location, season)
        references[key] = {}

        for component_variables in VARIABLES.values():

            for column, direction in component_variables.items():

                values = pd.to_numeric(
                    group[column],
                    errors="coerce",
                ).dropna().to_numpy(dtype=float)

                if direction == -1:
                    values = -values

                values = np.sort(values)

                if len(values) < MIN_REFERENCE_OBSERVATIONS:
                    raise ValueError(
                        "Insufficient baseline reference observations: "
                        f"{location}, {season}, {column}: {len(values)}"
                    )

                references[key][column] = values

    return references


def reference_fingerprints(references):
    """
    Produce reproducibility fingerprints for the frozen distributions.
    """

    fingerprints = {}

    for (location, season), variable_references in sorted(
        references.items()
    ):

        group_key = f"{location}|{season}"
        fingerprints[group_key] = {}

        for column, values in sorted(variable_references.items()):

            digest = hashlib.sha256(
                np.asarray(values, dtype="<f8").tobytes()
            ).hexdigest()

            fingerprints[group_key][column] = {
                "observations": int(len(values)),
                "sha256": digest,
            }

    return fingerprints


# ============================================================
# COMPONENT SCORING
# ============================================================

def calculate_component_scores(df, references):

    output = df[
        ["date", "location_id", "season"]
    ].copy()

    for column in COMPONENT_OUTPUT_COLUMNS:
        output[column] = np.nan

    for index, row in df.iterrows():

        key = (row["location_id"], row["season"])

        if key not in references:
            continue

        for component_name, component_variables in VARIABLES.items():

            variable_scores = []

            for column, direction in component_variables.items():

                value = pd.to_numeric(
                    pd.Series([row[column]]),
                    errors="coerce",
                ).iloc[0]

                if pd.isna(value):
                    variable_scores = []
                    break

                if direction == -1:
                    value = -value

                score = empirical_percentile(
                    value,
                    references[key][column],
                )

                if pd.isna(score):
                    variable_scores = []
                    break

                variable_scores.append(score)

            if variable_scores:

                output.at[
                    index,
                    COMPONENT_COLUMNS[component_name],
                ] = float(np.mean(variable_scores))

    return output


# ============================================================
# COMPOSITE BASELINE REFERENCES
# ============================================================

def build_composite_references(output, baseline_mask):

    baseline_scores = output.loc[
        baseline_mask
        & output["relative_hazard_index"].notna()
    ]

    composite_references = {}

    grouped = baseline_scores.groupby(
        ["location_id", "season"],
        observed=True,
        sort=False,
    )

    for (location, season), group in grouped:

        values = np.sort(
            group["relative_hazard_index"]
            .dropna()
            .to_numpy(dtype=float)
        )

        if len(values) < MIN_REFERENCE_OBSERVATIONS:
            raise ValueError(
                "Insufficient composite baseline observations: "
                f"{location}, {season}: {len(values)}"
            )

        composite_references[(location, season)] = values

    return composite_references


# ============================================================
# HISTORICAL CONSISTENCY VERIFICATION
# ============================================================

def compare_with_original_index(output):

    original = pd.read_csv(ORIGINAL_INDEX_FILE)

    required_original = {
        "date",
        "location_id",
        "relative_hazard_category",
        *HISTORICAL_COMPARISON_COLUMNS,
    }

    missing = sorted(required_original - set(original.columns))

    if missing:
        raise ValueError(
            "Original index is missing comparison columns: "
            f"{missing}"
        )

    original["date"] = pd.to_datetime(
        original["date"],
        errors="raise",
    ).dt.normalize()

    original["location_id"] = (
        original["location_id"].astype(str)
    )

    old = original[
        original["date"] <= pd.Timestamp("2026-11-25")
    ].copy()

    new = output[
        output["date"] <= pd.Timestamp("2026-11-25")
    ].copy()

    old = old.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    new = new.sort_values(
        ["location_id", "date"]
    ).reset_index(drop=True)

    if len(old) != len(new):
        raise ValueError(
            "Historical comparison row counts differ: "
            f"original={len(old)}, incremental={len(new)}"
        )

    old_keys = old[["location_id", "date"]]
    new_keys = new[["location_id", "date"]]

    if not old_keys.equals(new_keys):
        raise ValueError(
            "Historical location/date keys do not match "
            "the original index."
        )

    numeric_comparisons = {}

    for column in HISTORICAL_COMPARISON_COLUMNS:

        old_values = pd.to_numeric(
            old[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        new_values = pd.to_numeric(
            new[column],
            errors="coerce",
        ).to_numpy(dtype=float)

        equal = np.allclose(
            old_values,
            new_values,
            rtol=0,
            atol=1e-9,
            equal_nan=True,
        )

        numeric_comparisons[column] = bool(equal)

    category_match = (
        old["relative_hazard_category"]
        .fillna("NOT_AVAILABLE")
        .astype(str)
        .equals(
            new["relative_hazard_category"]
            .fillna("NOT_AVAILABLE")
            .astype(str)
        )
    )

    return {
        "historical_rows_compared": int(len(old)),
        "historical_numeric_comparisons": numeric_comparisons,
        "historical_categories_match": bool(category_match),
        "historical_scores_unchanged": bool(
            all(numeric_comparisons.values())
            and category_match
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VANDRISHTI AI - INCREMENTAL FIXED-BASELINE INDEX")
    print("=" * 65)

    # Never overwrite an existing versioned index.
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            "Incremental index output already exists. "
            "Refusing to overwrite:\n"
            f"{OUTPUT_FILE}"
        )

    df = load_and_validate_input()

    print("Input rows:", len(df))
    print("Locations:", df["location_id"].nunique())
    print("Input date range:", df["date"].min(), "to", df["date"].max())

    baseline_mask = df["date"].between(
        BASELINE_START,
        BASELINE_END,
    )

    baseline = df.loc[baseline_mask].copy()

    if baseline.empty:
        raise ValueError("Frozen baseline period contains no rows.")

    print("\nFrozen baseline:")
    print("Start:", BASELINE_START.date())
    print("End:", BASELINE_END.date())
    print("Baseline rows:", len(baseline))

    print("\nBuilding frozen location-season references...")

    references = build_reference_distributions(baseline)

    print("Reference groups:", len(references))

    if len(references) != EXPECTED_LOCATIONS * 4:
        raise ValueError(
            "Expected four seasonal reference groups for every location. "
            f"Found {len(references)}."
        )

    fingerprints = reference_fingerprints(references)

    print("\nCalculating component scores...")

    output = calculate_component_scores(
        df,
        references,
    )

    # All four components must be present.
    output["relative_hazard_index"] = (
        output[COMPONENT_OUTPUT_COLUMNS].mean(
            axis=1,
            skipna=False,
        )
    )

    output["index_status"] = np.where(
        output["relative_hazard_index"].notna(),
        "VALID",
        "NOT_AVAILABLE",
    )

    baseline_index_mask = (
        baseline_mask
        & output["relative_hazard_index"].notna()
    )

    print("\nBuilding frozen composite reference distributions...")

    composite_references = build_composite_references(
        output,
        baseline_index_mask,
    )

    if len(composite_references) != EXPECTED_LOCATIONS * 4:
        raise ValueError(
            "Expected 312 composite reference groups. "
            f"Found {len(composite_references)}."
        )

    category_percentiles = []

    for _, row in output.iterrows():

        score = row["relative_hazard_index"]
        key = (row["location_id"], row["season"])

        if pd.isna(score) or key not in composite_references:
            category_percentiles.append(np.nan)
            continue

        percentile = empirical_percentile(
            score,
            composite_references[key],
        )

        category_percentiles.append(percentile)

    output["baseline_composite_percentile"] = (
        category_percentiles
    )

    output["relative_hazard_category"] = (
        output["baseline_composite_percentile"]
        .apply(assign_category)
    )

    output["baseline_period"] = (
        f"{BASELINE_START.date()} to {BASELINE_END.date()}"
    )

    output["scoring_method"] = (
        "FROZEN_LOCATION_SEASON_BASELINE"
    )

    output["period_role"] = np.where(
        output["date"].between(
            BASELINE_START,
            BASELINE_END,
        ),
        "BASELINE_REFERENCE",
        np.where(
            output["date"] > BASELINE_END,
            "POST_BASELINE_EVALUATION",
            "OUTSIDE_BASELINE",
        ),
    )

    # --------------------------------------------------------
    # HISTORICAL CONSISTENCY
    # --------------------------------------------------------

    print("\nComparing historical scores with original index...")

    historical_comparison = compare_with_original_index(output)

    print(
        "Historical rows compared:",
        historical_comparison["historical_rows_compared"],
    )

    for column, passed in (
        historical_comparison[
            "historical_numeric_comparisons"
        ].items()
    ):
        print(
            f"{column}:",
            "PASS" if passed else "FAIL",
        )

    print(
        "Historical categories:",
        "PASS"
        if historical_comparison["historical_categories_match"]
        else "FAIL",
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    valid_mask = output["index_status"] == "VALID"

    baseline_output = output[
        output["period_role"] == "BASELINE_REFERENCE"
    ]

    evaluation_output = output[
        output["period_role"] == "POST_BASELINE_EVALUATION"
    ]

    category_counts = {
        str(key): int(value)
        for key, value in (
            output["relative_hazard_category"]
            .value_counts()
            .items()
        )
    }

    valid_scores = output.loc[
        valid_mask,
        "relative_hazard_index",
    ]

    checks = {
        "78_locations_present": bool(
            output["location_id"].nunique() == EXPECTED_LOCATIONS
        ),
        "no_duplicate_location_dates": bool(
            not output.duplicated(
                ["location_id", "date"]
            ).any()
        ),
        "four_components_present": bool(
            all(
                column in output.columns
                for column in COMPONENT_OUTPUT_COLUMNS
            )
        ),
        "valid_indices_within_0_100": bool(
            valid_scores.between(0, 100).all()
        ),
        "valid_categories_only": bool(
            set(output["relative_hazard_category"].unique())
            <= set(VALID_CATEGORIES + ["NOT_AVAILABLE"])
        ),
        "baseline_period_present": bool(
            not baseline_output.empty
        ),
        "post_baseline_period_present": bool(
            not evaluation_output.empty
        ),
        "baseline_precedes_evaluation": bool(
            not evaluation_output.empty
            and BASELINE_END < evaluation_output["date"].min()
        ),
        "all_78_locations_have_reference_groups": bool(
            len(references) == EXPECTED_LOCATIONS * 4
            and len(composite_references) == EXPECTED_LOCATIONS * 4
        ),
        "historical_scores_match_original": bool(
            historical_comparison["historical_scores_unchanged"]
        ),
    }

    print("\nVALIDATION CHECKS")

    for name, passed in checks.items():
        print(
            ("PASS" if passed else "FAIL"),
            "-",
            name,
        )

    if not all(checks.values()):
        raise RuntimeError(
            "Incremental fixed-baseline index validation failed. "
            "No output index or success report was written."
        )

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    report = {
        "dataset": "VanDrishti AI incremental fixed-baseline fire-weather index",
        "version": "1.1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(INPUT_FILE),
        "original_index_file": str(ORIGINAL_INDEX_FILE),
        "output_file": str(OUTPUT_FILE),
        "baseline_start": str(BASELINE_START.date()),
        "baseline_end": str(BASELINE_END.date()),
        "evaluation_start": str(evaluation_output["date"].min().date()),
        "evaluation_end": str(evaluation_output["date"].max().date()),
        "input_rows": int(len(df)),
        "output_rows": int(len(output)),
        "locations": int(output["location_id"].nunique()),
        "reference_groups": int(len(references)),
        "composite_reference_groups": int(len(composite_references)),
        "baseline_rows": int(len(baseline_output)),
        "post_baseline_rows": int(len(evaluation_output)),
        "valid_index_rows": int(valid_mask.sum()),
        "unavailable_rows": int((~valid_mask).sum()),
        "category_counts": category_counts,
        "index_min": (
            float(valid_scores.min())
            if not valid_scores.empty else None
        ),
        "index_median": (
            float(valid_scores.median())
            if not valid_scores.empty else None
        ),
        "index_max": (
            float(valid_scores.max())
            if not valid_scores.empty else None
        ),
        "historical_consistency": historical_comparison,
        "reference_distribution_fingerprints": fingerprints,
        "method": {
            "component_scoring": (
                "Empirical mid-rank percentiles against "
                "2023-2025 frozen location-season variable distributions"
            ),
            "composite": (
                "Equal-weight mean of four components; "
                "all four components are required"
            ),
            "category_scoring": (
                "Composite empirical percentiles against frozen "
                "2023-2025 location-season composite distributions"
            ),
            "missing_data": (
                "No imputation; incomplete components and indices "
                "remain unavailable"
            ),
        },
        "validation_checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "limitations": [
            "ERA5 variables are reanalysis/model-derived, not station observations.",
            "The index is relative environmental screening, not fire probability.",
            "The index is not calibrated against independently verified fire labels.",
            "FIRMS detections are thermal anomalies, not verified fire incidents.",
            "The baseline is specific to the available 2023-2025 historical period.",
            "The 2026 evaluation is retrospective, not a forecast.",
            "Prospective scoring requires a weather forecast data source.",
            "Percentile categories indicate historical relative position, not calibrated danger levels.",
        ],
    }

    # Write CSV only after all validations pass.
    atomic_csv_write(output, OUTPUT_FILE)

    # Write report after the CSV.
    atomic_json_write(report, REPORT_FILE)

    print("\n" + "=" * 65)
    print("INCREMENTAL FIXED-BASELINE INDEX COMPLETE")
    print("=" * 65)

    print("Input rows:", len(df))
    print("Output rows:", len(output))
    print("Locations:", output["location_id"].nunique())
    print("Baseline rows:", len(baseline_output))
    print("Post-baseline rows:", len(evaluation_output))
    print("Valid index rows:", int(valid_mask.sum()))
    print("Unavailable rows:", int((~valid_mask).sum()))

    print("\nCategory counts:")

    for category in VALID_CATEGORIES + ["NOT_AVAILABLE"]:
        print(
            f"{category}:",
            category_counts.get(category, 0),
        )

    print("\nHistorical consistency:")
    print(
        "Unchanged:",
        historical_comparison["historical_scores_unchanged"],
    )

    print("\nSaved files:")
    print("Index:", OUTPUT_FILE)
    print("Validation report:", REPORT_FILE)

    print("\nOverall: PASS")


if __name__ == "__main__":
    main()
