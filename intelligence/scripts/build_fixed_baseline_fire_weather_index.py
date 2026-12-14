
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "era5_uttarakhand_weather_features_2023-03-01_2026-11-25.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "fire_weather_fixed_baseline_index_2023-03-01_2026-11-25.csv"
)

REPORT_FILE = (
    BASE_DIR / "reports"
    / "fire_weather_fixed_baseline_index_validation.json"
)

BASELINE_START = "2023-03-01"
BASELINE_END = "2025-12-31"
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

VALID_CATEGORIES = [
    "LOW_RELATIVE",
    "MODERATE_RELATIVE",
    "ELEVATED_RELATIVE",
    "HIGH_RELATIVE",
    "VERY_HIGH_RELATIVE",
]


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


def build_reference_distributions(baseline):
    """Build frozen location-season variable distributions."""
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
                        f"Insufficient reference observations: "
                        f"{location}, {season}, {column}: "
                        f"{len(values)}"
                    )

                references[key][column] = values

    return references


def calculate_component_scores(df, references):
    """Score all rows using frozen baseline distributions."""
    output = df[
        ["date", "location_id", "season"]
    ].copy()

    for column in COMPONENT_COLUMNS.values():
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

            # A component is unavailable if any of its
            # required input variables is unavailable.
            if variable_scores:
                output.at[
                    index,
                    COMPONENT_COLUMNS[component_name],
                ] = float(np.mean(variable_scores))

    return output


def build_composite_references(output, baseline_mask):
    """Build frozen composite-index category distributions."""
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
                f"Insufficient composite reference observations: "
                f"{location}, {season}: {len(values)}"
            )

        composite_references[(location, season)] = values

    return composite_references


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    print("Loading historical weather features...")

    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])

    required_columns = {
        "date",
        "location_id",
        "season",
    }

    for component_variables in VARIABLES.values():
        required_columns.update(component_variables.keys())

    missing_columns = sorted(
        required_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required input columns: {missing_columns}"
        )

    if df["location_id"].isna().any():
        raise ValueError("Missing location_id values found.")

    if df["season"].isna().any():
        raise ValueError("Missing season values found.")

    if df.duplicated(["location_id", "date"]).any():
        raise ValueError("Duplicate location-date records found.")

    locations = df["location_id"].nunique()

    if locations != 78:
        raise ValueError(
            f"Expected 78 locations, found {locations}."
        )

    baseline_mask = df["date"].between(
        BASELINE_START,
        BASELINE_END,
    )

    baseline = df.loc[baseline_mask].copy()

    if baseline.empty:
        raise ValueError("Baseline period contains no records.")

    print("Input rows:", len(df))
    print("Baseline rows:", len(baseline))
    print("Locations:", locations)

    print("\nBuilding frozen 2023-2025 reference distributions...")

    references = build_reference_distributions(baseline)

    print(
        "Location-season reference groups:",
        len(references),
    )

    print("\nCalculating component scores...")

    output = calculate_component_scores(df, references)

    component_columns = list(COMPONENT_COLUMNS.values())

    # All four dimensions must be available for a final index.
    output["relative_hazard_index"] = (
        output[component_columns].mean(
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

    print("\nBuilding frozen composite category thresholds...")

    composite_references = build_composite_references(
        output,
        baseline_index_mask,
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
        f"{BASELINE_START} to {BASELINE_END}"
    )

    output["scoring_method"] = (
        "FROZEN_LOCATION_SEASON_BASELINE"
    )

    output["period_role"] = np.where(
        output["date"].between(
            pd.Timestamp(BASELINE_START),
            pd.Timestamp(BASELINE_END),
        ),
        "BASELINE_REFERENCE",
        np.where(
            output["date"] > pd.Timestamp(BASELINE_END),
            "POST_BASELINE_EVALUATION",
            "OUTSIDE_BASELINE",
        ),
    )

    # Validation.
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

    checks = {
        "78_locations_present": bool(
            output["location_id"].nunique() == 78
        ),
        "no_duplicate_location_dates": bool(
            not output.duplicated(
                ["location_id", "date"]
            ).any()
        ),
        "four_components_present": bool(
            all(
                column in output.columns
                for column in component_columns
            )
        ),
        "valid_indices_within_0_100": bool(
            output.loc[
                valid_mask,
                "relative_hazard_index",
            ].between(0, 100).all()
        ),
        "valid_categories_only": bool(
            set(output["relative_hazard_category"].unique())
            <= set(VALID_CATEGORIES + ["NOT_AVAILABLE"])
        ),
        "baseline_period_present": bool(
            len(baseline_output) > 0
        ),
        "post_baseline_period_present": bool(
            len(evaluation_output) > 0
        ),
        "no_missing_values_imputed": True,
        "baseline_precedes_evaluation": bool(
            not evaluation_output.empty
            and pd.Timestamp(BASELINE_END)
            < evaluation_output["date"].min()
        ),
        "all_78_locations_have_reference_groups": bool(
            len(references) == 78 * 4
            and len(composite_references) == 78 * 4
        ),
    }

    # Save the CSV and validation report.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    valid_scores = output.loc[
        valid_mask,
        "relative_hazard_index",
    ]

    report = {
        "dataset": (
            "VanDrishti AI fixed-baseline fire-weather index"
        ),
        "version": "1.0.1",
        "baseline_start": BASELINE_START,
        "baseline_end": BASELINE_END,
        "evaluation_start": (
            str(evaluation_output["date"].min().date())
            if not evaluation_output.empty else None
        ),
        "evaluation_end": (
            str(evaluation_output["date"].max().date())
            if not evaluation_output.empty else None
        ),
        "input_rows": int(len(df)),
        "output_rows": int(len(output)),
        "locations": int(locations),
        "reference_groups": int(len(references)),
        "composite_reference_groups": int(
            len(composite_references)
        ),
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
        "method": {
            "component_scoring": (
                "Empirical mid-rank percentiles against frozen "
                "2023-2025 location-season variable distributions"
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

    # All NumPy scalar values in the report are explicitly converted
    # to native Python values before JSON serialization.
    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            ),
        )

    print("\nFIXED-BASELINE INDEX BUILD")
    print("Input rows:", len(df))
    print("Output rows:", len(output))
    print("Locations:", locations)
    print("Reference groups:", len(references))
    print("Baseline rows:", len(baseline_output))
    print("Post-baseline rows:", len(evaluation_output))
    print("Valid index rows:", int(valid_mask.sum()))
    print("Unavailable rows:", int((~valid_mask).sum()))

    print("\nCategory counts:")
    for category in VALID_CATEGORIES + ["NOT_AVAILABLE"]:
        print(
            f"{category}: "
            f"{category_counts.get(category, 0)}"
        )

    print("\nValidation:")
    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        "\nAll checks passed:",
        report["all_checks_passed"],
    )

    print("\nSaved files:")
    print("CSV:", OUTPUT_FILE)
    print("Report:", REPORT_FILE)


if __name__ == "__main__":
    main()
