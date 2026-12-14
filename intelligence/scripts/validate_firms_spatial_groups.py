
import pandas as pd
import numpy as np

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"

SOURCE_FILE = (
    DATA_DIR / "firms_uttarakhand_noaa21_features.csv"
)

GROUPS_FILE = (
    DATA_DIR / "firms_uttarakhand_spatial_groups_375m.csv"
)

ASSIGNMENTS_FILE = (
    DATA_DIR / "firms_uttarakhand_spatial_group_assignments_375m.csv"
)


def main():
    print("=" * 70)
    print("FIRMS SPATIAL GROUP INDEPENDENT VALIDATION")
    print("=" * 70)

    source = pd.read_csv(SOURCE_FILE, low_memory=False)
    groups = pd.read_csv(GROUPS_FILE)
    assignments = pd.read_csv(ASSIGNMENTS_FILE)

    checks = {}

    checks["Source and assignment row counts match"] = (
        len(source) == len(assignments)
    )

    checks["Group IDs are unique"] = (
        groups["spatial_group_id"].is_unique
    )

    grouped = assignments[
        assignments["spatial_group_id"].notna()
    ]

    isolated = assignments[
        assignments["spatial_group_id"].isna()
    ]

    checks["Grouped observations match group summaries"] = (
        len(grouped) == groups["observation_count"].sum()
    )

    checks["Grouped plus isolated equals source observations"] = (
        len(grouped) + len(isolated) == len(source)
    )

    checks["No duplicate observation assignments"] = (
        not assignments.duplicated(
            [
                "latitude",
                "longitude",
                "acquisition_datetime_utc",
                "frp",
                "confidence",
                "data_source",
            ]
        ).any()
    )

    assignment_sizes = grouped.groupby(
        "spatial_group_id"
    ).size().sort_index()

    summary_sizes = groups.set_index(
        "spatial_group_id"
    )["observation_count"].sort_index()

    checks["Group sizes agree between both files"] = (
        assignment_sizes.equals(summary_sizes)
    )

    checks["All group diameters are within 375 m"] = (
        groups["diameter_metres"].max() <= 375.01
    )

    checks["No group has fewer than two observations"] = (
        groups["observation_count"].min() >= 2
    )

    checks["No missing group IDs in group summary"] = (
        groups["spatial_group_id"].notna().all()
    )

    print("\nVALIDATION RESULTS")
    print("-" * 55)

    for description, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {description}")

    print("\nDATASET SUMMARY")
    print("-" * 55)
    print("Source observations:", len(source))
    print("Assignment observations:", len(assignments))
    print("Candidate groups:", len(groups))
    print("Grouped observations:", len(grouped))
    print("Isolated observations:", len(isolated))

    print("\nGroup size distribution:")
    print(
        groups["observation_count"]
        .describe()
        .to_string()
    )

    print("\nGroup acquisition years:")
    print(
        pd.to_datetime(
            groups["acquisition_datetime_utc"],
            utc=True
        ).dt.year.value_counts().sort_index().to_string()
    )

    print("\nOverall result:")
    if all(checks.values()):
        print("SPATIAL GROUP VALIDATION PASSED")
    else:
        print("VALIDATION FAILED - investigate before proceeding")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
