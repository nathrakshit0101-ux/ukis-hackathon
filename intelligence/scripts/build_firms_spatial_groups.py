
import numpy as np
import pandas as pd

from pathlib import Path
from pyproj import Transformer
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

GROUPS_FILE = (
    OUTPUT_DIR / "firms_uttarakhand_spatial_groups_375m.csv"
)

ASSIGNMENTS_FILE = (
    OUTPUT_DIR / "firms_uttarakhand_spatial_group_assignments_375m.csv"
)

CLUSTER_DIAMETER_METRES = 375


def main():
    print("=" * 70)
    print("VANDRISHTI AI - FIRMS SPATIAL GROUP BUILDER")
    print("=" * 70)

    data = pd.read_csv(INPUT_FILE, low_memory=False)

    required = [
        "latitude",
        "longitude",
        "acquisition_datetime_utc",
        "confidence",
        "frp",
        "data_source",
        "is_night",
    ]

    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if data[required].isnull().any().any():
        raise ValueError(
            "Required fields contain missing values. "
            "Inspect the source dataset before grouping."
        )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32644",
        always_xy=True
    )

    data["x"], data["y"] = transformer.transform(
        data["longitude"].to_numpy(),
        data["latitude"].to_numpy()
    )

    data["spatial_group_id"] = None
    data["spatial_group_size"] = 1
    data["spatial_group_type"] = "Isolated observation"

    group_records = []
    group_number = 0

    timestamp_groups = data.groupby(
        "acquisition_datetime_utc",
        sort=True
    )

    print("Input observations:", len(data))
    print("Acquisition timestamps:", data[
        "acquisition_datetime_utc"
    ].nunique())
    print("Maximum cluster diameter:", CLUSTER_DIAMETER_METRES, "metres")

    for timestamp, group in timestamp_groups:
        if len(group) < 2:
            continue

        points = group[["x", "y"]].to_numpy()

        distances = pdist(points)

        tree = linkage(
            distances,
            method="complete"
        )

        labels = fcluster(
            tree,
            t=CLUSTER_DIAMETER_METRES,
            criterion="distance"
        )

        for label in np.unique(labels):
            member_indices = group.index[labels == label]
            members = data.loc[member_indices]

            if len(members) < 2:
                continue

            group_number += 1
            group_id = f"PTE{group_number:07d}"

            diameter = float(
                pdist(members[["x", "y"]].to_numpy()).max()
            )

            if diameter > CLUSTER_DIAMETER_METRES + 0.01:
                raise ValueError(
                    f"Diameter limit exceeded for {group_id}"
                )

            data.loc[
                member_indices,
                "spatial_group_id"
            ] = group_id

            data.loc[
                member_indices,
                "spatial_group_size"
            ] = len(members)

            data.loc[
                member_indices,
                "spatial_group_type"
            ] = "Same-timestamp spatial group"

            confidence_counts = (
                members["confidence"]
                .value_counts()
                .to_dict()
            )

            group_records.append({
                "spatial_group_id": group_id,
                "acquisition_datetime_utc": timestamp,
                "acquisition_date": members["acq_date"].iloc[0],
                "data_source": "|".join(
                    sorted(members["data_source"].unique())
                ),
                "observation_count": len(members),
                "centroid_latitude": members["latitude"].mean(),
                "centroid_longitude": members["longitude"].mean(),
                "min_latitude": members["latitude"].min(),
                "max_latitude": members["latitude"].max(),
                "min_longitude": members["longitude"].min(),
                "max_longitude": members["longitude"].max(),
                "diameter_metres": diameter,
                "mean_frp_mw": members["frp"].mean(),
                "median_frp_mw": members["frp"].median(),
                "max_frp_mw": members["frp"].max(),
                "high_confidence_count": confidence_counts.get("h", 0),
                "nominal_confidence_count": confidence_counts.get("n", 0),
                "low_confidence_count": confidence_counts.get("l", 0),
                "night_observation_count": int(
                    members["is_night"].sum()
                ),
                "group_interpretation": (
                    "Same-timestamp satellite thermal detections; "
                    "not a verified fire incident"
                ),
            })

    groups = pd.DataFrame(group_records)

    if groups.empty:
        raise RuntimeError("No spatial groups were generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    groups.to_csv(GROUPS_FILE, index=False)

    assignments = data.drop(
        columns=["x", "y"]
    ).copy()

    assignments.to_csv(
        ASSIGNMENTS_FILE,
        index=False
    )

    clustered_observations = int(
        groups["observation_count"].sum()
    )

    isolated_observations = (
        len(data) - clustered_observations
    )

    print("\nSPATIAL GROUPING COMPLETE")
    print("-" * 50)
    print("Total input observations:", len(data))
    print("Candidate spatial groups:", len(groups))
    print("Grouped observations:", clustered_observations)
    print("Isolated observations:", isolated_observations)
    print("Maximum observed diameter:",
          round(groups["diameter_metres"].max(), 2), "m")
    print("Largest group:",
          groups["observation_count"].max(), "observations")

    print("\nOutput files:")
    print(GROUPS_FILE)
    print(ASSIGNMENTS_FILE)

    print("\nValidation:")
    print(
        "Observation count preserved:",
        len(assignments) == len(data)
    )
    print(
        "No duplicate group IDs:",
        groups["spatial_group_id"].is_unique
    )
    print(
        "All group diameters within limit:",
        bool(
            (groups["diameter_metres"]
             <= CLUSTER_DIAMETER_METRES + 0.01).all()
        )
    )
    print(
        "Grouped + isolated observations:",
        clustered_observations + isolated_observations
    )

    print("\nInterpretation: candidate spatial groups, not verified fires.")


if __name__ == "__main__":
    main()
