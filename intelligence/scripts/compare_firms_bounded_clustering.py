
import numpy as np
import pandas as pd

from pathlib import Path
from pyproj import Transformer
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

RADII_METRES = [375, 500, 750]


def main():
    data = pd.read_csv(INPUT_FILE, low_memory=False)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32644",
        always_xy=True
    )

    data["x"], data["y"] = transformer.transform(
        data["longitude"].to_numpy(),
        data["latitude"].to_numpy()
    )

    groups = [
        group[["x", "y"]].to_numpy()
        for _, group in data.groupby("acquisition_datetime_utc")
        if len(group) > 1
    ]

    print("=" * 75)
    print("FIRMS BOUNDED-DIAMETER CLUSTERING COMPARISON")
    print("=" * 75)

    print("Input observations:", len(data))
    print("Timestamp groups:", len(groups))

    for radius in RADII_METRES:
        cluster_count = 0
        clustered_observations = 0
        singleton_observations = 0
        largest_cluster = 0
        largest_diameter = 0.0
        diameters = []

        for points in groups:
            distances = pdist(points)

            tree = linkage(
                distances,
                method="complete"
            )

            labels = fcluster(
                tree,
                t=radius,
                criterion="distance"
            )

            for label in np.unique(labels):
                cluster_points = points[labels == label]
                size = len(cluster_points)

                if size < 2:
                    singleton_observations += size
                    continue

                cluster_count += 1
                clustered_observations += size
                largest_cluster = max(largest_cluster, size)

                diameter = float(pdist(cluster_points).max())

                diameters.append(diameter)
                largest_diameter = max(
                    largest_diameter,
                    diameter
                )

        print(f"\nTHRESHOLD: {radius} metres")
        print("-" * 55)
        print("Clusters:", cluster_count)
        print("Observations in clusters:", clustered_observations)
        print("Singleton observations:", singleton_observations)
        print("Largest cluster size:", largest_cluster)
        print("Largest cluster diameter:", round(largest_diameter, 2))

        if diameters:
            print(
                "95th percentile diameter:",
                round(float(np.percentile(diameters, 95)), 2)
            )

    print("\nComparison completed. Source data unchanged.")
    print("These are spatial groups, not verified fire events.")


if __name__ == "__main__":
    main()
