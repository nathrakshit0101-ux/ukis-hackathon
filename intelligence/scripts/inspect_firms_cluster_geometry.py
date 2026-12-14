
import numpy as np
import pandas as pd

from pathlib import Path
from pyproj import Transformer
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

RADII_METRES = [500, 750]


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

    print("=" * 70)
    print("FIRMS CLUSTER GEOMETRY INSPECTION")
    print("=" * 70)

    for radius in RADII_METRES:
        cluster_sizes = []
        cluster_diameters = []

        for points in groups:
            labels = DBSCAN(
                eps=radius,
                min_samples=2,
                n_jobs=-1
            ).fit_predict(points)

            for cluster_id in np.unique(labels):
                if cluster_id == -1:
                    continue

                cluster_points = points[labels == cluster_id]

                cluster_sizes.append(len(cluster_points))

                if len(cluster_points) > 1:
                    diameter = pdist(cluster_points).max()
                    cluster_diameters.append(diameter)

        sizes = pd.Series(cluster_sizes)
        diameters = pd.Series(cluster_diameters)

        print(f"\nCLUSTER RADIUS: {radius} metres")
        print("-" * 55)

        print("Number of clusters:", len(sizes))

        print("\nCluster size distribution:")
        print(
            sizes.describe(
                percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
            ).to_string()
        )

        print("\nCluster diameter in metres:")
        print(
            diameters.describe(
                percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
            ).round(2).to_string()
        )

        print(
            "\nClusters with diameter greater than "
            f"{2 * radius} metres:",
            int((diameters > 2 * radius).sum())
        )

    print("\nInspection completed. No source data modified.")


if __name__ == "__main__":
    main()
