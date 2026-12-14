
import numpy as np
import pandas as pd

from pathlib import Path
from pyproj import Transformer
from sklearn.cluster import DBSCAN


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

RADII_METRES = [375, 500, 750, 1000]


def main():
    print("=" * 65)
    print("FIRMS SPATIAL CLUSTER RADIUS COMPARISON")
    print("=" * 65)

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

    print("Input observations:", len(data))
    print("Timestamp groups analysed:", len(groups))
    print("Observations in multi-detection groups:",
          sum(len(group) for group in groups))

    print("\nRadius comparison")
    print("-" * 95)
    print(
        f"{'Radius':>10} | {'Clusters':>10} | "
        f"{'Clustered observations':>24} | "
        f"{'Noise observations':>20} | {'Largest cluster':>16}"
    )
    print("-" * 95)

    for radius in RADII_METRES:
        total_clusters = 0
        total_clustered = 0
        total_noise = 0
        largest_cluster = 0

        for points in groups:
            labels = DBSCAN(
                eps=radius,
                min_samples=2,
                n_jobs=-1
            ).fit_predict(points)

            cluster_labels, counts = np.unique(
                labels[labels != -1],
                return_counts=True
            )

            total_clusters += len(cluster_labels)
            total_clustered += int(counts.sum())
            total_noise += int((labels == -1).sum())

            if len(counts):
                largest_cluster = max(
                    largest_cluster,
                    int(counts.max())
                )

        print(
            f"{radius:>7} m | "
            f"{total_clusters:>10} | "
            f"{total_clustered:>24} | "
            f"{total_noise:>20} | "
            f"{largest_cluster:>16}"
        )

    print("\nDiagnostic completed.")
    print("No input datasets were modified.")
    print("Clusters are candidate spatial groups, not verified fires.")


if __name__ == "__main__":
    main()
