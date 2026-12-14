
"""
VANDRISHTI AI
FIRE EVENT DETECTION AND GROUPING ENGINE
SPATIAL QUALITY + OBSERVATION ASSIGNMENT + CORRECTED VALIDATION

Input:
    data/processed/firms_uttarakhand_noaa21_features.csv

Outputs:
    data/processed/fire_intelligence/
        fire_events.csv
        fire_events.json
        fire_events.geojson
        fire_event_observation_assignments.csv

    reports/
        fire_event_intelligence_validation.txt

IMPORTANT:
    These are candidate groups of satellite thermal anomalies.
    They are NOT independently verified forest fires.

    Daily clusters have a maximum pairwise diameter of 750 metres.
    Each event can contain only one daily cluster per acquisition date.
    Event bounding-box diagonal cannot exceed 2,000 metres.

    Event IDs are regenerated on each complete dataset build.
"""

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd

from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "firms_uttarakhand_noaa21_features.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "fire_intelligence"
)

STAGING_DIR = OUTPUT_DIR / "_staging"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STAGING_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = OUTPUT_DIR / "fire_events.csv"
JSON_OUTPUT = OUTPUT_DIR / "fire_events.json"
GEOJSON_OUTPUT = OUTPUT_DIR / "fire_events.geojson"

ASSIGNMENTS_OUTPUT = (
    OUTPUT_DIR / "fire_event_observation_assignments.csv"
)

STAGING_CSV = STAGING_DIR / "fire_events.csv"
STAGING_JSON = STAGING_DIR / "fire_events.json"
STAGING_GEOJSON = STAGING_DIR / "fire_events.geojson"

STAGING_ASSIGNMENTS_CSV = (
    STAGING_DIR / "fire_event_observation_assignments.csv"
)

VALIDATION_OUTPUT = (
    REPORT_DIR / "fire_event_intelligence_validation.txt"
)

SAME_DAY_DISTANCE_METRES = 750
CROSS_DAY_DISTANCE_METRES = 1000
MAX_EVENT_SPREAD_METRES = 2000
MAX_DATE_GAP_DAYS = 2

CENTRE_LATITUDE = 30.0
CENTRE_LONGITUDE = 79.2

REQUIRED_COLUMNS = [
    "latitude",
    "longitude",
    "acq_date",
    "confidence_label",
    "frp",
    "acquisition_datetime_utc",
]


# ============================================================
# 2. CONSTRAINED UNION-FIND
# ============================================================

class ConstrainedUnionFind:
    """
    Maintains candidate event components.

    Constraints:
        1. One daily cluster per date in each event.
        2. Event bounding-box diagonal <= 2,000 metres.

    Multiple observations within one daily cluster are valid.
    """

    def __init__(self, clusters):

        size = len(clusters)

        self.parent = list(range(size))
        self.rank = [0] * size

        self.dates = []
        self.bounds = []

        for row in clusters.itertuples(index=False):

            self.dates.append({str(row.date)})

            self.bounds.append({
                "min_x": float(row.min_x),
                "max_x": float(row.max_x),
                "min_y": float(row.min_y),
                "max_y": float(row.max_y),
            })

    def find(self, item):

        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])

        return self.parent[item]

    @staticmethod
    def combined_bounds(first, second):

        return {
            "min_x": min(first["min_x"], second["min_x"]),
            "max_x": max(first["max_x"], second["max_x"]),
            "min_y": min(first["min_y"], second["min_y"]),
            "max_y": max(first["max_y"], second["max_y"]),
        }

    @staticmethod
    def bounds_diagonal(bounds):

        width = bounds["max_x"] - bounds["min_x"]
        height = bounds["max_y"] - bounds["min_y"]

        return float(np.hypot(width, height))

    def union(self, first, second):

        root_a = self.find(first)
        root_b = self.find(second)

        if root_a == root_b:
            return "ALREADY_CONNECTED"

        if self.dates[root_a] & self.dates[root_b]:
            return "SAME_DATE_REJECTED"

        combined = self.combined_bounds(
            self.bounds[root_a],
            self.bounds[root_b],
        )

        if (
            self.bounds_diagonal(combined)
            > MAX_EVENT_SPREAD_METRES
        ):
            return "SPREAD_REJECTED"

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1

        self.dates[root_a].update(self.dates[root_b])
        self.bounds[root_a] = combined

        return "MERGED"


# ============================================================
# 3. LOAD AND VALIDATE INPUT DATA
# ============================================================

def load_data():

    print("\nLoading FIRMS feature dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE,
        low_memory=False,
    )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    original_count = len(data)

    # Preserve the original CSV row number.
    # Row 1 is the CSV header, so data starts at row 2.
    data["source_row_number"] = np.arange(
        2,
        original_count + 2,
        dtype=np.int64,
    )

    data["latitude"] = pd.to_numeric(
        data["latitude"],
        errors="coerce",
    )

    data["longitude"] = pd.to_numeric(
        data["longitude"],
        errors="coerce",
    )

    data["frp"] = pd.to_numeric(
        data["frp"],
        errors="coerce",
    )

    data["acquisition_datetime_utc"] = pd.to_datetime(
        data["acquisition_datetime_utc"],
        errors="coerce",
        utc=True,
    )

    parsed_dates = pd.to_datetime(
        data["acq_date"],
        errors="coerce",
    )

    data["acq_date"] = parsed_dates.dt.strftime(
        "%Y-%m-%d"
    )

    valid = (
        data["latitude"].between(-90, 90)
        & data["longitude"].between(-180, 180)
        & data["acquisition_datetime_utc"].notna()
        & data["acq_date"].notna()
    )

    removed = int((~valid).sum())

    data = data.loc[valid].copy()
    data.reset_index(drop=True, inplace=True)

    if data.empty:
        raise ValueError(
            "No valid FIRMS observations remain."
        )

    if not data["source_row_number"].is_unique:
        raise ValueError(
            "Source row identifiers are not unique."
        )

    print(f"Original observations: {original_count:,}")
    print(f"Valid observations:    {len(data):,}")
    print(f"Invalid rows removed:  {removed:,}")

    return data, original_count, removed


# ============================================================
# 4. PROJECT COORDINATES INTO METRES
# ============================================================

def project_coordinates(data):

    local_crs = CRS.from_proj4(
        f"+proj=aeqd "
        f"+lat_0={CENTRE_LATITUDE} "
        f"+lon_0={CENTRE_LONGITUDE} "
        f"+datum=WGS84 +units=m +no_defs"
    )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    )

    x, y = transformer.transform(
        data["longitude"].to_numpy(),
        data["latitude"].to_numpy(),
    )

    data["projected_x"] = x
    data["projected_y"] = y

    return data


# ============================================================
# 5. DIAMETER-CONSTRAINED DAILY CLUSTERING
# ============================================================

def split_component_by_diameter(
    coordinates,
    positions,
    timestamps,
):
    """
    Greedy deterministic partition.

    Every new observation must be within 750 metres of
    every existing observation in its assigned cluster.
    """

    ordered_positions = sorted(
        positions,
        key=lambda position: (
            timestamps[position],
            coordinates[position, 0],
            coordinates[position, 1],
        ),
    )

    subclusters = []

    for position in ordered_positions:

        point = coordinates[position]

        best_cluster = None
        best_maximum_distance = float("inf")

        for cluster_number, members in enumerate(subclusters):

            member_coordinates = coordinates[members]

            distances = np.hypot(
                member_coordinates[:, 0] - point[0],
                member_coordinates[:, 1] - point[1],
            )

            maximum_distance = float(distances.max())

            if (
                maximum_distance <= SAME_DAY_DISTANCE_METRES
                and maximum_distance < best_maximum_distance
            ):
                best_cluster = cluster_number
                best_maximum_distance = maximum_distance

        if best_cluster is None:
            subclusters.append([position])
        else:
            subclusters[best_cluster].append(position)

    return subclusters


def build_daily_clusters(data):

    print("\nBuilding diameter-constrained daily clusters...")

    data["daily_cluster"] = -1

    cluster_records = []
    next_cluster_id = 0

    grouped = data.groupby(
        "acq_date",
        sort=True,
    )

    for acquisition_date, group in grouped:

        indices = group.index.to_numpy()

        coordinates = group[
            ["projected_x", "projected_y"]
        ].to_numpy()

        # These timestamps are local to this date group.
        group_timestamps = (
            group["acquisition_datetime_utc"].tolist()
        )

        model = DBSCAN(
            eps=SAME_DAY_DISTANCE_METRES,
            min_samples=1,
            metric="euclidean",
            algorithm="kd_tree",
            n_jobs=-1,
        )

        labels = model.fit_predict(coordinates)

        final_daily_clusters = []

        for local_label in np.unique(labels):

            component_positions = np.where(
                labels == local_label
            )[0]

            subclusters = split_component_by_diameter(
                coordinates,
                component_positions,
                group_timestamps,
            )

            final_daily_clusters.extend(subclusters)

        for local_positions in final_daily_clusters:

            original_indices = indices[local_positions]

            cluster_id = next_cluster_id
            next_cluster_id += 1

            data.loc[
                original_indices,
                "daily_cluster",
            ] = cluster_id

            cluster_data = data.loc[original_indices]

            cluster_x = cluster_data[
                "projected_x"
            ].to_numpy()

            cluster_y = cluster_data[
                "projected_y"
            ].to_numpy()

            cluster_records.append({

                "cluster_id": cluster_id,
                "date": str(acquisition_date),

                "x": float(cluster_x.mean()),
                "y": float(cluster_y.mean()),

                "min_x": float(cluster_x.min()),
                "max_x": float(cluster_x.max()),

                "min_y": float(cluster_y.min()),
                "max_y": float(cluster_y.max()),

                "observation_count": len(cluster_data),
            })

        print(
            f"  {acquisition_date}: "
            f"{len(group):,} observations, "
            f"{len(np.unique(labels)):,} connected components, "
            f"{len(final_daily_clusters):,} constrained clusters"
        )

    clusters = pd.DataFrame(cluster_records)

    if clusters.empty:
        raise ValueError(
            "No daily clusters were generated."
        )

    clusters.reset_index(drop=True, inplace=True)

    print(f"\nTotal daily clusters: {len(clusters):,}")

    return data, clusters


# ============================================================
# 6. CONSTRAINED TEMPORAL LINKING
# ============================================================

def link_temporal_clusters(clusters):

    print(
        "\nLinking spatially constrained clusters across dates..."
    )

    union_find = ConstrainedUnionFind(clusters)

    date_groups = {}

    for position, row in enumerate(
        clusters.itertuples(index=False)
    ):

        date_groups.setdefault(
            str(row.date),
            [],
        ).append(position)

    sorted_dates = sorted(date_groups)

    accepted_links = 0
    rejected_spread = 0
    rejected_same_date = 0

    for first_date in sorted_dates:

        first_positions = date_groups[first_date]

        first_coordinates = clusters.iloc[
            first_positions
        ][["x", "y"]].to_numpy()

        first_tree = cKDTree(first_coordinates)

        first_timestamp = pd.Timestamp(first_date)

        for second_date in sorted_dates:

            second_timestamp = pd.Timestamp(second_date)

            gap = (
                second_timestamp - first_timestamp
            ).days

            if gap <= 0:
                continue

            if gap > MAX_DATE_GAP_DAYS:
                break

            second_positions = date_groups[second_date]

            second_coordinates = clusters.iloc[
                second_positions
            ][["x", "y"]].to_numpy()

            second_tree = cKDTree(second_coordinates)

            neighbours = first_tree.query_ball_tree(
                second_tree,
                r=CROSS_DAY_DISTANCE_METRES,
            )

            for first_local, matches in enumerate(neighbours):

                for second_local in matches:

                    first_global = first_positions[first_local]
                    second_global = second_positions[second_local]

                    result = union_find.union(
                        first_global,
                        second_global,
                    )

                    if result == "MERGED":
                        accepted_links += 1

                    elif result == "SPREAD_REJECTED":
                        rejected_spread += 1

                    elif result == "SAME_DATE_REJECTED":
                        rejected_same_date += 1

    print(f"Accepted temporal links: {accepted_links:,}")
    print(f"Rejected due to event spread: {rejected_spread:,}")
    print(f"Rejected due to duplicate date: {rejected_same_date:,}")

    return (
        union_find,
        accepted_links,
        rejected_spread,
        rejected_same_date,
    )


# ============================================================
# 7. ASSIGN FINAL EVENT IDENTIFIERS
# ============================================================

def assign_event_ids(data, clusters, union_find):

    print("\nAssigning candidate event identifiers...")

    cluster_to_event_root = {}

    for position, row in enumerate(
        clusters.itertuples(index=False)
    ):

        cluster_id = int(row.cluster_id)

        cluster_to_event_root[cluster_id] = (
            union_find.find(position)
        )

    data["event_root"] = data[
        "daily_cluster"
    ].map(cluster_to_event_root)

    if data["event_root"].isna().any():
        raise ValueError(
            "Some observations have no event root."
        )

    roots = sorted(
        data["event_root"].unique(),
        key=lambda root: (
            data.loc[
                data["event_root"] == root,
                "acquisition_datetime_utc",
            ].min(),

            data.loc[
                data["event_root"] == root,
                "projected_x",
            ].mean(),

            data.loc[
                data["event_root"] == root,
                "projected_y",
            ].mean(),
        ),
    )

    root_to_id = {
        root: f"FIRE-EVT-{number:06d}"
        for number, root in enumerate(roots, start=1)
    }

    data["event_id"] = data[
        "event_root"
    ].map(root_to_id)

    print(f"Candidate events identified: {len(roots):,}")

    return data


# ============================================================
# 8. AGGREGATE EVENT EVIDENCE
# ============================================================

def safe_count(series, value):

    return int(
        series.astype(str)
        .str.lower()
        .eq(str(value).lower())
        .sum()
    )


def aggregate_events(data):

    print("\nAggregating event evidence...")

    records = []

    for event_id, group in data.groupby(
        "event_id",
        sort=True,
    ):

        group = group.sort_values(
            "acquisition_datetime_utc"
        )

        first_seen = group[
            "acquisition_datetime_utc"
        ].min()

        last_seen = group[
            "acquisition_datetime_utc"
        ].max()

        duration_hours = (
            last_seen - first_seen
        ).total_seconds() / 3600

        dates_seen = sorted(
            group["acq_date"].unique().tolist()
        )

        confidence = (
            group["confidence_label"]
            .fillna("Unknown")
            .astype(str)
        )

        frp = group["frp"].dropna()

        night_count = 0

        if "is_night" in group.columns:

            night_count = int(
                pd.to_numeric(
                    group["is_night"],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )

        if len(group) == 1:
            event_class = "SINGLE_OBSERVATION"

        elif len(dates_seen) == 1:
            event_class = "REPEATED_SAME_DAY"

        else:
            event_class = "MULTI_DAY_REPEATED"

        if "confidence" in group.columns:

            confidence_high = safe_count(
                group["confidence"], "h"
            )

            confidence_nominal = safe_count(
                group["confidence"], "n"
            )

            confidence_low = safe_count(
                group["confidence"], "l"
            )

        else:

            confidence_high = 0
            confidence_nominal = 0
            confidence_low = 0

        records.append({

            "event_id": event_id,
            "event_class": event_class,
            "review_status": "UNVERIFIED_CANDIDATE",

            "first_observed_utc": first_seen.isoformat(),
            "last_observed_utc": last_seen.isoformat(),

            "duration_hours": round(duration_hours, 2),

            "observation_days": len(dates_seen),
            "observation_dates": ";".join(dates_seen),

            "detection_count": int(len(group)),

            "latitude": round(
                float(group["latitude"].mean()), 6
            ),

            "longitude": round(
                float(group["longitude"].mean()), 6
            ),

            "latitude_min": round(
                float(group["latitude"].min()), 6
            ),

            "latitude_max": round(
                float(group["latitude"].max()), 6
            ),

            "longitude_min": round(
                float(group["longitude"].min()), 6
            ),

            "longitude_max": round(
                float(group["longitude"].max()), 6
            ),

            "max_frp_mw": (
                round(float(frp.max()), 3)
                if len(frp) else None
            ),

            "mean_frp_mw": (
                round(float(frp.mean()), 3)
                if len(frp) else None
            ),

            "confidence_high_count": confidence_high,
            "confidence_nominal_count": confidence_nominal,
            "confidence_low_count": confidence_low,

            "confidence_unknown_count": int(
                confidence.isin(
                    ["Unknown", "nan", "None"]
                ).sum()
            ),

            "night_observation_count": night_count,

            "day_observation_count": (
                int(len(group)) - night_count
            ),

            "satellites": ";".join(
                sorted(
                    group["satellite"]
                    .dropna()
                    .astype(str)
                    .unique()
                )
            ) if "satellite" in group.columns else "",

            "data_sources": ";".join(
                sorted(
                    group["data_source"]
                    .dropna()
                    .astype(str)
                    .unique()
                )
            ) if "data_source" in group.columns else "",

            "state": "Uttarakhand",

            "interpretation": (
                "Candidate satellite thermal anomaly group; "
                "not a confirmed forest fire."
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# 9. WRITE OUTPUTS TO STAGING DIRECTORY
# ============================================================

def export_outputs(events, observations):

    print("\nWriting staged intelligence outputs...")

    # 9A. AGGREGATED EVENT CSV

    events.to_csv(
        STAGING_CSV,
        index=False,
        encoding="utf-8",
    )

    # 9B. AGGREGATED EVENT JSON

    records = events.astype(object).where(
        pd.notna(events),
        None,
    ).to_dict(orient="records")

    with open(
        STAGING_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    # 9C. AGGREGATED EVENT GEOJSON

    features = []

    for _, row in events.iterrows():

        properties = {}

        for column, value in row.items():

            if pd.isna(value):
                properties[column] = None

            elif isinstance(value, np.generic):
                properties[column] = value.item()

            else:
                properties[column] = value

        features.append({

            "type": "Feature",

            "geometry": {
                "type": "Point",
                "coordinates": [
                    float(row["longitude"]),
                    float(row["latitude"]),
                ],
            },

            "properties": properties,
        })

    geojson = {
        "type": "FeatureCollection",
        "name": "VanDrishti_Fire_Event_Intelligence",
        "features": features,
    }

    with open(
        STAGING_GEOJSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            geojson,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    # 9D. OBSERVATION-TO-EVENT ASSIGNMENT CSV

    assignment_columns = [
        "source_row_number",
        "event_id",
        "daily_cluster",
        "acquisition_datetime_utc",
        "acq_date",
        "latitude",
        "longitude",
        "frp",
        "confidence",
        "confidence_label",
        "satellite",
        "data_source",
        "is_night",
    ]

    available_columns = [
        column
        for column in assignment_columns
        if column in observations.columns
    ]

    assignments = observations[
        available_columns
    ].copy()

    assignments.to_csv(
        STAGING_ASSIGNMENTS_CSV,
        index=False,
        encoding="utf-8",
    )

    print(f"Staged CSV:         {STAGING_CSV}")
    print(f"Staged JSON:        {STAGING_JSON}")
    print(f"Staged GeoJSON:     {STAGING_GEOJSON}")
    print(f"Staged assignments: {STAGING_ASSIGNMENTS_CSV}")


# ============================================================
# 10. SPATIAL VALIDATION
# ============================================================

def calculate_event_spreads(data):

    records = []

    for event_id, group in data.groupby(
        "event_id",
        sort=False,
    ):

        width = (
            group["projected_x"].max()
            - group["projected_x"].min()
        )

        height = (
            group["projected_y"].max()
            - group["projected_y"].min()
        )

        diagonal = float(np.hypot(width, height))

        records.append({
            "event_id": event_id,
            "spread_metres": diagonal,
        })

    return pd.DataFrame(records)


def calculate_daily_cluster_diameters(data):

    """
    Independently calculate the exact maximum pairwise
    distance for every daily cluster.
    """

    results = []

    for cluster_id, group in data.groupby(
        "daily_cluster",
        sort=False,
    ):

        coordinates = group[
            ["projected_x", "projected_y"]
        ].to_numpy()

        if len(coordinates) <= 1:
            diameter = 0.0
        else:
            diameter = float(
                pdist(coordinates).max()
            )

        results.append({
            "cluster_id": int(cluster_id),
            "diameter_metres": diameter,
        })

    return pd.DataFrame(results)


# ============================================================
# 11. EVENT DATE VALIDATION
# ============================================================

def validate_one_cluster_per_event_date(data):

    """
    An event may contain multiple observations on one date.

    All observations for that event-date must belong to
    exactly one daily cluster.
    """

    event_date_clusters = (
        data.groupby(
            ["event_id", "acq_date"],
            sort=False,
        )["daily_cluster"]
        .nunique()
    )

    violations = event_date_clusters[
        event_date_clusters > 1
    ]

    return len(violations) == 0, len(violations)


# ============================================================
# 12. OBSERVATION ASSIGNMENT VALIDATION
# ============================================================

def validate_observation_assignments(data, events):

    """
    Validate the observation-level assignment output.

    Every valid source row must appear exactly once.
    Its event ID and daily cluster must match the in-memory
    assignments generated by this build.
    """

    assignments = pd.read_csv(
        STAGING_ASSIGNMENTS_CSV,
        low_memory=False,
    )

    required_columns = [
        "source_row_number",
        "event_id",
        "daily_cluster",
        "acquisition_datetime_utc",
        "latitude",
        "longitude",
    ]

    missing = [
        column
        for column in required_columns
        if column not in assignments.columns
    ]

    if missing:
        raise ValueError(
            "Observation assignment CSV is missing "
            f"required columns: {missing}"
        )

    source_ids_unique = (
        assignments["source_row_number"].is_unique
    )

    source_ids_complete = (
        len(assignments) == len(data)
        and set(assignments["source_row_number"])
        == set(data["source_row_number"])
    )

    no_missing_event_ids = (
        assignments["event_id"].notna().all()
    )

    daily_cluster_values = pd.to_numeric(
        assignments["daily_cluster"],
        errors="coerce",
    )

    valid_daily_clusters = (
        daily_cluster_values.notna().all()
        and daily_cluster_values.ge(0).all()
    )

    expected = data[
        [
            "source_row_number",
            "event_id",
            "daily_cluster",
        ]
    ].copy()

    actual = assignments[
        [
            "source_row_number",
            "event_id",
            "daily_cluster",
        ]
    ].copy()

    expected["source_row_number"] = (
        pd.to_numeric(
            expected["source_row_number"],
            errors="raise",
        ).astype("int64")
    )

    actual["source_row_number"] = (
        pd.to_numeric(
            actual["source_row_number"],
            errors="raise",
        ).astype("int64")
    )

    expected["daily_cluster"] = (
        pd.to_numeric(
            expected["daily_cluster"],
            errors="raise",
        ).astype("int64")
    )

    actual["daily_cluster"] = (
        pd.to_numeric(
            actual["daily_cluster"],
            errors="raise",
        ).astype("int64")
    )

    expected = expected.sort_values(
        "source_row_number"
    ).reset_index(drop=True)

    actual = actual.sort_values(
        "source_row_number"
    ).reset_index(drop=True)

    exact_assignment_match = (
        expected.equals(actual)
    )

    expected_counts = (
        data.groupby("event_id")
        .size()
        .sort_index()
    )

    actual_counts = (
        assignments.groupby("event_id")
        .size()
        .sort_index()
    )

    event_counts_match = (
        expected_counts.equals(actual_counts)
    )

    event_ids_match = (
        set(assignments["event_id"].dropna().unique())
        == set(events["event_id"].dropna().unique())
    )

    checks = {
        "assignment_row_count_matches_input": (
            len(assignments) == len(data)
        ),

        "assignment_source_row_numbers_unique": (
            source_ids_unique
        ),

        "assignment_source_rows_complete": (
            source_ids_complete
        ),

        "assignment_event_ids_present": (
            no_missing_event_ids
        ),

        "assignment_daily_clusters_valid": (
            valid_daily_clusters
        ),

        "assignment_event_and_cluster_mapping_exact": (
            exact_assignment_match
        ),

        "assignment_event_detection_counts_match": (
            event_counts_match
        ),

        "assignment_event_ids_match_aggregated_events": (
            event_ids_match
        ),
    }

    return assignments, checks


# ============================================================
# 13. VALIDATION REPORT
# ============================================================

def validate_outputs(
    data,
    events,
    original_count,
    removed,
    accepted_links,
    rejected_spread,
    rejected_same_date,
):

    print("\nValidating staged outputs...")

    event_spreads = calculate_event_spreads(data)

    daily_diameters = calculate_daily_cluster_diameters(
        data
    )

    date_constraint_passed, date_violations = (
        validate_one_cluster_per_event_date(data)
    )

    if STAGING_ASSIGNMENTS_CSV.exists():

        assignments, assignment_checks = (
            validate_observation_assignments(
                data,
                events,
            )
        )

    else:

        assignments = pd.DataFrame()

        assignment_checks = {
            "assignment_row_count_matches_input": False,
            "assignment_source_row_numbers_unique": False,
            "assignment_source_rows_complete": False,
            "assignment_event_ids_present": False,
            "assignment_daily_clusters_valid": False,
            "assignment_event_and_cluster_mapping_exact": False,
            "assignment_event_detection_counts_match": False,
            "assignment_event_ids_match_aggregated_events": False,
        }

    checks = {}

    checks["input_rows_accounted_for"] = (
        len(data) + removed == original_count
    )

    checks["event_ids_unique"] = (
        events["event_id"].is_unique
    )

    checks["no_missing_event_ids"] = (
        events["event_id"].notna().all()
    )

    checks["valid_latitudes"] = (
        events["latitude"].between(-90, 90).all()
    )

    checks["valid_longitudes"] = (
        events["longitude"].between(-180, 180).all()
    )

    checks["detection_counts_positive"] = (
        events["detection_count"].gt(0).all()
    )

    checks["observation_count_consistency"] = (
        int(events["detection_count"].sum()) == len(data)
    )

    checks["all_observations_assigned"] = (
        data["daily_cluster"].notna().all()
        and data["daily_cluster"].ge(0).all()
        and data["event_id"].notna().all()
    )

    checks["daily_cluster_diameter_within_limit"] = (
        daily_diameters["diameter_metres"]
        .le(SAME_DAY_DISTANCE_METRES + 0.001)
        .all()
    )

    checks["event_spread_within_limit"] = (
        event_spreads["spread_metres"]
        .le(MAX_EVENT_SPREAD_METRES + 0.001)
        .all()
    )

    checks["one_daily_cluster_per_event_date"] = (
        date_constraint_passed
    )

    checks["staged_outputs_exist"] = all([
        STAGING_CSV.exists(),
        STAGING_JSON.exists(),
        STAGING_GEOJSON.exists(),
        STAGING_ASSIGNMENTS_CSV.exists(),
    ])

    with open(
        STAGING_GEOJSON,
        "r",
        encoding="utf-8",
    ) as file:

        geojson = json.load(file)

    checks["geojson_feature_count_matches"] = (
        len(geojson["features"]) == len(events)
    )

    staged_csv = pd.read_csv(STAGING_CSV)

    checks["csv_record_count_matches"] = (
        len(staged_csv) == len(events)
    )

    with open(
        STAGING_JSON,
        "r",
        encoding="utf-8",
    ) as file:

        json_records = json.load(file)

    checks["json_record_count_matches"] = (
        len(json_records) == len(events)
    )

    checks.update(assignment_checks)

    report = []

    report.append("=" * 70)
    report.append(
        "VANDRISHTI AI - FIRE EVENT INTELLIGENCE VALIDATION"
    )
    report.append("=" * 70)

    report.append(
        f"Original observations: {original_count:,}"
    )

    report.append(
        f"Valid observations: {len(data):,}"
    )

    report.append(
        f"Invalid rows removed: {removed:,}"
    )

    report.append(
        f"Daily clusters: {len(daily_diameters):,}"
    )

    report.append(
        f"Candidate events: {len(events):,}"
    )

    report.append(
        f"Observation assignment records: {len(assignments):,}"
    )

    report.append("")

    report.append(
        f"Daily maximum pairwise diameter limit: "
        f"{SAME_DAY_DISTANCE_METRES} metres"
    )

    report.append(
        f"Cross-day centroid linking radius: "
        f"{CROSS_DAY_DISTANCE_METRES} metres"
    )

    report.append(
        f"Maximum event bounding-box diagonal: "
        f"{MAX_EVENT_SPREAD_METRES} metres"
    )

    report.append(
        f"Maximum date gap: {MAX_DATE_GAP_DAYS} days"
    )

    report.append("")

    report.append(
        f"Accepted temporal links: {accepted_links:,}"
    )

    report.append(
        f"Rejected due to event spread: {rejected_spread:,}"
    )

    report.append(
        f"Rejected due to duplicate date: {rejected_same_date:,}"
    )

    report.append("")

    report.append("DAILY CLUSTER SPATIAL QUALITY")

    report.append(
        f"Maximum observed diameter: "
        f"{daily_diameters['diameter_metres'].max():.2f} m"
    )

    report.append(
        f"Daily clusters over configured limit: "
        f"{int((daily_diameters['diameter_metres'] > SAME_DAY_DISTANCE_METRES + 0.001).sum())}"
    )

    report.append("")

    report.append("EVENT SPATIAL QUALITY")

    report.append(
        f"Maximum event bounding-box diagonal: "
        f"{event_spreads['spread_metres'].max():.2f} m"
    )

    report.append(
        f"Events over configured limit: "
        f"{int((event_spreads['spread_metres'] > MAX_EVENT_SPREAD_METRES + 0.001).sum())}"
    )

    report.append("")

    report.append("EVENT DATE CONSTRAINT")

    report.append(
        "Rule: one daily cluster per event per acquisition date."
    )

    report.append(
        f"Event-date constraint violations: {date_violations:,}"
    )

    report.append("")

    report.append("VALIDATION CHECKS")

    for name, passed in checks.items():

        report.append(
            f"{name}: {'PASS' if passed else 'FAIL'}"
        )

    report.append("")

    report.append(
        "WARNING: Candidate groups are derived from "
        "satellite thermal anomalies."
    )

    report.append(
        "They are not verified forest fires, fire perimeters "
        "or confirmed incidents."
    )

    report.append(
        "Event IDs are regenerated when the complete "
        "input dataset is processed again."
    )

    report.append(
        "The greedy diameter-constrained partition is "
        "not an optimal clustering solution."
    )

    report.append(
        "The event bounding-box constraint may separate "
        "spatially extended real-world activity."
    )

    report.append(
        "Observation assignments preserve the source CSV "
        "row number and generated event assignment."
    )

    report.append("=" * 70)

    report_text = "\n".join(report)

    print("\n" + report_text)

    if not all(checks.values()):
        raise RuntimeError(
            "One or more validation checks failed. "
            "Original final outputs have not been replaced."
        )

    return report_text


# ============================================================
# 14. PROMOTE VALIDATED OUTPUTS
# ============================================================

def promote_outputs():

    print("\nPromoting validated outputs...")

    promotions = [
        (STAGING_CSV, CSV_OUTPUT),
        (STAGING_JSON, JSON_OUTPUT),
        (STAGING_GEOJSON, GEOJSON_OUTPUT),
        (
            STAGING_ASSIGNMENTS_CSV,
            ASSIGNMENTS_OUTPUT,
        ),
    ]

    for staging_path, final_path in promotions:

        if not staging_path.exists():
            raise FileNotFoundError(
                f"Validated staging output is missing: "
                f"{staging_path}"
            )

    for staging_path, final_path in promotions:

        staging_path.replace(final_path)

        print(f"Promoted: {final_path}")


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print(
        "VANDRISHTI AI - FIRE EVENT INTELLIGENCE ENGINE"
    )
    print("=" * 70)

    data, original_count, removed = load_data()

    data = project_coordinates(data)

    data, clusters = build_daily_clusters(data)

    (
        union_find,
        accepted_links,
        rejected_spread,
        rejected_same_date,
    ) = link_temporal_clusters(clusters)

    data = assign_event_ids(
        data,
        clusters,
        union_find,
    )

    events = aggregate_events(data)

    export_outputs(
        events,
        data,
    )

    report_text = validate_outputs(
        data,
        events,
        original_count,
        removed,
        accepted_links,
        rejected_spread,
        rejected_same_date,
    )

    # Promote only after every validation passes.
    promote_outputs()

    VALIDATION_OUTPUT.write_text(
        report_text,
        encoding="utf-8",
    )

    print("\nEVENT CLASS SUMMARY")

    print(
        events["event_class"]
        .value_counts()
        .to_string()
    )

    print(
        "\nFIRE EVENT INTELLIGENCE BUILD COMPLETE."
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nPIPELINE FAILED:")
        print(str(error))

        traceback.print_exc()

        raise
