
"""
VANDRISHTI AI
FIRE EVENT - FOREST CHANGE SPATIAL ASSOCIATION

Purpose:
    Associate satellite-derived fire-event candidates with large,
    four-neighbour forest spectral-change candidate polygons.

Method:
    - Uses WGS84 GeoJSON polygons.
    - Projects each tile into its correct UTM zone.
    - Calculates exact point-to-polygon distances in metres.
    - Identifies events inside polygons and within 1, 5 and 10 km.
    - Separates spatial association from temporal overlap.

Important:
    Spatial proximity does not establish causation.
    Spectral change does not establish confirmed forest damage.
    FIRMS detections are not independently verified fires.
"""

import csv
import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from datetime import date

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import transform


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EVENTS_FILE = (
    ROOT / "data" / "processed" /
    "fire_intelligence" / "fire_events.csv"
)

PATCH_SCREENING_FILE = (
    ROOT / "data" / "processed" / "forest_health" /
    "connected_patches" / "four_neighbour_patch_screening.csv"
)

PATCH_GEOJSON_FILE = (
    ROOT / "data" / "processed" / "forest_health" /
    "connected_patches" /
    "forest_change_large_patches_4_neighbour.geojson"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" /
    "integrated_intelligence"
)

ASSOCIATION_FILE = (
    OUTPUT_DIR / "fire_event_forest_patch_associations.csv"
)

PATCH_SUMMARY_FILE = (
    OUTPUT_DIR / "forest_patch_fire_event_summary.csv"
)

REPORT_FILE = (
    ROOT / "reports" /
    "fire_forest_change_association_validation.txt"
)

COMPARISON_START = date(2026, 10, 1)
COMPARISON_END = date(2026, 11, 30)

MAX_DISTANCE_METRES = 10_000

DISTANCE_THRESHOLDS = {
    "within_1km": 1_000,
    "within_5km": 5_000,
    "within_10km": 10_000,
}


# ============================================================
# UTILITIES
# ============================================================

def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_observation_dates(value):
    """
    Extract YYYY-MM-DD dates from the event observation_dates field.
    Handles semicolon-separated or other date-containing formats.
    """
    if not value:
        return []

    matches = re.findall(r"\d{4}-\d{2}-\d{2}", value)

    parsed = []

    for item in matches:
        try:
            parsed.append(date.fromisoformat(item))
        except ValueError:
            continue

    return sorted(set(parsed))


def get_temporal_context(event):
    """
    Determine whether an event has an observation during
    the October-November 2026 comparison period.
    """
    observed_dates = parse_observation_dates(
        event.get("observation_dates", "")
    )

    if observed_dates:
        overlaps = any(
            COMPARISON_START <= d <= COMPARISON_END
            for d in observed_dates
        )

        return (
            "OBSERVED_DURING_COMPARISON_PERIOD"
            if overlaps
            else "NO_OBSERVATION_DURING_COMPARISON_PERIOD"
        )

    # Fallback if observation_dates cannot be parsed.
    try:
        first = date.fromisoformat(
            event["first_observed_utc"][:10]
        )
        last = date.fromisoformat(
            event["last_observed_utc"][:10]
        )

        if first <= COMPARISON_END and last >= COMPARISON_START:
            return "EVENT_INTERVAL_OVERLAPS_PERIOD_DATE_ONLY"

        return "NO_OBSERVATION_DURING_COMPARISON_PERIOD"

    except (ValueError, KeyError, TypeError):
        return "TEMPORAL_CONTEXT_UNAVAILABLE"


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():
    required = [
        EVENTS_FILE,
        PATCH_SCREENING_FILE,
        PATCH_GEOJSON_FILE,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    events = read_csv(EVENTS_FILE)
    screening_rows = read_csv(PATCH_SCREENING_FILE)

    with open(PATCH_GEOJSON_FILE, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    features = geojson.get("features", [])

    if not events:
        raise ValueError("Fire event CSV is empty.")

    if not screening_rows:
        raise ValueError("Patch screening CSV is empty.")

    if not features:
        raise ValueError("Patch GeoJSON contains no features.")

    return events, screening_rows, features


# ============================================================
# VALIDATE PATCH IDENTIFIERS
# ============================================================

def validate_patch_mapping(screening_rows, features):
    screening_map = {}

    for row in screening_rows:
        key = (row["tile"], int(row["patch_id"]))

        if key in screening_map:
            raise ValueError(
                f"Duplicate screening patch identifier: {key}"
            )

        screening_map[key] = row

    geo_keys = []

    for feature in features:
        properties = feature["properties"]

        key = (
            properties["tile"],
            int(properties["patch_id"])
        )

        geo_keys.append(key)

    if len(geo_keys) != len(set(geo_keys)):
        raise ValueError(
            "GeoJSON contains duplicate tile/patch identifiers."
        )

    missing = [
        key for key in geo_keys
        if key not in screening_map
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} GeoJSON patches missing from screening CSV."
        )

    return screening_map


# ============================================================
# PREPARE FIRE EVENT COORDINATES
# ============================================================

def prepare_events(events):
    prepared = []

    for event in events:
        latitude = safe_float(event.get("latitude"))
        longitude = safe_float(event.get("longitude"))

        if latitude is None or longitude is None:
            continue

        if not (-90 <= latitude <= 90):
            continue

        if not (-180 <= longitude <= 180):
            continue

        prepared.append({
            "event": event,
            "latitude": latitude,
            "longitude": longitude,
            "temporal_context": get_temporal_context(event),
        })

    return prepared


# ============================================================
# PROJECT EVENTS BY UTM ZONE
# ============================================================

def project_events_by_zone(events):
    """
    Project event coordinates once per UTM zone.
    This avoids repeatedly transforming the same event points.
    """
    projected = {}

    for zone, epsg in [
        ("43", "EPSG:32643"),
        ("44", "EPSG:32644"),
    ]:
        transformer = Transformer.from_crs(
            "EPSG:4326",
            epsg,
            always_xy=True
        )

        lons = np.array(
            [e["longitude"] for e in events],
            dtype=float
        )

        lats = np.array(
            [e["latitude"] for e in events],
            dtype=float
        )

        xs, ys = transformer.transform(lons, lats)

        projected[zone] = (
            np.asarray(xs),
            np.asarray(ys)
        )

    return projected


# ============================================================
# SPATIAL ASSOCIATION
# ============================================================

def associate_events_with_patches(
    events,
    features,
    screening_map,
    projected_events
):
    associations = []
    patch_summaries = []

    for index, feature in enumerate(features, start=1):
        properties = feature["properties"]

        tile = properties["tile"]
        patch_id = int(properties["patch_id"])
        patch_key = (tile, patch_id)

        zone = tile[:2]

        if zone == "43":
            epsg = "EPSG:32643"
        elif zone == "44":
            epsg = "EPSG:32644"
        else:
            raise ValueError(
                f"Unexpected UTM zone in tile {tile}"
            )

        transformer = Transformer.from_crs(
            "EPSG:4326",
            epsg,
            always_xy=True
        )

        polygon_wgs84 = shape(feature["geometry"])

        if polygon_wgs84.is_empty or not polygon_wgs84.is_valid:
            raise ValueError(
                f"Invalid geometry for patch {patch_key}"
            )

        polygon = transform(
            transformer.transform,
            polygon_wgs84
        )

        if polygon.is_empty or not polygon.is_valid:
            raise ValueError(
                f"Invalid projected geometry for patch {patch_key}"
            )

        screening = screening_map[patch_key]

        xs, ys = projected_events[zone]

        # A point within 10 km must fall inside this expanded
        # projected bounding box. This safely reduces candidates.
        minx, miny, maxx, maxy = polygon.bounds
        margin = MAX_DISTANCE_METRES

        candidate_mask = (
            (xs >= minx - margin) &
            (xs <= maxx + margin) &
            (ys >= miny - margin) &
            (ys <= maxy + margin)
        )

        candidate_indices = np.flatnonzero(candidate_mask)

        inside_count = 0
        within_1km = 0
        within_5km = 0
        within_10km = 0
        comparison_period_count = 0

        nearest_event_id = ""
        nearest_distance = None

        for event_index in candidate_indices:
            event_info = events[event_index]
            event = event_info["event"]

            point = Point(
                float(xs[event_index]),
                float(ys[event_index])
            )

            distance = float(polygon.distance(point))

            # Only retain event-patch pairs within 10 km.
            if distance > MAX_DISTANCE_METRES:
                continue

            is_inside = polygon.covers(point)

            if is_inside:
                inside_count += 1

            if distance <= DISTANCE_THRESHOLDS["within_1km"]:
                within_1km += 1

            if distance <= DISTANCE_THRESHOLDS["within_5km"]:
                within_5km += 1

            within_10km += 1

            temporal_context = event_info["temporal_context"]

            if temporal_context == "OBSERVED_DURING_COMPARISON_PERIOD":
                comparison_period_count += 1

            if (
                nearest_distance is None
                or distance < nearest_distance
            ):
                nearest_distance = distance
                nearest_event_id = event["event_id"]

            associations.append({
                "tile": tile,
                "patch_id": patch_id,
                "event_id": event["event_id"],
                "event_class": event.get("event_class", ""),
                "event_review_status": event.get("review_status", ""),
                "event_first_observed_utc": event.get(
                    "first_observed_utc", ""
                ),
                "event_last_observed_utc": event.get(
                    "last_observed_utc", ""
                ),
                "event_observation_dates": event.get(
                    "observation_dates", ""
                ),
                "event_detection_count": event.get(
                    "detection_count", ""
                ),
                "event_latitude": event_info["latitude"],
                "event_longitude": event_info["longitude"],
                "distance_to_patch_metres": round(distance, 2),
                "event_inside_patch": is_inside,
                "temporal_context": temporal_context,
                "patch_area_hectares": properties.get(
                    "area_hectares", ""
                ),
                "patch_screening_category": properties.get(
                    "screening_category", ""
                ),
                "patch_signal": properties.get("signal", ""),
                "patch_connectivity": properties.get(
                    "connectivity", ""
                ),
                "patch_interpretation": properties.get(
                    "interpretation", ""
                ),
                "patch_screening_csv_category": screening.get(
                    "screening_category", ""
                ),
            })

        patch_summaries.append({
            "tile": tile,
            "patch_id": patch_id,
            "area_hectares": properties.get("area_hectares", ""),
            "screening_category": properties.get(
                "screening_category", ""
            ),
            "signal": properties.get("signal", ""),
            "inside_event_count": inside_count,
            "events_within_1km": within_1km,
            "events_within_5km": within_5km,
            "events_within_10km": within_10km,
            "events_observed_during_oct_nov_2026": (
                comparison_period_count
            ),
            "nearest_event_id_within_10km": nearest_event_id,
            "nearest_event_distance_metres": (
                round(nearest_distance, 2)
                if nearest_distance is not None
                else ""
            ),
            "interpretation": (
                "SPATIAL_ASSOCIATION_ONLY_NOT_CAUSATION"
            ),
        })

        if index % 25 == 0 or index == len(features):
            print(
                f"Processed patches: {index}/{len(features)}"
            )

    return associations, patch_summaries


# ============================================================
# VALIDATION AND REPORT
# ============================================================

def validate_outputs(
    events,
    screening_rows,
    features,
    associations,
    patch_summaries
):
    checks = {}

    checks["fire_event_input_count"] = (
        len(events) == 25_294
    )

    checks["large_patch_feature_count"] = (
        len(features) == 216
    )

    checks["patch_summary_count_matches_geojson"] = (
        len(patch_summaries) == len(features)
    )

    checks["patch_summary_keys_unique"] = (
        len({
            (r["tile"], r["patch_id"])
            for r in patch_summaries
        }) == len(patch_summaries)
    )

    checks["association_distances_nonnegative"] = all(
        float(r["distance_to_patch_metres"]) >= 0
        for r in associations
    )

    checks["association_distances_within_10km"] = all(
        float(r["distance_to_patch_metres"])
        <= MAX_DISTANCE_METRES
        for r in associations
    )

    checks["all_associations_have_event_ids"] = all(
        r["event_id"] for r in associations
    )

    checks["all_associations_have_patch_ids"] = all(
        r["tile"] and r["patch_id"]
        for r in associations
    )

    checks["inside_events_are_zero_distance"] = all(
        (
            not r["event_inside_patch"]
            or float(r["distance_to_patch_metres"]) == 0
        )
        for r in associations
    )

    checks["all_patch_summaries_are_spatial_only"] = all(
        r["interpretation"] ==
        "SPATIAL_ASSOCIATION_ONLY_NOT_CAUSATION"
        for r in patch_summaries
    )

    passed = sum(checks.values())
    total = len(checks)

    return checks, passed, total


def write_report(
    events,
    valid_events,
    screening_rows,
    features,
    associations,
    patch_summaries,
    checks,
    passed,
    total
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    category_counts = Counter(
        r["screening_category"] for r in patch_summaries
    )

    inside_patches = sum(
        int(r["inside_event_count"]) > 0
        for r in patch_summaries
    )

    within_1km_patches = sum(
        int(r["events_within_1km"]) > 0
        for r in patch_summaries
    )

    within_5km_patches = sum(
        int(r["events_within_5km"]) > 0
        for r in patch_summaries
    )

    within_10km_patches = sum(
        int(r["events_within_10km"]) > 0
        for r in patch_summaries
    )

    temporal_patches = sum(
        int(r["events_observed_during_oct_nov_2026"]) > 0
        for r in patch_summaries
    )

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 72 + "\n")
        f.write(
            "VANDRISHTI AI - FIRE / FOREST CHANGE "
            "SPATIAL ASSOCIATION\n"
        )
        f.write("=" * 72 + "\n\n")

        f.write("INPUT DATA\n")
        f.write("-" * 72 + "\n")
        f.write(f"Fire event records: {len(events):,}\n")
        f.write(f"Events with valid coordinates: {len(valid_events):,}\n")
        f.write(f"Four-neighbour screening records: {len(screening_rows):,}\n")
        f.write(f"Large polygon features: {len(features):,}\n\n")

        f.write("SPATIAL ASSOCIATION\n")
        f.write("-" * 72 + "\n")
        f.write(f"Event-patch pairs within 10 km: {len(associations):,}\n")
        f.write(f"Patches with an event inside: {inside_patches}\n")
        f.write(f"Patches with an event within 1 km: {within_1km_patches}\n")
        f.write(f"Patches with an event within 5 km: {within_5km_patches}\n")
        f.write(f"Patches with an event within 10 km: {within_10km_patches}\n")
        f.write(
            "Patches with an event observed during "
            f"Oct-Nov 2026: {temporal_patches}\n\n"
        )

        f.write("PATCH CATEGORIES\n")
        f.write("-" * 72 + "\n")

        for category, count in sorted(category_counts.items()):
            f.write(f"{category}: {count}\n")

        f.write("\nVALIDATION\n")
        f.write("-" * 72 + "\n")

        for name, result in checks.items():
            f.write(
                f"{name}: {'PASS' if result else 'FAIL'}\n"
            )

        f.write(f"\nValidation result: {passed}/{total} passed\n")

        f.write("\nINTERPRETATION LIMITATIONS\n")
        f.write("-" * 72 + "\n")
        f.write(
            "1. FIRMS thermal detections and grouped events are "
            "unverified candidates.\n"
        )
        f.write(
            "2. Forest spectral-change patches are not confirmed "
            "forest damage.\n"
        )
        f.write(
            "3. Spatial proximity does not establish that fire "
            "caused spectral change.\n"
        )
        f.write(
            "4. Only observations dated within October-November "
            "2026 are classified as occurring during the "
            "comparison period.\n"
        )
        f.write(
            "5. Event coordinates represent event summary locations, "
            "not complete fire perimeters.\n"
        )
        f.write(
            "6. A 10 km search distance is an analysis threshold, "
            "not a causal or ecological threshold.\n"
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 72)
    print("VANDRISHTI AI - FIRE / FOREST CHANGE ASSOCIATION")
    print("=" * 72)

    print("\nLoading input datasets...")
    events, screening_rows, features = load_inputs()

    print(f"Fire events: {len(events):,}")
    print(f"Screening records: {len(screening_rows):,}")
    print(f"GeoJSON polygons: {len(features):,}")

    print("\nValidating patch identifiers...")
    screening_map = validate_patch_mapping(
        screening_rows,
        features
    )
    print("Patch-to-GeoJSON mapping: PASS")

    print("\nPreparing fire event coordinates...")
    valid_events = prepare_events(events)
    print(f"Valid event coordinates: {len(valid_events):,}")

    if not valid_events:
        raise ValueError("No fire events have valid coordinates.")

    print("\nProjecting event coordinates into UTM zones...")
    projected_events = project_events_by_zone(valid_events)

    print("\nCalculating spatial associations...")
    associations, patch_summaries = (
        associate_events_with_patches(
            valid_events,
            features,
            screening_map,
            projected_events
        )
    )

    association_fields = [
        "tile",
        "patch_id",
        "event_id",
        "event_class",
        "event_review_status",
        "event_first_observed_utc",
        "event_last_observed_utc",
        "event_observation_dates",
        "event_detection_count",
        "event_latitude",
        "event_longitude",
        "distance_to_patch_metres",
        "event_inside_patch",
        "temporal_context",
        "patch_area_hectares",
        "patch_screening_category",
        "patch_signal",
        "patch_connectivity",
        "patch_interpretation",
        "patch_screening_csv_category",
    ]

    summary_fields = [
        "tile",
        "patch_id",
        "area_hectares",
        "screening_category",
        "signal",
        "inside_event_count",
        "events_within_1km",
        "events_within_5km",
        "events_within_10km",
        "events_observed_during_oct_nov_2026",
        "nearest_event_id_within_10km",
        "nearest_event_distance_metres",
        "interpretation",
    ]

    print("\nWriting association outputs...")
    write_csv(
        ASSOCIATION_FILE,
        associations,
        association_fields
    )

    write_csv(
        PATCH_SUMMARY_FILE,
        patch_summaries,
        summary_fields
    )

    print("\nRunning validation...")
    checks, passed, total = validate_outputs(
        events,
        screening_rows,
        features,
        associations,
        patch_summaries
    )

    for name, result in checks.items():
        print(
            f"{'PASS' if result else 'FAIL'}: {name}"
        )

    write_report(
        events,
        valid_events,
        screening_rows,
        features,
        associations,
        patch_summaries,
        checks,
        passed,
        total
    )

    print("\n" + "=" * 72)
    print(f"VALIDATION: {passed}/{total} checks passed")
    print("=" * 72)

    print(f"\nEvent-patch associations: {len(associations):,}")
    print(f"Patch summary rows: {len(patch_summaries):,}")

    print("\nOUTPUTS")
    print(ASSOCIATION_FILE)
    print(PATCH_SUMMARY_FILE)
    print(REPORT_FILE)

    if passed != total:
        raise RuntimeError(
            "Validation failed. Inspect the report before using outputs."
        )

    print("\nSpatial association analysis completed successfully.")


if __name__ == "__main__":
    main()
