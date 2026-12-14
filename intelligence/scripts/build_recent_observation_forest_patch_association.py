
"""
VANDRISHTI AI
RECENT FIRE OBSERVATION - FOREST CHANGE PATCH ASSOCIATION

Uses individual NOAA-21 VIIRS observations from October-November 2026.

The GeoJSON contains only the 216 large screened candidate patches.
The screening CSV contains all 619,366 patches. Therefore, every
GeoJSON patch must match a screening record, but their total counts
are NOT expected to be equal.

Outputs:
    data/processed/integrated_intelligence/
        recent_observation_forest_patch_associations.csv
        recent_observation_nearest_patch.csv
        recent_event_forest_patch_summary.csv
        recent_patch_forest_observation_summary.csv

    reports/
        recent_observation_forest_patch_association_validation.txt
"""

import csv
import json
import math
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Point, shape
from shapely.ops import transform


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OBSERVATION_FILE = (
    BASE_DIR / "data/processed/fire_intelligence/"
    "fire_event_observation_assignments.csv"
)

EVENT_FILE = (
    BASE_DIR / "data/processed/fire_intelligence/"
    "fire_events.csv"
)

SCREENING_FILE = (
    BASE_DIR / "data/processed/forest_health/connected_patches/"
    "four_neighbour_patch_screening.csv"
)

GEOJSON_FILE = (
    BASE_DIR / "data/processed/forest_health/connected_patches/"
    "forest_change_large_patches_4_neighbour.geojson"
)

OUTPUT_DIR = BASE_DIR / "data/processed/integrated_intelligence"
REPORT_DIR = BASE_DIR / "reports"

START_DATE = date(2026, 10, 1)
END_DATE = date(2026, 11, 30)

MAX_DISTANCE_METRES = 10000


# ============================================================
# GENERAL HELPERS
# ============================================================

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def safe_float(value):
    try:
        if value is None or str(value).strip() == "":
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def project_geometry(geometry, transformer):
    return transform(transformer.transform, geometry)


def get_utm_zone(tile):
    prefix = str(tile)[:2]

    if prefix not in ("43", "44"):
        raise ValueError(f"Unsupported UTM zone in tile: {tile}")

    return int(prefix)


def get_transformer(zone):
    return Transformer.from_crs(
        "EPSG:4326",
        f"EPSG:326{zone}",
        always_xy=True
    )


# ============================================================
# LOAD INPUTS
# ============================================================

def load_inputs():
    required = [
        OBSERVATION_FILE,
        EVENT_FILE,
        SCREENING_FILE,
        GEOJSON_FILE
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(missing)
        )

    all_observations = read_csv(OBSERVATION_FILE)
    events = read_csv(EVENT_FILE)
    screening = read_csv(SCREENING_FILE)

    with open(GEOJSON_FILE, encoding="utf-8") as file:
        geojson = json.load(file)

    if geojson.get("type") != "FeatureCollection":
        raise ValueError("Patch GeoJSON is not a FeatureCollection.")

    observations = []

    for row in all_observations:
        observation_date = date.fromisoformat(row["acq_date"][:10])

        if START_DATE <= observation_date <= END_DATE:
            observations.append(row)

    return observations, events, screening, geojson


# ============================================================
# BUILD LOOKUPS
# ============================================================

def build_event_lookup(events):
    lookup = {}

    for event in events:
        event_id = event["event_id"]

        if event_id in lookup:
            raise ValueError(f"Duplicate event ID: {event_id}")

        lookup[event_id] = event

    return lookup


def build_screening_lookup(screening_rows):
    lookup = {}

    for row in screening_rows:
        key = (str(row["tile"]), str(row["patch_id"]))

        if key in lookup:
            raise ValueError(f"Duplicate screening key: {key}")

        lookup[key] = row

    return lookup


# ============================================================
# PREPARE THE 216 GEOJSON PATCHES
# ============================================================

def build_projected_patches(geojson, screening_lookup):
    transformers = {}
    patches_by_zone = defaultdict(list)

    seen_geojson_keys = set()

    for feature in geojson["features"]:
        properties = feature.get("properties", {})

        tile = str(properties.get("tile", ""))
        patch_id = str(properties.get("patch_id", ""))

        if not tile or not patch_id:
            raise ValueError(
                "GeoJSON feature is missing tile or patch_id."
            )

        key = (tile, patch_id)

        if key in seen_geojson_keys:
            raise ValueError(f"Duplicate GeoJSON patch: {key}")

        seen_geojson_keys.add(key)

        # Important correction:
        # Check that each GeoJSON patch exists in the full screening
        # lookup. Do NOT require the entire screening CSV to have
        # the same number of records as the GeoJSON.
        screening_row = screening_lookup.get(key)

        if screening_row is None:
            raise ValueError(
                f"GeoJSON patch has no screening record: {key}"
            )

        if feature.get("geometry") is None:
            raise ValueError(f"Missing geometry for patch: {key}")

        geometry = shape(feature["geometry"])

        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Invalid geometry for patch: {key}")

        zone = get_utm_zone(tile)

        if zone not in transformers:
            transformers[zone] = get_transformer(zone)

        projected = project_geometry(
            geometry,
            transformers[zone]
        )

        patch = {
            "tile": tile,
            "patch_id": patch_id,
            "zone": zone,
            "geometry": projected,
            "area_hectares": safe_float(
                properties.get("area_hectares")
            ),
            "pixel_count": safe_int(
                properties.get("pixel_count")
            ),
            "screening_category": screening_row.get(
                "screening_category", ""
            ),
            "connectivity": properties.get("connectivity", ""),
            "signal": properties.get("signal", ""),
            "bbox_fill_ratio": safe_float(
                properties.get("bbox_fill_ratio")
            ),
            "aspect_ratio": safe_float(
                properties.get("aspect_ratio")
            )
        }

        patches_by_zone[zone].append(patch)

    # Validate the direction that matters:
    # Every GeoJSON feature must match a screening record.
    # Extra screening records are expected and allowed.
    unmatched = seen_geojson_keys - set(screening_lookup)

    if unmatched:
        raise ValueError(
            f"{len(unmatched)} GeoJSON patches lack screening records."
        )

    return patches_by_zone, transformers, len(seen_geojson_keys)


# ============================================================
# ASSOCIATE INDIVIDUAL OBSERVATIONS WITH PATCHES
# ============================================================

def associate_observations(observations, patches_by_zone, transformers):
    association_rows = []
    nearest_rows = []

    seen_source_rows = set()

    for index, observation in enumerate(observations, start=1):
        source_row = str(observation["source_row_number"])

        if source_row in seen_source_rows:
            raise ValueError(
                f"Duplicate source row number: {source_row}"
            )

        seen_source_rows.add(source_row)

        latitude = safe_float(observation["latitude"])
        longitude = safe_float(observation["longitude"])

        if (
            latitude is None
            or longitude is None
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            raise ValueError(
                f"Invalid coordinates for source row {source_row}"
            )

        event_id = observation["event_id"]

        best_distance = float("inf")
        best_patch = None
        best_inside = False

        # Evaluate the observation against patches in each relevant
        # UTM zone. Point and polygon are projected in the same zone.
        for zone, patches in patches_by_zone.items():
            transformer = transformers[zone]

            projected_point = project_geometry(
                Point(longitude, latitude),
                transformer
            )

            for patch in patches:
                polygon = patch["geometry"]
                inside = polygon.covers(projected_point)

                distance = (
                    0.0
                    if inside
                    else projected_point.distance(polygon)
                )

                if distance < best_distance:
                    best_distance = distance
                    best_patch = patch
                    best_inside = inside

                if distance <= MAX_DISTANCE_METRES:
                    association_rows.append({
                        "source_row_number": source_row,
                        "event_id": event_id,
                        "acquisition_datetime_utc":
                            observation["acquisition_datetime_utc"],
                        "acq_date": observation["acq_date"],
                        "latitude": latitude,
                        "longitude": longitude,
                        "frp_mw": safe_float(observation["frp"]),
                        "confidence_label":
                            observation["confidence_label"],
                        "satellite": observation["satellite"],
                        "data_source": observation["data_source"],
                        "tile": patch["tile"],
                        "patch_id": patch["patch_id"],
                        "patch_area_hectares":
                            patch["area_hectares"],
                        "patch_screening_category":
                            patch["screening_category"],
                        "distance_to_patch_metres":
                            round(distance, 2),
                        "observation_inside_patch": inside
                    })

        if best_patch is None:
            raise ValueError(
                f"No candidate patch evaluated for {source_row}"
            )

        nearest_rows.append({
            "source_row_number": source_row,
            "event_id": event_id,
            "acquisition_datetime_utc":
                observation["acquisition_datetime_utc"],
            "acq_date": observation["acq_date"],
            "latitude": latitude,
            "longitude": longitude,
            "frp_mw": safe_float(observation["frp"]),
            "confidence_label": observation["confidence_label"],
            "nearest_patch_tile": best_patch["tile"],
            "nearest_patch_id": best_patch["patch_id"],
            "nearest_patch_category":
                best_patch["screening_category"],
            "nearest_patch_distance_metres":
                round(best_distance, 2),
            "inside_nearest_patch": best_inside,
            "within_1km": best_distance <= 1000,
            "within_5km": best_distance <= 5000,
            "within_10km": best_distance <= 10000
        })

        if index % 50 == 0:
            print(
                f"Processed {index}/{len(observations)} observations..."
            )

    return association_rows, nearest_rows


# ============================================================
# EVENT-LEVEL SUMMARY
# ============================================================

def build_event_summary(
    observations,
    nearest_rows,
    association_rows,
    event_lookup
):
    observations_by_event = defaultdict(list)
    nearest_by_event = defaultdict(list)
    associations_by_event = defaultdict(list)

    for row in observations:
        observations_by_event[row["event_id"]].append(row)

    for row in nearest_rows:
        nearest_by_event[row["event_id"]].append(row)

    for row in association_rows:
        associations_by_event[row["event_id"]].append(row)

    output = []

    for event_id, event_observations in observations_by_event.items():
        event = event_lookup.get(event_id, {})
        nearest = nearest_by_event[event_id]
        associations = associations_by_event[event_id]

        closest = min(
            nearest,
            key=lambda row: row["nearest_patch_distance_metres"]
        )

        patch_keys = {
            (row["tile"], row["patch_id"])
            for row in associations
        }

        frp_values = [
            safe_float(row["frp"])
            for row in event_observations
        ]
        frp_values = [v for v in frp_values if v is not None]

        confidence = Counter(
            row["confidence_label"]
            for row in event_observations
        )

        dates = sorted({
            row["acq_date"] for row in event_observations
        })

        output.append({
            "event_id": event_id,
            "event_class": event.get("event_class", ""),
            "review_status": event.get("review_status", ""),
            "recent_observation_count": len(event_observations),
            "recent_observation_days": len(dates),
            "recent_observation_dates": ";".join(dates),
            "recent_max_frp_mw":
                round(max(frp_values), 3) if frp_values else "",
            "recent_mean_frp_mw": (
                round(sum(frp_values) / len(frp_values), 3)
                if frp_values else ""
            ),
            "recent_high_confidence_count": confidence.get("High", 0),
            "recent_nominal_confidence_count": confidence.get("Nominal", 0),
            "recent_low_confidence_count": confidence.get("Low", 0),
            "nearest_patch_tile": closest["nearest_patch_tile"],
            "nearest_patch_id": closest["nearest_patch_id"],
            "nearest_patch_category":
                closest["nearest_patch_category"],
            "nearest_patch_distance_metres":
                closest["nearest_patch_distance_metres"],
            "observations_inside_nearest_patch": sum(
                row["inside_nearest_patch"] for row in nearest
            ),
            "observations_within_1km": sum(
                row["within_1km"] for row in nearest
            ),
            "observations_within_5km": sum(
                row["within_5km"] for row in nearest
            ),
            "observations_within_10km": sum(
                row["within_10km"] for row in nearest
            ),
            "associated_observation_patch_pairs": len(associations),
            "distinct_candidate_patches_within_10km": len(patch_keys)
        })

    return sorted(output, key=lambda row: row["event_id"])


# ============================================================
# PATCH-LEVEL SUMMARY
# ============================================================

def build_patch_summary(patches_by_zone, association_rows):
    patch_lookup = {}

    for patches in patches_by_zone.values():
        for patch in patches:
            patch_lookup[(patch["tile"], patch["patch_id"])] = patch

    by_patch = defaultdict(list)

    for row in association_rows:
        by_patch[(row["tile"], row["patch_id"])].append(row)

    output = []

    for key, patch in sorted(patch_lookup.items()):
        rows = by_patch.get(key, [])

        distances = [
            row["distance_to_patch_metres"]
            for row in rows
        ]

        output.append({
            "tile": patch["tile"],
            "patch_id": patch["patch_id"],
            "area_hectares": patch["area_hectares"],
            "pixel_count": patch["pixel_count"],
            "screening_category": patch["screening_category"],
            "recent_observation_patch_pairs": len(rows),
            "unique_recent_events": len({
                row["event_id"] for row in rows
            }),
            "observations_inside_patch": sum(
                row["observation_inside_patch"] for row in rows
            ),
            "observations_within_1km": sum(
                distance <= 1000 for distance in distances
            ),
            "observations_within_5km": sum(
                distance <= 5000 for distance in distances
            ),
            "observations_within_10km": sum(
                distance <= 10000 for distance in distances
            ),
            "nearest_observation_distance_metres":
                min(distances) if distances else ""
        })

    return output


# ============================================================
# VALIDATION
# ============================================================

def write_validation_report(
    observations,
    nearest_rows,
    association_rows,
    event_summary,
    patch_summary,
    patch_count,
    screening_lookup
):
    source_ids = [
        str(row["source_row_number"]) for row in observations
    ]

    event_ids = {
        row["event_id"] for row in observations
    }

    checks = []

    def check(name, passed, detail):
        checks.append((name, bool(passed), detail))

    check(
        "Recent observation count",
        len(observations) == 371,
        f"Found {len(observations)}; expected 371"
    )

    check(
        "Unique source row numbers",
        len(source_ids) == len(set(source_ids)),
        f"{len(set(source_ids))} unique of {len(source_ids)}"
    )

    check(
        "One nearest-patch record per observation",
        len(nearest_rows) == len(observations),
        f"{len(nearest_rows)} nearest records"
    )

    check(
        "Recent event count",
        len(event_ids) == 285,
        f"Found {len(event_ids)}; expected 285"
    )

    check(
        "Event summary coverage",
        len(event_summary) == len(event_ids),
        f"{len(event_summary)} event summaries"
    )

    check(
        "GeoJSON patch count",
        len(patch_summary) == patch_count,
        f"{len(patch_summary)} summaries for {patch_count} GeoJSON patches"
    )

    check(
        "Every GeoJSON patch has a screening match",
        all(
            (row["tile"], row["patch_id"]) in screening_lookup
            for row in patch_summary
        ),
        f"All {patch_count} GeoJSON patches matched"
    )

    check(
        "Association distances within 10 km",
        all(
            row["distance_to_patch_metres"] <= MAX_DISTANCE_METRES
            for row in association_rows
        ),
        f"{len(association_rows)} association pairs"
    )

    check(
        "Nearest patch assigned to every observation",
        all(row["nearest_patch_id"] for row in nearest_rows),
        f"{len(nearest_rows)} nearest assignments"
    )

    check(
        "All source observations preserved",
        len(source_ids) == 371 and len(set(source_ids)) == 371,
        "No source rows removed or duplicated"
    )

    passed = sum(result for _, result, _ in checks)

    lines = [
        "=" * 72,
        "VANDRISHTI AI",
        "RECENT OBSERVATION - FOREST PATCH ASSOCIATION VALIDATION",
        "=" * 72,
        "",
        f"Date window: {START_DATE} to {END_DATE}",
        f"Recent observations: {len(observations)}",
        f"Unique recent events: {len(event_ids)}",
        f"Full screening records: {len(screening_lookup)}",
        f"GeoJSON candidate patches: {patch_count}",
        f"Observation-patch association pairs: {len(association_rows)}",
        "",
        "VALIDATION CHECKS",
        "-" * 72
    ]

    for name, result, detail in checks:
        lines.append(
            f"[{'PASS' if result else 'FAIL'}] {name}: {detail}"
        )

    lines.extend([
        "",
        f"RESULT: {passed}/{len(checks)} checks passed.",
        "",
        "INTERPRETATION AND LIMITATIONS",
        "-" * 72,
        "1. FIRMS observations are thermal anomalies, not verified fires.",
        "2. Spatial proximity does not establish causation.",
        "3. Forest spectral-change polygons are candidate signals.",
        "4. Individual observation coordinates are used, not event centroids.",
        "5. Patch distances use the UTM zone associated with each tile.",
        "6. A nearest patch is recorded even when it is beyond 10 km.",
        "7. Multiple observations may belong to the same event.",
        "8. Multiple patches may be associated with one observation.",
        "9. The 1 km, 5 km and 10 km thresholds are analysis thresholds.",
        "",
        "=" * 72
    ])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        REPORT_DIR
        / "recent_observation_forest_patch_association_validation.txt"
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))

    if passed != len(checks):
        raise RuntimeError(
            "Validation failed. Review the report before using outputs."
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 72)
    print("VANDRISHTI AI - RECENT OBSERVATION / FOREST PATCH ASSOCIATION")
    print("=" * 72)

    print("\nLoading inputs...")

    observations, events, screening, geojson = load_inputs()

    print("Recent source observations:", len(observations))
    print("Fire event records:", len(events))
    print("Screening records:", len(screening))
    print("GeoJSON candidate patches:", len(geojson["features"]))

    event_lookup = build_event_lookup(events)
    screening_lookup = build_screening_lookup(screening)

    print("\nPreparing projected candidate patches...")

    patches_by_zone, transformers, patch_count = (
        build_projected_patches(
            geojson,
            screening_lookup
        )
    )

    print("Matched GeoJSON patches:", patch_count)

    for zone, patches in sorted(patches_by_zone.items()):
        print(f"UTM zone {zone}: {len(patches)} patches")

    print("\nAssociating individual observations...")

    association_rows, nearest_rows = associate_observations(
        observations,
        patches_by_zone,
        transformers
    )

    print("\nBuilding event summary...")

    event_summary = build_event_summary(
        observations,
        nearest_rows,
        association_rows,
        event_lookup
    )

    print("Building patch summary...")

    patch_summary = build_patch_summary(
        patches_by_zone,
        association_rows
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    association_fields = [
        "source_row_number",
        "event_id",
        "acquisition_datetime_utc",
        "acq_date",
        "latitude",
        "longitude",
        "frp_mw",
        "confidence_label",
        "satellite",
        "data_source",
        "tile",
        "patch_id",
        "patch_area_hectares",
        "patch_screening_category",
        "distance_to_patch_metres",
        "observation_inside_patch"
    ]

    nearest_fields = [
        "source_row_number",
        "event_id",
        "acquisition_datetime_utc",
        "acq_date",
        "latitude",
        "longitude",
        "frp_mw",
        "confidence_label",
        "nearest_patch_tile",
        "nearest_patch_id",
        "nearest_patch_category",
        "nearest_patch_distance_metres",
        "inside_nearest_patch",
        "within_1km",
        "within_5km",
        "within_10km"
    ]

    event_fields = list(event_summary[0].keys()) if event_summary else []
    patch_fields = list(patch_summary[0].keys()) if patch_summary else []

    print("\nWriting output files...")

    write_csv(
        OUTPUT_DIR / "recent_observation_forest_patch_associations.csv",
        association_rows,
        association_fields
    )

    write_csv(
        OUTPUT_DIR / "recent_observation_nearest_patch.csv",
        nearest_rows,
        nearest_fields
    )

    write_csv(
        OUTPUT_DIR / "recent_event_forest_patch_summary.csv",
        event_summary,
        event_fields
    )

    write_csv(
        OUTPUT_DIR / "recent_patch_forest_observation_summary.csv",
        patch_summary,
        patch_fields
    )

    write_validation_report(
        observations,
        nearest_rows,
        association_rows,
        event_summary,
        patch_summary,
        patch_count,
        screening_lookup
    )

    print("\nOUTPUT SUMMARY")
    print("-" * 72)
    print("Recent observations:", len(observations))
    print("Unique recent events:", len(event_summary))
    print("Candidate patches:", len(patch_summary))
    print("Observation-patch pairs within 10 km:", len(association_rows))

    print(
        "Observations inside nearest patch:",
        sum(row["inside_nearest_patch"] for row in nearest_rows)
    )

    print(
        "Observations within 1 km:",
        sum(row["within_1km"] for row in nearest_rows)
    )

    print(
        "Observations within 5 km:",
        sum(row["within_5km"] for row in nearest_rows)
    )

    print(
        "Observations within 10 km:",
        sum(row["within_10km"] for row in nearest_rows)
    )

    print("\nProcessing completed.")


if __name__ == "__main__":
    main()
