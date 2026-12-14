
import csv
import json
import math
import os
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

PATCH_GEOJSON = (
    BASE_DIR
    / "data/processed/forest_health/connected_patches/"
    / "forest_change_large_patches_4_neighbour.geojson"
)

PRIORITY_CSV = (
    BASE_DIR
    / "data/processed/integrated_intelligence/"
    / "forest_patch_evidence_prioritisation.csv"
)

FIRE_EVENTS_CSV = (
    BASE_DIR
    / "data/processed/fire_intelligence/fire_events.csv"
)

RECENT_EVENT_CSV = (
    BASE_DIR
    / "data/processed/integrated_intelligence/"
    / "recent_event_forest_patch_summary.csv"
)

OBSERVATION_ASSOCIATIONS_CSV = (
    BASE_DIR
    / "data/processed/integrated_intelligence/"
    / "recent_observation_forest_patch_associations.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed/gis_export"

PATCH_OUTPUT = OUTPUT_DIR / "forest_patch_intelligence.geojson"
EVENT_OUTPUT = OUTPUT_DIR / "recent_fire_event_patch_context.csv"
ASSOCIATION_OUTPUT = (
    OUTPUT_DIR / "recent_fire_observation_patch_associations.csv"
)
MANIFEST_OUTPUT = OUTPUT_DIR / "gis_export_manifest.json"
README_OUTPUT = OUTPUT_DIR / "README.md"

DISTANCE_LIMIT_METRES = 10000.0


# ============================================================
# UTILITIES
# ============================================================

def normalize_id(value):
    if pd.isna(value):
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    value = str(value).strip()

    if value.endswith(".0"):
        try:
            return str(int(float(value)))
        except ValueError:
            pass

    return value


def make_key(tile, patch_id):
    return (
        str(tile).strip(),
        normalize_id(patch_id)
    )


def json_safe(value):
    if value is None:
        return None

    if hasattr(value, "item"):
        value = value.item()

    if pd.isna(value):
        return None

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def geometry_signature(geometry):
    return json.dumps(
        geometry,
        sort_keys=True,
        separators=(",", ":")
    )


def write_csv_atomic(dataframe, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL
    )

    os.replace(temporary_path, output_path)


def write_json_atomic(data, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    os.replace(temporary_path, output_path)


def require_columns(dataframe, required, filename):
    missing = sorted(set(required) - set(dataframe.columns))

    if missing:
        raise RuntimeError(
            f"{filename} is missing required columns: {missing}"
        )


def values_match(first, second):
    first_missing = pd.isna(first)
    second_missing = pd.isna(second)

    if first_missing and second_missing:
        return True

    if first_missing or second_missing:
        return False

    if isinstance(first, (int, float)) and isinstance(
        second, (int, float)
    ):
        return math.isclose(
            float(first),
            float(second),
            rel_tol=1e-9,
            abs_tol=1e-6
        )

    return str(first) == str(second)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 72)
    print("VANDRISHTI AI - UNIFIED GIS INTELLIGENCE EXPORT")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # CHECK INPUT FILES
    # --------------------------------------------------------

    source_files = [
        PATCH_GEOJSON,
        PRIORITY_CSV,
        FIRE_EVENTS_CSV,
        RECENT_EVENT_CSV,
        OBSERVATION_ASSOCIATIONS_CSV
    ]

    for path in source_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required source file is missing: {path}"
            )

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print("\nLoading source datasets...")

    with open(
        PATCH_GEOJSON,
        "r",
        encoding="utf-8"
    ) as file:
        patch_geojson = json.load(file)

    if patch_geojson.get("type") != "FeatureCollection":
        raise RuntimeError(
            "Patch GeoJSON is not a FeatureCollection."
        )

    original_features = patch_geojson.get("features", [])

    priority = pd.read_csv(PRIORITY_CSV)
    fire_events = pd.read_csv(FIRE_EVENTS_CSV)
    recent_events = pd.read_csv(RECENT_EVENT_CSV)
    associations = pd.read_csv(OBSERVATION_ASSOCIATIONS_CSV)

    print("Patch geometries:", len(original_features))
    print("Prioritisation records:", len(priority))
    print("All historical fire-event records:", len(fire_events))
    print("Recent event context records:", len(recent_events))
    print("Observation-patch associations:", len(associations))

    # --------------------------------------------------------
    # SCHEMA VALIDATION
    # --------------------------------------------------------

    require_columns(
        priority,
        [
            "tile",
            "patch_id",
            "area_hectares",
            "screening_category",
            "review_tier",
            "review_priority_rank",
            "review_reason",
            "review_interpretation"
        ],
        PRIORITY_CSV.name
    )

    require_columns(
        fire_events,
        ["event_id"],
        FIRE_EVENTS_CSV.name
    )

    require_columns(
        recent_events,
        [
            "event_id",
            "nearest_patch_tile",
            "nearest_patch_id",
            "nearest_patch_distance_metres"
        ],
        RECENT_EVENT_CSV.name
    )

    require_columns(
        associations,
        [
            "source_row_number",
            "event_id",
            "tile",
            "patch_id",
            "distance_to_patch_metres",
            "observation_inside_patch"
        ],
        OBSERVATION_ASSOCIATIONS_CSV.name
    )

    # --------------------------------------------------------
    # BUILD PATCH LOOKUP
    # --------------------------------------------------------

    print("\nIndexing patch prioritisation records...")

    priority["_join_key"] = priority.apply(
        lambda row: make_key(
            row["tile"],
            row["patch_id"]
        ),
        axis=1
    )

    if priority["_join_key"].duplicated().any():
        raise RuntimeError(
            "Duplicate (tile, patch_id) keys in prioritisation CSV."
        )

    priority_lookup = {
        row["_join_key"]: row
        for _, row in priority.iterrows()
    }

    # --------------------------------------------------------
    # ENRICH PATCH GEOJSON
    # --------------------------------------------------------

    print("\nEnriching original patch geometries...")

    enriched_features = []
    original_geometry_signatures = []
    output_geometry_signatures = []
    patch_keys = set()

    excluded_columns = {
        "tile",
        "patch_id",
        "_join_key"
    }

    shared_fields = [
        "area_hectares",
        "screening_category",
        "pixel_count"
    ]

    for feature in original_features:

        properties = feature.get("properties", {})

        if "tile" not in properties or "patch_id" not in properties:
            raise RuntimeError(
                "A patch GeoJSON feature lacks tile or patch_id."
            )

        key = make_key(
            properties["tile"],
            properties["patch_id"]
        )

        if key in patch_keys:
            raise RuntimeError(
                f"Duplicate patch geometry key: {key}"
            )

        patch_keys.add(key)

        if key not in priority_lookup:
            raise RuntimeError(
                f"No prioritisation record found for patch {key}"
            )

        priority_row = priority_lookup[key]

        enriched_properties = dict(properties)

        for field in shared_fields:

            if (
                field in enriched_properties
                and field in priority_row.index
            ):
                if not values_match(
                    enriched_properties[field],
                    priority_row[field]
                ):
                    raise RuntimeError(
                        f"Shared property mismatch: "
                        f"patch={key}, field={field}, "
                        f"GeoJSON={enriched_properties[field]}, "
                        f"CSV={priority_row[field]}"
                    )

        for column in priority.columns:

            if column in excluded_columns:
                continue

            if column in enriched_properties:
                continue

            enriched_properties[column] = json_safe(
                priority_row[column]
            )

        geometry = feature.get("geometry")

        if geometry is None:
            raise RuntimeError(
                f"Patch {key} has no geometry."
            )

        original_geometry_signatures.append(
            geometry_signature(geometry)
        )

        enriched_feature = {
            "type": "Feature",
            "properties": enriched_properties,
            "geometry": geometry
        }

        output_geometry_signatures.append(
            geometry_signature(enriched_feature["geometry"])
        )

        enriched_features.append(enriched_feature)

    if len(patch_keys) != len(priority):
        raise RuntimeError(
            "Patch geometry and prioritisation counts differ. "
            f"Geometries={len(patch_keys)}, "
            f"prioritisation={len(priority)}"
        )

    if original_geometry_signatures != output_geometry_signatures:
        raise RuntimeError(
            "Patch geometry changed during enrichment."
        )

    enriched_geojson = dict(patch_geojson)
    enriched_geojson["features"] = enriched_features

    write_json_atomic(
        enriched_geojson,
        PATCH_OUTPUT
    )

    print("Enriched patch features:", len(enriched_features))
    print("Original geometry preservation: PASS")

    # --------------------------------------------------------
    # VALIDATE RECENT EVENT CONTEXT
    # --------------------------------------------------------

    print("\nPreparing recent fire-event context...")

    if recent_events["event_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate event IDs in recent event context."
        )

    all_event_ids = set(
        fire_events["event_id"]
        .dropna()
        .astype(str)
    )

    recent_event_ids = set(
        recent_events["event_id"]
        .dropna()
        .astype(str)
    )

    missing_events = recent_event_ids - all_event_ids

    if missing_events:
        raise RuntimeError(
            "Recent event context contains event IDs absent from "
            "the main fire-event dataset: "
            f"{list(missing_events)[:10]}"
        )

    for _, row in recent_events.iterrows():

        tile = row["nearest_patch_tile"]
        patch_id = row["nearest_patch_id"]

        if pd.notna(tile) and pd.notna(patch_id):

            key = make_key(tile, patch_id)

            if key not in patch_keys:
                raise RuntimeError(
                    f"Recent event references unknown nearest patch: {key}"
                )

    write_csv_atomic(
        recent_events,
        EVENT_OUTPUT
    )

    print("Recent event context rows:", len(recent_events))
    print("Recent event ID references: PASS")

    # --------------------------------------------------------
    # VALIDATE OBSERVATION-PATCH ASSOCIATIONS
    # --------------------------------------------------------

    print("\nValidating observation-patch relationships...")

    association_keys = associations.apply(
        lambda row: make_key(
            row["tile"],
            row["patch_id"]
        ),
        axis=1
    )

    invalid_patch_keys = [
        key
        for key in association_keys
        if key not in patch_keys
    ]

    if invalid_patch_keys:
        raise RuntimeError(
            "Observation associations reference unknown patches: "
            f"{invalid_patch_keys[:10]}"
        )

    association_event_ids = set(
        associations["event_id"]
        .dropna()
        .astype(str)
    )

    invalid_event_ids = association_event_ids - all_event_ids

    if invalid_event_ids:
        raise RuntimeError(
            "Observation associations reference unknown events: "
            f"{list(invalid_event_ids)[:10]}"
        )

    distances = pd.to_numeric(
        associations["distance_to_patch_metres"],
        errors="coerce"
    )

    if distances.isna().any():
        raise RuntimeError(
            "Observation associations contain missing or invalid distances."
        )

    if (distances < 0).any():
        raise RuntimeError(
            "Observation associations contain negative distances."
        )

    if (
        distances > DISTANCE_LIMIT_METRES + 0.001
    ).any():
        raise RuntimeError(
            "An observation-patch association exceeds the 10 km limit."
        )

    # One source observation may legitimately connect to multiple
    # patches. Therefore source_row_number alone must NOT be unique.
    #
    # Validate the actual relationship key instead:
    # (source_row_number, tile, patch_id).

    relationship_key_columns = [
        "source_row_number",
        "tile",
        "patch_id"
    ]

    if associations[relationship_key_columns].isna().any().any():
        raise RuntimeError(
            "Observation-patch relationship keys contain missing values."
        )

    duplicate_relationships = associations.duplicated(
        subset=relationship_key_columns,
        keep=False
    )

    if duplicate_relationships.any():
        duplicate_examples = associations.loc[
            duplicate_relationships,
            relationship_key_columns
        ].head(10).to_dict("records")

        raise RuntimeError(
            "Duplicate observation-patch relationships found: "
            f"{duplicate_examples}"
        )

    unique_source_observations = int(
        associations["source_row_number"].nunique()
    )

    repeated_source_observations = int(
        len(associations) - unique_source_observations
    )

    if unique_source_observations == 0:
        raise RuntimeError(
            "No valid source observations found in association data."
        )

    write_csv_atomic(
        associations,
        ASSOCIATION_OUTPUT
    )

    print("Association rows:", len(associations))
    print("Unique source observations:", unique_source_observations)
    print(
        "Additional many-to-many association rows:",
        repeated_source_observations
    )
    print(
        "Maximum association distance:",
        round(float(distances.max()), 2),
        "m"
    )
    print("Association relationship-key uniqueness: PASS")
    print("Association patch references: PASS")
    print("Association event references: PASS")

    # --------------------------------------------------------
    # RE-READ AND VERIFY WRITTEN OUTPUTS
    # --------------------------------------------------------

    print("\nValidating written outputs...")

    with open(
        PATCH_OUTPUT,
        "r",
        encoding="utf-8"
    ) as file:
        written_geojson = json.load(file)

    if len(written_geojson["features"]) != len(original_features):
        raise RuntimeError(
            "Written GeoJSON feature count mismatch."
        )

    for original, written in zip(
        original_features,
        written_geojson["features"]
    ):
        if geometry_signature(
            original["geometry"]
        ) != geometry_signature(
            written["geometry"]
        ):
            raise RuntimeError(
                "Written GeoJSON geometry differs from its source."
            )

    written_events = pd.read_csv(EVENT_OUTPUT)
    written_associations = pd.read_csv(ASSOCIATION_OUTPUT)

    if len(written_events) != len(recent_events):
        raise RuntimeError(
            "Written event CSV row count mismatch."
        )

    if len(written_associations) != len(associations):
        raise RuntimeError(
            "Written association CSV row count mismatch."
        )

    written_relationship_duplicates = written_associations.duplicated(
        subset=relationship_key_columns
    )

    if written_relationship_duplicates.any():
        raise RuntimeError(
            "Written association CSV contains duplicate relationships."
        )

    if (
        written_associations["source_row_number"].nunique()
        != unique_source_observations
    ):
        raise RuntimeError(
            "Written association CSV unique observation count mismatch."
        )

    print("Written GeoJSON geometry: PASS")
    print("Written event CSV row count: PASS")
    print("Written association CSV row count: PASS")
    print("Written relationship-key uniqueness: PASS")
    print("Written unique observation count: PASS")

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    manifest = {
        "project": "VanDrishti AI",
        "package": "Unified GIS Intelligence Export",
        "coordinate_reference_system": "EPSG:4326",
        "distance_units": "metres",
        "association_distance_limit_metres": DISTANCE_LIMIT_METRES,

        "sources": {
            "patch_geojson": str(
                PATCH_GEOJSON.relative_to(BASE_DIR)
            ),
            "patch_prioritisation": str(
                PRIORITY_CSV.relative_to(BASE_DIR)
            ),
            "fire_events": str(
                FIRE_EVENTS_CSV.relative_to(BASE_DIR)
            ),
            "recent_event_context": str(
                RECENT_EVENT_CSV.relative_to(BASE_DIR)
            ),
            "observation_associations": str(
                OBSERVATION_ASSOCIATIONS_CSV.relative_to(BASE_DIR)
            )
        },

        "outputs": {
            "forest_patch_intelligence.geojson": {
                "features": len(enriched_features),
                "geometry": "Original patch polygons preserved",
                "join_key": ["tile", "patch_id"]
            },

            "recent_fire_event_patch_context.csv": {
                "rows": len(recent_events),
                "unique_events": len(recent_event_ids),
                "relationship": "One recent context record per event"
            },

            "recent_fire_observation_patch_associations.csv": {
                "rows": len(associations),
                "unique_events": len(association_event_ids),
                "unique_source_observations": unique_source_observations,
                "unique_observation_patch_relationships": len(associations),
                "additional_many_to_many_association_rows": (
                    repeated_source_observations
                ),
                "relationship": (
                    "Many-to-many observation-to-patch associations"
                ),
                "relationship_key": [
                    "source_row_number",
                    "tile",
                    "patch_id"
                ],
                "maximum_distance_metres": float(distances.max())
            }
        },

        "validation": {
            "unique_patch_keys": True,
            "all_patch_records_joined": True,
            "shared_patch_properties_consistent": True,
            "original_geometries_preserved": True,
            "recent_event_ids_exist": True,
            "association_event_ids_exist": True,
            "association_patch_ids_exist": True,
            "association_distances_within_10km": True,
            "observation_patch_relationship_keys_unique": True,
            "written_output_counts_verified": True,
            "written_relationship_keys_verified": True
        },

        "interpretation_caveats": [
            "Thermal anomalies are unverified candidate observations, not confirmed fires.",
            "Spectral change patches are candidates, not confirmed forest damage.",
            "Spatial proximity does not establish causation.",
            "Nearest patch context is not equivalent to a direct event-patch association.",
            "Observation-patch associations preserve a many-to-many relationship.",
            "A source observation may legitimately be associated with multiple patches.",
            "Review priority is an evidence-based screening order, not a probability of fire or damage."
        ]
    }

    write_json_atomic(
        manifest,
        MANIFEST_OUTPUT
    )

    # --------------------------------------------------------
    # README
    # --------------------------------------------------------

    readme = """# VanDrishti AI - Unified GIS Intelligence Export

## Contents

### forest_patch_intelligence.geojson

Original forest-change candidate patch polygons enriched with
evidence, weather context and review-prioritisation attributes.

- CRS: EPSG:4326
- Join key: `tile`, `patch_id`
- Original polygon geometries are preserved.

### recent_fire_event_patch_context.csv

Recent event-level context with nearest candidate patch information.
Nearest-patch context does not imply a direct association or causation.

### recent_fire_observation_patch_associations.csv

Observation-level spatial associations between individual FIRMS
observations and candidate forest patches within 10 km.

This is a many-to-many relationship. One observation can be associated
with multiple candidate patches, and one patch can be associated with
multiple observations.

The relationship key is:
`source_row_number`, `tile`, `patch_id`.

### gis_export_manifest.json

Machine-readable source, output, count and validation metadata.

## Interpretation

- FIRMS detections are thermal-anomaly observations, not confirmed fires.
- Spectral-change polygons are candidate signals, not confirmed damage.
- Spatial proximity does not establish causation.
- Review tiers are evidence-based screening priorities, not calibrated
  fire-risk probabilities.
- Weather context represents available model-derived evidence and should
  not be interpreted as continuous local station measurements.

## Integration

Use the GeoJSON as a patch polygon layer.
Use the two CSV files as separate related tables.
Preserve `tile`, `patch_id`, `event_id`, and `source_row_number` when
loading these datasets into a GIS or database.
"""

    README_OUTPUT.write_text(
        readme,
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("UNIFIED GIS EXPORT COMPLETED")
    print("=" * 72)

    print("Patch features:", len(enriched_features))
    print("Recent event context rows:", len(recent_events))
    print("Observation-patch associations:", len(associations))
    print("Unique source observations:", unique_source_observations)

    print("\nVALIDATION RESULTS")
    print("Unique patch keys: PASS")
    print("Patch prioritisation joins: PASS")
    print("Shared patch properties: PASS")
    print("Original geometry preservation: PASS")
    print("Recent event references: PASS")
    print("Observation event references: PASS")
    print("Observation patch references: PASS")
    print("10 km association distance limit: PASS")
    print("Relationship-key uniqueness: PASS")
    print("Written output counts: PASS")

    print("\nOUTPUT FILES")
    print(PATCH_OUTPUT)
    print(EVENT_OUTPUT)
    print(ASSOCIATION_OUTPUT)
    print(MANIFEST_OUTPUT)
    print(README_OUTPUT)

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
