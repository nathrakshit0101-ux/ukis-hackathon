
"""
VANDRISHTI AI
INCREMENTAL SENTINEL-2 SCENE SELECTOR

Purpose:
    1. Preserve all previously selected Sentinel-2 scenes.
    2. Search for new scenes from December 2026 through the current UTC date.
    3. Select the lowest-cloud scene only for tile/month pairs not already pinned.
    4. Protect tile/month choices recorded in the processing manifest.
    5. Never silently replace a previously selected scene.
    6. Write the updated selection atomically.

Important:
    December 2026 is a partial month until the month ends.
    A December scene selected now is a month-to-date candidate,
    not a complete December composite.
"""

import json
import os
import tempfile

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pystac_client import Client
from shapely.geometry import shape


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

BOUNDARY_FILE = (
    BASE_DIR / "intelligence" / "data" / "raw"
    / "uttarakhand_boundary.geojson"
)

OUTPUT_FILE = (
    BASE_DIR / "intelligence" / "data" / "interim"
    / "sentinel2_selected_scenes.csv"
)

MANIFEST_FILE = (
    BASE_DIR / "intelligence" / "reports"
    / "sentinel2_batch_processing_manifest.csv"
)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

COLLECTION = "sentinel-2-l2a"

SEARCH_START_DATE = "2026-12-01"

BBOX = [77.5, 28.4, 81.1, 31.5]

MAX_ITEMS = 5000

MAX_CLOUD_COVER_PERCENT = 20.0

OUTPUT_COLUMNS = [
    "tile",
    "month",
    "date",
    "scene_id",
    "cloud_cover_percent",
    "platform",
    "datetime",
    "candidate_count",
]


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def load_boundary():
    if not BOUNDARY_FILE.exists():
        raise FileNotFoundError(
            f"Uttarakhand boundary not found: {BOUNDARY_FILE}"
        )

    with open(BOUNDARY_FILE, encoding="utf-8") as file:
        boundary_data = json.load(file)

    geometries = [
        shape(feature["geometry"])
        for feature in boundary_data.get("features", [])
        if feature.get("geometry")
    ]

    if not geometries:
        raise RuntimeError(
            "No valid boundary geometries found."
        )

    from shapely.ops import unary_union

    boundary = unary_union(geometries).buffer(0)

    if boundary.is_empty or not boundary.is_valid:
        raise RuntimeError(
            "Uttarakhand boundary is empty or invalid."
        )

    return boundary


def load_existing_selection():
    if not OUTPUT_FILE.exists():
        print("No previous selection CSV found.")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    existing = pd.read_csv(OUTPUT_FILE)

    required = {"tile", "month", "scene_id"}

    missing = required - set(existing.columns)

    if missing:
        raise RuntimeError(
            "Existing selection CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )

    if existing.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    existing["tile"] = existing["tile"].astype(str)
    existing["month"] = existing["month"].astype(str)
    existing["scene_id"] = existing["scene_id"].astype(str)

    if existing.duplicated(["tile", "month"]).any():
        duplicates = existing.loc[
            existing.duplicated(
                ["tile", "month"],
                keep=False
            ),
            ["tile", "month", "scene_id"],
        ]

        raise RuntimeError(
            "Existing selection contains duplicate tile/month pairs:\n"
            + duplicates.to_string(index=False)
        )

    if existing["scene_id"].duplicated().any():
        duplicates = existing.loc[
            existing["scene_id"].duplicated(keep=False),
            ["tile", "month", "scene_id"],
        ]

        raise RuntimeError(
            "Existing selection contains duplicate scene IDs:\n"
            + duplicates.to_string(index=False)
        )

    print("Existing pinned scenes:", len(existing))

    return existing


def load_manifest_protection():
    """
    Read tile/month/scene identity from the processing manifest.

    Manifest entries protect a tile/month even if a selection row
    is accidentally missing. They are not automatically added to
    the selection CSV.
    """

    if not MANIFEST_FILE.exists():
        print("Processing manifest not found; using selection CSV protection.")
        return {}

    manifest = pd.read_csv(MANIFEST_FILE)

    required = {"tile", "month", "scene_id"}

    if not required.issubset(manifest.columns):
        print(
            "WARNING: Manifest does not contain tile, month and scene_id. "
            "Selection CSV remains the protection source."
        )
        return {}

    manifest = manifest.dropna(
        subset=["tile", "month", "scene_id"]
    )

    protected = {}

    for row in manifest.itertuples(index=False):
        tile = str(row.tile)
        month = str(row.month)
        scene_id = str(row.scene_id)

        key = (tile, month)

        previous = protected.get(key)

        if previous is not None and previous != scene_id:
            raise RuntimeError(
                "Manifest contains conflicting scene identities for "
                f"{tile} {month}: {previous} versus {scene_id}"
            )

        protected[key] = scene_id

    print("Manifest-protected tile/month pairs:", len(protected))

    return protected


def validate_selection_against_manifest(
    existing,
    manifest_protection,
):
    for row in existing.itertuples(index=False):
        key = (str(row.tile), str(row.month))
        selected_scene_id = str(row.scene_id)

        manifest_scene_id = manifest_protection.get(key)

        if (
            manifest_scene_id is not None
            and manifest_scene_id != selected_scene_id
        ):
            raise RuntimeError(
                "Selection CSV and processing manifest disagree for "
                f"{key[0]} {key[1]}: "
                f"selection={selected_scene_id}, "
                f"manifest={manifest_scene_id}"
            )


def write_selection_atomically(dataframe):
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            prefix="sentinel2_selection_",
            dir=OUTPUT_FILE.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            dataframe.to_csv(
                temporary_file,
                index=False,
            )

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        temporary_path.replace(OUTPUT_FILE)

    except Exception:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

        raise


# ---------------------------------------------------------
# INCREMENTAL SCENE SEARCH
# ---------------------------------------------------------

def search_new_scenes(boundary, existing, manifest_protection):
    today_utc = datetime.now(timezone.utc).date().isoformat()

    if today_utc < SEARCH_START_DATE:
        raise RuntimeError(
            f"Current UTC date {today_utc} is earlier than "
            f"configured search start {SEARCH_START_DATE}."
        )

    pinned_pairs = {
        (str(row.tile), str(row.month))
        for row in existing.itertuples(index=False)
    }

    protected_pairs = set(manifest_protection)

    already_protected = pinned_pairs | protected_pairs

    print("\nIncremental Sentinel-2 search")
    print("=" * 60)
    print("Search period:", f"{SEARCH_START_DATE}/{today_utc}")
    print("Existing selection pairs:", len(pinned_pairs))
    print("Manifest-protected pairs:", len(protected_pairs))
    print("New tile/month pairs only will be appended.")

    client = Client.open(STAC_URL)

    search = client.search(
        collections=[COLLECTION],
        bbox=BBOX,
        datetime=f"{SEARCH_START_DATE}/{today_utc}",
        query={
            "eo:cloud_cover": {
                "lt": MAX_CLOUD_COVER_PERCENT
            }
        },
        max_items=MAX_ITEMS,
    )

    candidates = defaultdict(list)

    items_seen = 0
    intersecting_items = 0

    for item in search.items():
        items_seen += 1

        if not item.geometry:
            continue

        footprint = shape(item.geometry)

        if not footprint.intersects(boundary):
            continue

        intersecting_items += 1

        tile = item.properties.get("s2:mgrs_tile")

        if not tile or not item.datetime:
            continue

        month = item.datetime.strftime("%Y-%m")
        key = (str(tile), month)

        # Never search for a replacement for a pinned pair.
        if key in already_protected:
            continue

        cloud_cover = item.properties.get("eo:cloud_cover")

        if cloud_cover is None:
            continue

        try:
            cloud_cover = float(cloud_cover)
        except (TypeError, ValueError):
            continue

        if not 0 <= cloud_cover <= 100:
            continue

        if cloud_cover >= MAX_CLOUD_COVER_PERCENT:
            continue

        candidates[key].append({
            "tile": str(tile),
            "month": month,
            "date": item.datetime.isoformat(),
            "scene_id": item.id,
            # STAC eo:cloud_cover is already expressed as percent.
            "cloud_cover_percent": round(cloud_cover, 4),
            "platform": item.properties.get("platform"),
            "datetime": item.datetime.isoformat(),
            "candidate_count": 0,
        })

    print("\nSTAC items examined:", items_seen)
    print("Items intersecting Uttarakhand:", intersecting_items)
    print("New tile/month pairs with candidates:", len(candidates))

    selected_new = []

    for key, scenes in sorted(candidates.items()):
        best = min(
            scenes,
            key=lambda scene: (
                scene["cloud_cover_percent"],
                scene["datetime"],
                scene["scene_id"],
            ),
        )

        best["candidate_count"] = len(scenes)
        selected_new.append(best)

    return selected_new, today_utc


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("\nVANDRISHTI AI")
    print("INCREMENTAL SENTINEL-2 SCENE SELECTOR")
    print("=" * 60)

    boundary = load_boundary()
    existing = load_existing_selection()
    manifest_protection = load_manifest_protection()

    validate_selection_against_manifest(
        existing,
        manifest_protection,
    )

    selected_new, today_utc = search_new_scenes(
        boundary,
        existing,
        manifest_protection,
    )

    if not selected_new:
        print("\nNo new tile/month combinations found.")
        print("Existing selection CSV will remain unchanged.")
        print("Pinned scenes:", len(existing))
        return

    new_dataframe = pd.DataFrame(
        selected_new,
        columns=OUTPUT_COLUMNS,
    )

    combined = pd.concat(
        [
            existing,
            new_dataframe,
        ],
        ignore_index=True,
        sort=False,
    )

    # Preserve all existing rows and normalize the output column set.
    for column in OUTPUT_COLUMNS:
        if column not in combined.columns:
            combined[column] = None

    combined = combined[OUTPUT_COLUMNS]

    combined["tile"] = combined["tile"].astype(str)
    combined["month"] = combined["month"].astype(str)
    combined["scene_id"] = combined["scene_id"].astype(str)

    if combined.duplicated(["tile", "month"]).any():
        raise RuntimeError(
            "Safety check failed: duplicate tile/month pairs "
            "would be written."
        )

    if combined["scene_id"].duplicated().any():
        raise RuntimeError(
            "Safety check failed: duplicate scene IDs "
            "would be written."
        )

    # Confirm that no previously pinned scene was changed.
    combined_lookup = {
        (str(row.tile), str(row.month)): str(row.scene_id)
        for row in combined.itertuples(index=False)
    }

    for row in existing.itertuples(index=False):
        key = (str(row.tile), str(row.month))

        if combined_lookup.get(key) != str(row.scene_id):
            raise RuntimeError(
                f"Pinned scene changed unexpectedly: {key}"
            )

    combined = combined.sort_values(
        ["month", "tile"]
    ).reset_index(drop=True)

    write_selection_atomically(combined)

    print("\nSCENE SELECTION UPDATE")
    print("=" * 60)
    print("UTC search through:", today_utc)
    print("Previously pinned scenes:", len(existing))
    print("New scenes appended:", len(selected_new))
    print("Total selected scenes:", len(combined))
    print("Distinct tiles:", combined["tile"].nunique())
    print("Months:", sorted(combined["month"].unique()))

    print("\nScenes per month:")
    print(
        combined.groupby("month").size().to_string()
    )

    print("\nNewly appended scenes:")
    print(
        new_dataframe[
            [
                "tile",
                "month",
                "cloud_cover_percent",
                "candidate_count",
                "scene_id",
            ]
        ].to_string(index=False)
    )

    if today_utc[:7] == "2026-12":
        print(
            "\nNOTE: December 2026 is month-to-date. "
            "It is not a complete monthly observation period."
        )

    print("\nSaved:", OUTPUT_FILE)
    print("Existing scene selections were preserved.")


if __name__ == "__main__":
    main()
