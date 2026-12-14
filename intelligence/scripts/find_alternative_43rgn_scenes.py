
import json
from datetime import datetime, timezone

from pystac_client import Client


SCENE_TO_EXCLUDE = (
    "S2B_MSIL2A_20261201T052159_R062_T43RGN_20261201T090052"
)

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"


def main():
    catalog = Client.open(CATALOG_URL)

    search = catalog.search(
        collections=[COLLECTION],
        datetime="2026-12-01T00:00:00Z/2026-12-06T23:59:59Z",
        query={"s2:mgrs_tile": {"eq": "43RGN"}},
    )

    items = list(search.items())

    candidates = []

    for item in items:
        if item.id == SCENE_TO_EXCLUDE:
            continue

        props = item.properties

        candidates.append({
            "scene_id": item.id,
            "datetime": (
                item.datetime.isoformat()
                if item.datetime else None
            ),
            "platform": props.get("platform"),
            "mgrs_tile": props.get("s2:mgrs_tile"),
            "cloud_cover_percent": props.get("eo:cloud_cover"),
            "processing_baseline": props.get("s2:processing_baseline"),
            "has_required_assets": all(
                key in item.assets
                for key in ["B04", "B08", "B11", "B12", "SCL"]
            ),
        })

    candidates.sort(
        key=lambda x: (
            x["cloud_cover_percent"]
            if x["cloud_cover_percent"] is not None
            else 999,
            x["datetime"] or "",
        )
    )

    report = {
        "tile": "43RGN",
        "search_period_utc": "2026-12-01 to 2026-12-06",
        "excluded_unusable_scene": SCENE_TO_EXCLUDE,
        "catalogue_items_found": len(items),
        "alternative_candidates": len(candidates),
        "candidates": candidates,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    print("=" * 70)
    print("ALTERNATIVE SENTINEL-2 SCENES: TILE 43RGN")
    print("=" * 70)
    print(json.dumps(report, indent=2))

    output = (
        "intelligence/reports/"
        "sentinel2_43RGN_alternative_candidates.json"
    )

    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nSaved:", output)
    print("Existing production selections and outputs were not modified.")


if __name__ == "__main__":
    main()
