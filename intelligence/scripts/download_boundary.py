
from pathlib import Path
import requests
import json

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "uttarakhand_boundary.geojson"

# NIC India administrative boundary service
URL = (
    "https://livingatlas.esri.in/server/rest/services/"
    "IAB2024/India_Administrative_Boundaries_2024/"
    "MapServer/1/query"
)

PARAMS = {
    "where": "name='Uttarakhand'",
    "outFields": "*",
    "returnGeometry": "true",
    "outSR": "4326",
    "f": "geojson"
}


def download_boundary():
    print("Connecting to NIC administrative boundary service...")

    response = requests.get(URL, params=PARAMS, timeout=60)
    response.raise_for_status()

    boundary = response.json()

    if "error" in boundary:
        raise RuntimeError(
            f"NIC service error: {boundary['error']}"
        )

    features = boundary.get("features", [])

    if not features:
        raise ValueError(
            "No Uttarakhand boundary returned. "
            "Check the state name and service response."
        )

    # Save the original boundary response
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(boundary, file)

    print("\nBoundary downloaded successfully!")
    print("Features returned:", len(features))
    print("Saved to:", OUTPUT_FILE)

    print("\nBoundary properties:")
    print(features[0].get("properties", {}))


if __name__ == "__main__":
    download_boundary()
