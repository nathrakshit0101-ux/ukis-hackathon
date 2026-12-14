"""Push AI/ML candidate events (CSV) into the VanDrishti backend.

Example:
  python ingest_candidates.py events.csv --type fire --risk high \
      --lat-col latitude --lon-col longitude --conf-col confidence \
      --source "NASA FIRMS VIIRS NOAA-21 (candidate)"

Rows are stored as pending (unverified) detections. Confidence must be 0-1
(values >1 are treated as percentages). Satellite hotspots are candidates,
not confirmed fires.
"""
import argparse, csv, json, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("csv_file")
ap.add_argument("--api", default="http://127.0.0.1:8000")
ap.add_argument("--type", default="fire", choices=["fire", "forest_change", "risk", "recovery"])
ap.add_argument("--risk", default="medium", choices=["low", "medium", "high"])
ap.add_argument("--lat-col", default="latitude")
ap.add_argument("--lon-col", default="longitude")
ap.add_argument("--conf-col", default=None, help="optional; default confidence 0.5")
ap.add_argument("--source", default="AI/ML intelligence layer")
ap.add_argument("--observation", default="Automated candidate observation; requires human verification.")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

sent = failed = 0
with open(a.csv_file, newline="", encoding="utf-8-sig") as fh:
    for i, row in enumerate(csv.DictReader(fh)):
        if a.limit and i >= a.limit:
            break
        try:
            conf = float(row[a.conf_col]) if a.conf_col else 0.5
            conf = conf / 100 if conf > 1 else conf
            body = {
                "latitude": float(row[a.lat_col]), "longitude": float(row[a.lon_col]),
                "detection_type": a.type, "risk_level": a.risk, "confidence": conf,
                "source": a.source, "observation": a.observation,
            }
            req = urllib.request.Request(a.api + "/detections", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            urllib.request.urlopen(req).read()
            sent += 1
        except Exception as e:
            failed += 1
            print(f"row {i}: {e}")
print(f"sent={sent} failed={failed}")
