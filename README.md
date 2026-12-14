# VanDrishti — integrated project

    VanDrishti/
      backend/        FastAPI + SQLite (also serves the dashboard)
      frontend/       index.html dashboard (Leaflet map, live API mode)
      intelligence/   AI/ML pipelines, reports, docs (from UKIS_HACKATHON)
      tools/          seed_demo.py, ingest_candidates.py

## Run (one command, one port)
    cd backend
    python -m venv .venv && .venv\Scripts\activate      # Windows (source .venv/bin/activate on Mac/Linux)
    pip install -r requirements.txt
    uvicorn main:app --reload

Open http://127.0.0.1:8000  (dashboard)  and  /docs  (API docs).
The dashboard is served by the backend, so there is no CORS setup and no separate `http.server`.

## Fill it with data
    python tools/seed_demo.py                       # 6 illustrative demo records
    python tools/ingest_candidates.py events.csv --type fire --risk high --conf-col confidence

## What was changed to integrate
- backend: new `/api/v1/detections`, `/api/v1/summary`, `/api/v1/alerts` (the paths the frontend calls) that map
  DB rows to the frontend shape (confidence 0-1 -> %, forest_change -> change, pending -> "Open", titles/actions).
  Original endpoints are unchanged. `GET /` now serves the dashboard.
- backend: optional `source`, `observation`, `location_name` fields (auto-migrated) so AI output keeps provenance.
- frontend: `API_BASE_URL` = same origin, `DEMO_MODE = false` (falls back to demo data if the API is down).

## Known gaps
- The supplied `vandrishti.db` was corrupt ("database disk image is malformed") and was not included; a fresh one is created on first run.
- `intelligence/` ships code and docs only, without datasets or model weights. Its outputs (FIRMS candidate events etc.)
  must be exported to CSV and pushed with `ingest_candidates.py`; drone detections are in image pixels (no lat/lng) so they can't be mapped as-is.
- No authentication; outputs are unverified candidates, not confirmed fires.
