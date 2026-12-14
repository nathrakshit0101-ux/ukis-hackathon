"""FastAPI application for the VanDrishti backend-only service."""

from datetime import datetime, timezone
from typing import Literal

import os
from pathlib import Path as FsPath

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from database import (
    acknowledge_alert,
    add_detection,
    create_table,
    get_all_alerts,
    get_all_detections,
    get_dashboard_summary,
    get_detection_by_id,
    get_detection_history,
    migrate_database,
    update_verification,
)


app = FastAPI(
    title="VanDrishti Backend",
    version="1.0.0",
    description=(
        "Backend APIs and SQLite persistence for VanDrishti detection records, "
        "verification, alerts, history, and summary statistics. "
        "This service does not perform AI/ML inference or provide a frontend."
    ),
)


# CORS configuration for local frontend development.
# Add the exact trusted frontend origin here if required later.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    """Create database tables and apply safe schema migration."""
    create_table()
    migrate_database()

    # Optional: on free hosts the SQLite file resets, so seed demo rows when
    # SEED_DEMO=1 and the table is empty. Records are illustrative only.
    if os.environ.get("SEED_DEMO") == "1" and get_all_detections(limit=1)["total"] == 0:
        for lat, lng, kind, risk, conf, loc in [
            (30.18, 78.95, "fire", "high", .93, "Uttarkashi region"),
            (29.95, 79.25, "forest_change", "medium", .87, "Almora region"),
            (30.35, 78.75, "risk", "high", .89, "Dehradun region"),
            (29.78, 79.05, "recovery", "low", .91, "Pauri region"),
            (30.42, 79.32, "fire", "high", .84, "Chamoli region"),
            (29.38, 79.46, "forest_change", "medium", .78, "Nainital region"),
        ]:
            add_detection({
                "latitude": lat, "longitude": lng, "detection_type": kind,
                "risk_level": risk, "confidence": conf,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "DEMO SEED (illustrative)",
                "observation": "Illustrative record for demonstration only.",
                "location_name": loc,
            })


class Detection(BaseModel):
    """Validated detection payload."""

    model_config = ConfigDict(extra="forbid")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    detection_type: Literal[
        "fire", "forest_change", "risk", "recovery"
    ]

    risk_level: Literal["low", "medium", "high"]

    confidence: float = Field(ge=0, le=1)

    image_reference: str | None = Field(
        default=None,
        max_length=500
    )

    # Optional provenance fields (used by AI/ML ingestion)
    source: str | None = Field(default=None, max_length=200)
    observation: str | None = Field(default=None, max_length=1000)
    location_name: str | None = Field(default=None, max_length=200)


def _as_utc(value: datetime) -> datetime:
    """Normalize date/time values to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


FRONTEND_DIR = FsPath(__file__).resolve().parent.parent / "frontend"


@app.get("/", include_in_schema=False)
def home():
    """Serve the dashboard (same origin as the API, so no CORS needed)."""
    index = FRONTEND_DIR / "index.html"

    if index.is_file():
        return FileResponse(index)

    return {
        "message": "VanDrishti backend is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# CREATE A NEW DETECTION
@app.post("/detections", status_code=201)
def create_detection(detection: Detection):
    record = detection.model_dump()

    record["timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    record_id = add_detection(record)

    record["id"] = record_id
    record["verification_status"] = "pending"

    return {
        "message": "Detection saved successfully",
        "detection": record
    }


# RETRIEVE DETECTIONS WITH FILTERING AND PAGINATION
@app.get("/detections")
def retrieve_detections(
    risk_level: Literal[
        "low", "medium", "high"
    ] | None = Query(default=None),

    detection_type: Literal[
        "fire", "forest_change", "risk", "recovery"
    ] | None = Query(default=None),

    verification_status: Literal[
        "pending", "verified", "rejected"
    ] | None = Query(default=None),

    limit: int = Query(
        default=100,
        ge=1,
        le=500
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):
    return get_all_detections(
        risk_level=risk_level,
        detection_type=detection_type,
        verification_status=verification_status,
        limit=limit,
        offset=offset
    )


# RETRIEVE A SINGLE DETECTION
@app.get("/detections/{detection_id}")
def retrieve_detection(
    detection_id: int = Path(gt=0)
):
    detection = get_detection_by_id(detection_id)

    if detection is None:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    return detection


# UPDATE DETECTION VERIFICATION STATUS
@app.patch("/detections/{detection_id}/verify")
def verify_detection(
    detection_id: int = Path(gt=0),

    status: Literal[
        "pending", "verified", "rejected"
    ] = Query(...)
):
    success = update_verification(
        detection_id,
        status
    )

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Detection with ID {detection_id} not found"
        )

    return {
        "message": "Verification status updated successfully",
        "detection_id": detection_id,
        "verification_status": status
    }


# DETECTION HISTORY WITH DATE FILTERING
@app.get("/history")
def detection_history(
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None)
):
    normalized_start = (
        _as_utc(start_date)
        if start_date is not None
        else None
    )

    normalized_end = (
        _as_utc(end_date)
        if end_date is not None
        else None
    )

    if (
        normalized_start is not None
        and normalized_end is not None
        and normalized_start > normalized_end
    ):
        raise HTTPException(
            status_code=400,
            detail="Start date cannot be after end date"
        )

    return get_detection_history(
        normalized_start.isoformat()
        if normalized_start else None,

        normalized_end.isoformat()
        if normalized_end else None
    )


# RETRIEVE ALERTS
@app.get("/alerts")
def retrieve_alerts(
    status: Literal[
        "active", "acknowledged"
    ] | None = Query(default=None)
):
    alerts = get_all_alerts(status)

    return {
        "total_alerts": len(alerts),
        "alerts": alerts
    }


# ACKNOWLEDGE AN ALERT
@app.patch("/alerts/{alert_id}/acknowledge")
def acknowledge_alert_api(
    alert_id: int = Path(gt=0)
):
    success = acknowledge_alert(alert_id)

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Alert with ID {alert_id} not found"
        )

    return {
        "message": "Alert acknowledged successfully",
        "alert_id": alert_id,
        "status": "acknowledged"
    }


# DASHBOARD SUMMARY
@app.get("/dashboard/summary")
def dashboard_summary():
    return get_dashboard_summary()


# ---------------------------------------------------------------------------
# FRONTEND ADAPTER  (/api/v1/*)
# Maps backend records to the contract documented in README_INTEGRATION.md.
# ---------------------------------------------------------------------------
_TITLES = {
    "fire": "Possible Forest Fire",
    "forest_change": "Forest Cover Change",
    "risk": "High Risk Zone",
    "recovery": "Vegetation Recovery",
}

_ACTIONS = {
    "fire": "Send for field verification and monitor the area.",
    "forest_change": "Compare with a previous satellite observation.",
    "risk": "Increase monitoring and review weather/terrain context.",
    "recovery": "Continue monitoring the recovery trend.",
}

_STATUS = {
    "pending": "Open",
    "verified": "Verified",
    "rejected": "Rejected",
}


def _to_frontend(row: dict) -> dict:
    kind = row["detection_type"]
    lat, lng = row["latitude"], row["longitude"]

    return {
        "id": f"VD-{row['id']:03d}",
        "db_id": row["id"],
        "type": "change" if kind == "forest_change" else kind,
        "title": _TITLES.get(kind, "Forest event"),
        "location": row.get("location_name") or f"{lat:.3f}, {lng:.3f}",
        "lat": lat,
        "lng": lng,
        "risk": row["risk_level"].capitalize(),
        "confidence": round(row["confidence"] * 100, 1),
        "timestamp": row["timestamp"],
        "source": row.get("source") or row.get("image_reference") or "VanDrishti backend",
        "observation": row.get("observation")
        or "Candidate observation for review; not a confirmed incident.",
        "action": _ACTIONS.get(kind, "Review this event."),
        "status": _STATUS.get(row["verification_status"], "Open"),
        "verification_status": row["verification_status"],
    }


@app.get("/api/v1/detections")
def api_detections(
    risk_level: Literal["low", "medium", "high"] | None = Query(default=None),
    detection_type: Literal[
        "fire", "forest_change", "risk", "recovery"
    ] | None = Query(default=None),
    verification_status: Literal[
        "pending", "verified", "rejected"
    ] | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    result = get_all_detections(
        risk_level=risk_level,
        detection_type=detection_type,
        verification_status=verification_status,
        limit=limit,
        offset=offset,
    )

    return {
        "total": result["total"],
        "data": [_to_frontend(r) for r in result["detections"]],
    }


@app.get("/api/v1/summary")
def api_summary():
    return get_dashboard_summary()


@app.get("/api/v1/alerts")
def api_alerts(
    status: Literal["active", "acknowledged"] | None = Query(default=None),
):
    return retrieve_alerts(status)
