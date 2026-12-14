"""SQLite persistence layer for the VanDrishti backend."""

import sqlite3
from pathlib import Path
from typing import Any


# Keep the database beside this file.
DATABASE_NAME = Path(__file__).resolve().parent / "vandrishti.db"


# ESTABLISH DATABASE CONNECTION
def get_connection() -> sqlite3.Connection:

    connection = sqlite3.connect(
        str(DATABASE_NAME),
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    # Enable foreign key constraints
    connection.execute("PRAGMA foreign_keys = ON")

    # Wait if database is temporarily locked
    connection.execute("PRAGMA busy_timeout = 10000")

    return connection


# CREATE DATABASE TABLES
def create_table() -> None:

    connection = get_connection()

    try:

        # Detection table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                detection_type TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL,
                image_reference TEXT,
                verification_status TEXT NOT NULL DEFAULT 'pending'
            )
        """)

        # Alerts table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                message TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                FOREIGN KEY (detection_id)
                    REFERENCES detections(id)
            )
        """)

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# DATABASE MIGRATION
def migrate_database() -> None:

    connection = get_connection()

    try:

        columns = connection.execute(
            "PRAGMA table_info(detections)"
        ).fetchall()

        column_names = {
            column["name"] for column in columns
        }

        # Add verification_status to older databases
        # Optional provenance columns (AI/ML ingestion)
        for col in ("source", "observation", "location_name"):
            if col not in column_names:
                connection.execute(
                    f"ALTER TABLE detections ADD COLUMN {col} TEXT"
                )

        if "verification_status" not in column_names:

            connection.execute("""
                ALTER TABLE detections
                ADD COLUMN verification_status
                TEXT NOT NULL DEFAULT 'pending'
            """)

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ADD A NEW DETECTION
def add_detection(record: dict[str, Any]) -> int:

    connection = get_connection()

    try:

        cursor = connection.execute("""
            INSERT INTO detections (
                latitude,
                longitude,
                detection_type,
                risk_level,
                confidence,
                timestamp,
                image_reference,
                source,
                observation,
                location_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["latitude"],
            record["longitude"],
            record["detection_type"],
            record["risk_level"],
            record["confidence"],
            record["timestamp"],
            record.get("image_reference"),
            record.get("source"),
            record.get("observation"),
            record.get("location_name")
        ))

        detection_id = int(cursor.lastrowid)

        # Automatically generate alert for high-risk detection
        if record["risk_level"] == "high":

            message = (
                f"High-risk {record['detection_type']} detected"
            )

            connection.execute("""
                INSERT INTO alerts (
                    detection_id,
                    message,
                    severity,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                detection_id,
                message,
                "high",
                "active",
                record["timestamp"]
            ))

        # Save detection and alert together
        connection.commit()

        return detection_id

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# RETRIEVE DETECTIONS WITH FILTERING AND PAGINATION
def get_all_detections(
    risk_level: str | None = None,
    detection_type: str | None = None,
    verification_status: str | None = None,
    limit: int = 100,
    offset: int = 0
) -> dict[str, Any]:

    connection = get_connection()

    try:

        conditions = []
        parameters = []

        if risk_level is not None:
            conditions.append("risk_level = ?")
            parameters.append(risk_level)

        if detection_type is not None:
            conditions.append("detection_type = ?")
            parameters.append(detection_type)

        if verification_status is not None:
            conditions.append("verification_status = ?")
            parameters.append(verification_status)

        # Build WHERE clause
        where_clause = ""

        if conditions:
            where_clause = (
                " WHERE " + " AND ".join(conditions)
            )

        # Count matching records
        total = connection.execute(
            "SELECT COUNT(*) FROM detections" + where_clause,
            parameters
        ).fetchone()[0]

        # Retrieve selected page
        rows = connection.execute(
            """
            SELECT * FROM detections
            """ + where_clause + """
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            parameters + [limit, offset]
        ).fetchall()

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "detections": [
                dict(row) for row in rows
            ]
        }

    finally:
        connection.close()


# RETRIEVE A DETECTION BY ID
def get_detection_by_id(
    detection_id: int
) -> dict[str, Any] | None:

    connection = get_connection()

    try:

        row = connection.execute("""
            SELECT *
            FROM detections
            WHERE id = ?
        """, (detection_id,)).fetchone()

        if row is None:
            return None

        return dict(row)

    finally:
        connection.close()


# DETECTION HISTORY
def get_detection_history(
    start_date: str | None = None,
    end_date: str | None = None
) -> list[dict[str, Any]]:

    connection = get_connection()

    try:

        query = (
            "SELECT * FROM detections WHERE 1=1"
        )

        parameters = []

        if start_date is not None:
            query += " AND timestamp >= ?"
            parameters.append(start_date)

        if end_date is not None:
            query += " AND timestamp <= ?"
            parameters.append(end_date)

        query += " ORDER BY timestamp DESC, id DESC"

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

        return [
            dict(row) for row in rows
        ]

    finally:
        connection.close()


# RETRIEVE ALL ALERTS
def get_all_alerts(
    status: str | None = None
) -> list[dict[str, Any]]:

    connection = get_connection()

    try:

        if status is None:

            rows = connection.execute("""
                SELECT *
                FROM alerts
                ORDER BY id DESC
            """).fetchall()

        else:

            rows = connection.execute("""
                SELECT *
                FROM alerts
                WHERE status = ?
                ORDER BY id DESC
            """, (status,)).fetchall()

        return [
            dict(row) for row in rows
        ]

    finally:
        connection.close()


# ACKNOWLEDGE AN ALERT
def acknowledge_alert(
    alert_id: int
) -> bool:

    connection = get_connection()

    try:

        cursor = connection.execute("""
            UPDATE alerts
            SET status = 'acknowledged'
            WHERE id = ?
        """, (alert_id,))

        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# UPDATE VERIFICATION STATUS
def update_verification(
    detection_id: int,
    status: str
) -> bool:

    connection = get_connection()

    try:

        cursor = connection.execute("""
            UPDATE detections
            SET verification_status = ?
            WHERE id = ?
        """, (status, detection_id))

        connection.commit()

        return cursor.rowcount > 0

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# DASHBOARD SUMMARY
def get_dashboard_summary() -> dict[str, Any]:

    connection = get_connection()

    try:

        # Total detections
        total_detections = connection.execute("""
            SELECT COUNT(*)
            FROM detections
        """).fetchone()[0]

        # Count by risk level
        risk_summary = {
            "low": 0,
            "medium": 0,
            "high": 0
        }

        risk_rows = connection.execute("""
            SELECT risk_level, COUNT(*) AS count
            FROM detections
            GROUP BY risk_level
        """).fetchall()

        for row in risk_rows:
            risk_summary[row["risk_level"]] = row["count"]

        # Count by detection type
        detection_type_summary = {
            "fire": 0,
            "forest_change": 0,
            "risk": 0,
            "recovery": 0
        }

        type_rows = connection.execute("""
            SELECT detection_type, COUNT(*) AS count
            FROM detections
            GROUP BY detection_type
        """).fetchall()

        for row in type_rows:
            detection_type_summary[row["detection_type"]] = row["count"]

        # Count by verification status
        verification_summary = {
            "pending": 0,
            "verified": 0,
            "rejected": 0
        }

        verification_rows = connection.execute("""
            SELECT verification_status, COUNT(*) AS count
            FROM detections
            GROUP BY verification_status
        """).fetchall()

        for row in verification_rows:
            verification_summary[row["verification_status"]] = row["count"]

        # Active alerts
        active_alerts = connection.execute("""
            SELECT COUNT(*)
            FROM alerts
            WHERE status = 'active'
        """).fetchone()[0]

        return {
            "total_detections": total_detections,
            "risk_summary": risk_summary,
            "detection_type_summary": detection_type_summary,
            "verification_summary": verification_summary,
            "active_alerts": active_alerts
        }

    finally:
        connection.close()