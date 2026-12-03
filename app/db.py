"""SQLite persistence for searches, streamed feed events, and webhook logs."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DB_PATH = Path(__file__).resolve().parent / "data" / "findyourpet.db"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS searches (
                id TEXT PRIMARY KEY,
                species TEXT NOT NULL,
                description TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                city TEXT NOT NULL,
                photo_url TEXT NOT NULL,
                example_id TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                search_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (search_id) REFERENCES searches(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS webhook_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()


def create_search(
    search_id: str,
    species: str,
    description: str,
    last_seen: str,
    city: str,
    photo_url: str,
    example_id: Optional[str] = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO searches (id, species, description, last_seen, city, photo_url, example_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)
            """,
            (search_id, species, description, last_seen, city, photo_url, example_id, time.time()),
        )
        conn.commit()


def add_event(search_id: str, seq: int, event_type: str, payload: Dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO events (search_id, seq, event_type, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (search_id, seq, event_type, json.dumps(payload, ensure_ascii=False), time.time()),
        )
        conn.commit()


def finish_search(search_id: str, status: str = "watching") -> None:
    with get_conn() as conn:
        conn.execute("UPDATE searches SET status = ? WHERE id = ?", (status, search_id))
        conn.commit()


def get_search(search_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM searches WHERE id = ?", (search_id,)).fetchone()
        return dict(row) if row else None


def get_events(search_id: str, after_seq: int = 0) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT seq, event_type, payload_json, created_at FROM events WHERE search_id = ? AND seq > ? ORDER BY seq ASC",
            (search_id, after_seq),
        ).fetchall()
        out = []
        for r in rows:
            out.append({
                "seq": r["seq"],
                "type": r["event_type"],
                "data": json.loads(r["payload_json"]),
                "created_at": r["created_at"],
            })
        return out


def list_recent_searches(limit: int = 8) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, species, description, last_seen, city, photo_url, status, created_at FROM searches ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def log_webhook(source: str, payload: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO webhook_logs (source, payload, created_at) VALUES (?, ?, ?)",
            (source, payload, time.time()),
        )
        conn.commit()
