"""
Module 5: SQLite action log (Data Management requirement).

Every important action (login, upload, analysis, report, question, blocked input) is stored
with a UTC timestamp, the user, their role and a short detail. The log is append-only from the
app's point of view: there is no update or delete function.

Note: on Streamlit Community Cloud the disk is not permanent, so the log can reset when the app
restarts. That is fine for the demo; for real use point GRIDWISE_DB at a persistent path or
swap SQLite for PostgreSQL (only this file would change).
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "gridwise.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc    TEXT NOT NULL,
    username  TEXT NOT NULL,
    role      TEXT NOT NULL,
    action    TEXT NOT NULL,
    status    TEXT NOT NULL DEFAULT 'ok',
    detail    TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts_utc);
CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action);
"""

MAX_DETAIL_CHARS = 500


def db_path() -> Path:
    return Path(os.environ.get("GRIDWISE_DB", DEFAULT_DB))


def _connect() -> sqlite3.Connection:
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(p), timeout=10)


def init_db() -> None:
    with closing(_connect()) as con:
        con.executescript(SCHEMA)
        con.commit()


def log_action(username: str, role: str, action: str, detail: dict | str | None = None,
               status: str = "ok") -> bool:
    """Append one record. Never raises: logging must not break the app. Returns True if saved.
    Uses parameterised SQL (no string formatting), so user text cannot inject SQL."""
    try:
        if isinstance(detail, dict):
            detail = json.dumps(detail, default=str)
        detail = (detail or "")[:MAX_DETAIL_CHARS]
        init_db()
        with closing(_connect()) as con:
            con.execute(
                "INSERT INTO audit_log (ts_utc, username, role, action, status, detail) VALUES (?,?,?,?,?,?)",
                (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), str(username)[:50], str(role)[:20],
                 str(action)[:50], str(status)[:20], detail),
            )
            con.commit()
        return True
    except Exception:
        return False


def recent_logs(limit: int = 200, action: str | None = None) -> list[dict]:
    try:
        init_db()
        q = "SELECT id, ts_utc, username, role, action, status, detail FROM audit_log"
        args: list = []
        if action:
            q += " WHERE action = ?"
            args.append(action)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with closing(_connect()) as con:
            cur = con.execute(q, args)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    except Exception:
        return []


def count_logs() -> int:
    try:
        init_db()
        with closing(_connect()) as con:
            return int(con.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0])
    except Exception:
        return 0