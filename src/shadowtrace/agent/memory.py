"""SQLite-backed case memory for investigation history."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import DB_PATH
from ..config import AgentRun


class CaseMemory:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or DB_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, goal TEXT, created_at TEXT, report TEXT)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS steps (case_id TEXT, step INTEGER, payload TEXT, PRIMARY KEY (case_id, step))"
            )

    def _connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def save(self, run: AgentRun) -> str:
        case_id = run.case_id or uuid.uuid4().hex[:12]
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO cases (id, goal, created_at, report) VALUES (?, ?, ?, ?)",
                (case_id, run.goal, created, json.dumps(run.report, default=str)),
            )
            for index, step in enumerate(run.steps):
                connection.execute(
                    "INSERT OR REPLACE INTO steps (case_id, step, payload) VALUES (?, ?, ?)",
                    (case_id, index, json.dumps(step, default=str)),
                )
        return case_id

    def list_cases(self, limit: int = 20) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, goal, created_at FROM cases ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"id": row[0], "goal": row[1], "created_at": row[2]} for row in rows]

    def get_case(self, case_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute("SELECT goal, created_at, report FROM cases WHERE id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            steps = connection.execute(
                "SELECT payload FROM steps WHERE case_id = ? ORDER BY step", (case_id,)
            ).fetchall()
        return {
            "id": case_id,
            "goal": row[0],
            "created_at": row[1],
            "report": json.loads(row[2]),
            "steps": [json.loads(item[0]) for item in steps],
        }
