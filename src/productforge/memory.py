from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class LongTermMemory:
    """SQLite-backed memory that survives across workflow runs."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
                CREATE INDEX IF NOT EXISTS idx_memories_run ON memories(run_id);
                """
            )

    def remember(self, run_id: str, kind: str, content: Any, **metadata: Any) -> int:
        payload = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO memories(run_id, kind, content, metadata) VALUES (?, ?, ?, ?)",
                (run_id, kind, payload, json.dumps(metadata, ensure_ascii=False)),
            )
            return int(cur.lastrowid)

    def recall(self, query: str, kind: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        terms = [term.lower() for term in query.split() if len(term) > 1]
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        sql += " ORDER BY id DESC LIMIT 200"
        with self._connect() as conn:
            rows = [dict(row) for row in conn.execute(sql, params)]
        for row in rows:
            text = row["content"].lower()
            row["relevance"] = sum(term in text for term in terms)
            row["metadata"] = json.loads(row["metadata"])
        return sorted(rows, key=lambda x: (x["relevance"], x["id"]), reverse=True)[:limit]

    def count(self, kind: str | None = None) -> int:
        with self._connect() as conn:
            if kind:
                return int(conn.execute("SELECT COUNT(*) FROM memories WHERE kind=?", (kind,)).fetchone()[0])
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

