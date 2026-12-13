from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_STATES = {"pending", "running", "validating", "completed", "failed", "retrying", "blocked"}


class StateManager:
    """Local single-writer checkpoint database; never mounted for distributed writes."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
              project_id TEXT NOT NULL, task_id TEXT NOT NULL, state TEXT NOT NULL,
              attempts INTEGER NOT NULL DEFAULT 0, remote_job_id TEXT,
              dependency_hash TEXT NOT NULL, output_checksum TEXT,
              error TEXT, updated_at TEXT NOT NULL,
              PRIMARY KEY(project_id, task_id));
            CREATE TABLE IF NOT EXISTS cache (
              cache_key TEXT PRIMARY KEY, output_path TEXT NOT NULL,
              checksum TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS projects (
              project_id TEXT PRIMARY KEY, manifest_path TEXT NOT NULL,
              mode TEXT NOT NULL, state TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS creative_sessions (
              session_id TEXT PRIMARY KEY, provider TEXT NOT NULL,
              category TEXT, mood TEXT, selected_topic TEXT,
              state TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS creative_topics (
              session_id TEXT NOT NULL, topic_id TEXT NOT NULL,
              payload_json TEXT NOT NULL, selected INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL,
              PRIMARY KEY(session_id, topic_id));
            CREATE TABLE IF NOT EXISTS task_dependencies (
              project_id TEXT NOT NULL, task_id TEXT NOT NULL,
              depends_on TEXT NOT NULL,
              PRIMARY KEY(project_id, task_id, depends_on));
            CREATE TABLE IF NOT EXISTS provider_jobs (
              project_id TEXT NOT NULL, task_id TEXT NOT NULL,
              provider TEXT NOT NULL, provider_job_id TEXT NOT NULL,
              status TEXT NOT NULL, payload_json TEXT,
              updated_at TEXT NOT NULL,
              PRIMARY KEY(project_id, task_id));
            CREATE TABLE IF NOT EXISTS resource_events (
              event_id INTEGER PRIMARY KEY AUTOINCREMENT,
              project_id TEXT NOT NULL, task_id TEXT NOT NULL,
              resource TEXT NOT NULL, duration_seconds REAL NOT NULL,
              status TEXT NOT NULL, remote_job_id TEXT,
              created_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS automation_inputs (
              path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
              status TEXT NOT NULL, project_id TEXT,
              updated_at TEXT NOT NULL);
            """)

    def set_task(self, project_id: str, task_id: str, state: str, dependency_hash: str,
                 *, error: str | None = None, remote_job_id: str | None = None,
                 output_checksum: str | None = None, increment_attempt: bool = False) -> None:
        if state not in VALID_STATES:
            raise ValueError(f"invalid task state: {state}")
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.execute("""
            INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id, task_id) DO UPDATE SET
              state=excluded.state,
              attempts=tasks.attempts + ?, remote_job_id=excluded.remote_job_id,
              dependency_hash=excluded.dependency_hash,
              output_checksum=excluded.output_checksum, error=excluded.error,
              updated_at=excluded.updated_at
            """, (project_id, task_id, state, int(increment_attempt), remote_job_id,
                  dependency_hash, output_checksum, error, now, int(increment_attempt)))

    def tasks(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM tasks WHERE project_id=? ORDER BY task_id", (project_id,))
            return [dict(row) for row in rows]

    def task(self, project_id: str, task_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM tasks WHERE project_id=? AND task_id=?", (project_id, task_id)
            ).fetchone()
            return dict(row) if row else None

    def register_project(self, project_id: str, manifest_path: Path, mode: str,
                         state: str = "running") -> None:
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.execute("""
            INSERT INTO projects VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET manifest_path=excluded.manifest_path,
              mode=excluded.mode, state=excluded.state, updated_at=excluded.updated_at
            """, (project_id, str(manifest_path.resolve()), mode, state, now))

    def project(self, project_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM projects WHERE project_id=?", (project_id,)).fetchone()
            return dict(row) if row else None

    def projects(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM projects ORDER BY updated_at DESC")
            return [dict(row) for row in rows]

    def cache_get(self, cache_key: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM cache WHERE cache_key=?", (cache_key,)).fetchone()
            return dict(row) if row else None

    def cache_put(self, cache_key: str, output_path: str, checksum: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
                (cache_key, output_path, checksum, datetime.now(UTC).isoformat()),
            )

    def set_project_state(self, project_id: str, state: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE projects SET state=?, updated_at=? WHERE project_id=?",
                       (state, datetime.now(UTC).isoformat(), project_id))

    def invalidate_from(self, project_id: str, task_prefixes: tuple[str, ...]) -> int:
        if not task_prefixes:
            return 0
        clauses = " OR ".join("task_id LIKE ?" for _ in task_prefixes)
        values = tuple(f"{prefix}%" for prefix in task_prefixes)
        with self.connect() as db:
            cursor = db.execute(
                f"UPDATE tasks SET state='pending', output_checksum=NULL, "  # noqa: S608
                f"error='invalidated' WHERE project_id=? AND ({clauses})",
                (project_id, *values),
            )
            return cursor.rowcount

    def active_remote_jobs(self, project_id: str) -> list[str]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT remote_job_id FROM tasks WHERE project_id=? "
                "AND state IN ('running','retrying') AND remote_job_id IS NOT NULL",
                (project_id,),
            )
            return [row[0] for row in rows]

    def reconcile_stale(self, project_id: str) -> int:
        with self.connect() as db:
            cursor = db.execute(
                "UPDATE tasks SET state='retrying', error='stale running task' "
                "WHERE project_id=? AND state IN ('running','validating')", (project_id,)
            )
            return cursor.rowcount

    def create_creative_session(self, session_id: str, provider: str,
                                category: str, mood: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.execute(
                "INSERT INTO creative_sessions VALUES (?, ?, ?, ?, NULL, 'topics', ?, ?)",
                (session_id, provider, category, mood, now, now),
            )

    def save_topics(self, session_id: str, topics: list[dict[str, Any]]) -> None:
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.executemany(
                "INSERT OR REPLACE INTO creative_topics VALUES (?, ?, ?, 0, ?)",
                [(session_id, item["topic_id"], json.dumps(item), now) for item in topics],
            )

    def creative_topics(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload_json FROM creative_topics WHERE session_id=? ORDER BY topic_id",
                (session_id,),
            )
            return [json.loads(row[0]) for row in rows]

    def creative_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM creative_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def creative_history(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload_json FROM creative_topics ORDER BY created_at"
            )
            return [json.loads(row[0]) for row in rows]

    def select_topic(self, session_id: str, topic_id: str) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        with self.connect() as db:
            row = db.execute(
                "SELECT payload_json FROM creative_topics WHERE session_id=? AND topic_id=?",
                (session_id, topic_id),
            ).fetchone()
            if not row:
                raise ValueError(f"unknown creative topic: {topic_id}")
            db.execute("UPDATE creative_topics SET selected=(topic_id=?) WHERE session_id=?",
                       (topic_id, session_id))
            db.execute(
                "UPDATE creative_sessions SET selected_topic=?, state='selected', updated_at=? "
                "WHERE session_id=?", (topic_id, now, session_id),
            )
            return json.loads(row[0])

    def add_dependencies(self, project_id: str, task_id: str,
                         depends_on: list[str]) -> None:
        with self.connect() as db:
            db.executemany(
                "INSERT OR IGNORE INTO task_dependencies VALUES (?, ?, ?)",
                [(project_id, task_id, dependency) for dependency in depends_on],
            )

    def invalidate_dependents(self, project_id: str, changed_tasks: list[str]) -> int:
        pending = list(changed_tasks)
        affected = set(changed_tasks)
        with self.connect() as db:
            while pending:
                current = pending.pop()
                rows = db.execute(
                    "SELECT task_id FROM task_dependencies WHERE project_id=? AND depends_on=?",
                    (project_id, current),
                )
                for row in rows:
                    if row[0] not in affected:
                        affected.add(row[0])
                        pending.append(row[0])
            if not affected:
                return 0
            placeholders = ",".join("?" for _ in affected)
            cursor = db.execute(
                f"UPDATE tasks SET state='pending', output_checksum=NULL, error='dependency changed' "  # noqa: S608
                f"WHERE project_id=? AND task_id IN ({placeholders})",
                (project_id, *sorted(affected)),
            )
            return cursor.rowcount

    def save_provider_job(self, project_id: str, task_id: str, provider: str,
                          provider_job_id: str, status: str,
                          payload: dict[str, Any] | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO provider_jobs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (project_id, task_id, provider, provider_job_id, status,
                 json.dumps(payload or {}), datetime.now(UTC).isoformat()),
            )

    def record_resource_event(self, project_id: str, task_id: str, resource: str,
                              duration_seconds: float, status: str,
                              remote_job_id: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO resource_events "
                "(project_id, task_id, resource, duration_seconds, status, remote_job_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (project_id, task_id, resource, max(0.0, duration_seconds), status,
                 remote_job_id, datetime.now(UTC).isoformat()),
            )

    def resource_events(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT task_id AS task, resource, duration_seconds, status, remote_job_id, "
                "created_at FROM resource_events WHERE project_id=? ORDER BY event_id",
                (project_id,),
            )
            return [dict(row) for row in rows]

    def provider_jobs(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM provider_jobs WHERE project_id=? ORDER BY task_id", (project_id,)
            )
            return [dict(row) for row in rows]

    def automation_input_needs_processing(self, path: Path, fingerprint: str) -> bool:
        resolved = str(path.resolve())
        with self.connect() as db:
            row = db.execute(
                "SELECT fingerprint, status FROM automation_inputs WHERE path=?", (resolved,)
            ).fetchone()
            return not row or row[0] != fingerprint or row[1] == "failed"

    def set_automation_input(self, path: Path, fingerprint: str, status: str,
                             project_id: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO automation_inputs VALUES (?, ?, ?, ?, ?)",
                (str(path.resolve()), fingerprint, status, project_id,
                 datetime.now(UTC).isoformat()),
            )


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
