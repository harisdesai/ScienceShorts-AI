"""SQLite-backed job registry derived from JSON pipeline state files."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("outputs") / "database" / "jobs.db"
DEFAULT_PIPELINE_DIR = Path("outputs") / "pipeline"

_JOB_COLUMNS = (
    "job_id",
    "topic",
    "status",
    "progress",
    "state_path",
    "final_video_path",
    "created_at",
    "updated_at",
)


class JobStoreError(RuntimeError):
    """Raised when reading pipeline state or updating the job registry fails."""


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {column: row[column] for column in _JOB_COLUMNS}


def _extract_job_record(
    state: Mapping[str, Any] | Any,
    *,
    state_path: Path | str | None = None,
) -> dict[str, Any]:
    if hasattr(state, "to_dict") and callable(state.to_dict):
        payload = state.to_dict()
    elif isinstance(state, Mapping):
        payload = dict(state)
    else:
        raise JobStoreError("Expected a PipelineState, mapping, or path to pipeline_state.json.")

    job_id = str(payload.get("job_id") or "").strip()
    if not job_id:
        raise JobStoreError("Job record requires a non-empty 'job_id'.")

    resolved_state_path = (
        str(state_path) if state_path is not None else str(payload.get("state_path") or "")
    )
    final_video_path = str(payload.get("final_video_path") or "")
    stages = payload.get("stages")
    if isinstance(stages, Mapping):
        video_status = str((stages.get("video") or {}).get("status") or "")
        audio_mix_status = str((stages.get("audio_mix") or {}).get("status") or "")
        if video_status != "completed" or audio_mix_status != "completed":
            final_video_path = ""

    return {
        "job_id": job_id,
        "topic": str(payload.get("topic") or ""),
        "status": str(payload.get("status") or ""),
        "progress": float(payload.get("progress") or 0.0),
        "state_path": resolved_state_path,
        "final_video_path": final_video_path,
        "created_at": str(payload.get("created_at") or ""),
        "updated_at": str(payload.get("updated_at") or ""),
    }


def _load_state_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except OSError as exc:
        raise JobStoreError(f"Failed to read pipeline state file '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise JobStoreError(f"Invalid JSON in pipeline state file '{path}': {exc}") from exc

    if not isinstance(payload, Mapping):
        raise JobStoreError(f"Pipeline state file '{path}' must contain a JSON object.")

    return _extract_job_record(payload, state_path=path)


class JobStore:
    """Manages the SQLite job registry while keeping JSON state files authoritative."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create the jobs table and indexes if they do not already exist."""
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    state_path TEXT NOT NULL DEFAULT '',
                    final_video_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_updated_at ON jobs (updated_at)"
            )

    def _upsert_with_conn(
        self, conn: sqlite3.Connection, record: Mapping[str, Any]
    ) -> dict[str, Any]:
        normalized = _extract_job_record(record)
        conn.execute(
            """
            INSERT INTO jobs (
                job_id,
                topic,
                status,
                progress,
                state_path,
                final_video_path,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                topic = excluded.topic,
                status = excluded.status,
                progress = excluded.progress,
                state_path = excluded.state_path,
                final_video_path = excluded.final_video_path,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at
            """,
            tuple(normalized[column] for column in _JOB_COLUMNS),
        )
        return normalized

    def upsert_job(self, job: Mapping[str, Any]) -> dict[str, Any]:
        """Insert or update a job record in a transaction."""
        self.initialize()
        with self._transaction() as conn:
            return self._upsert_with_conn(conn, job)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return a single job record by job_id, or None if not found."""
        self.initialize()
        with self._transaction() as conn:
            row = conn.execute(
                f"SELECT {', '.join(_JOB_COLUMNS)} FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_jobs(self, status: str | None = None) -> list[dict[str, Any]]:
        """List jobs ordered by most recently updated, optionally filtered by status."""
        self.initialize()
        columns_sql = ", ".join(_JOB_COLUMNS)
        order_sql = "ORDER BY updated_at DESC, created_at DESC, job_id ASC"
        with self._transaction() as conn:
            if status is not None:
                rows = conn.execute(
                    f"SELECT {columns_sql} FROM jobs WHERE status = ? {order_sql}",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {columns_sql} FROM jobs {order_sql}"
                ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def sync_from_state(
        self,
        state: Mapping[str, Any] | Path | str | Any,
        *,
        state_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Sync a single job record from a PipelineState, mapping, or pipeline_state.json path."""
        if isinstance(state, (Path, str)):
            path = Path(state)
            record = _load_state_file(path)
            if state_path is not None:
                record["state_path"] = str(state_path)
        else:
            record = _extract_job_record(state, state_path=state_path)
        return self.upsert_job(record)

    def rebuild_from_directory(
        self,
        pipeline_dir: Path | str = DEFAULT_PIPELINE_DIR,
        *,
        clear_existing: bool = True,
    ) -> list[dict[str, Any]]:
        """Rebuild the SQLite registry from pipeline_state.json files under pipeline_dir."""
        root = Path(pipeline_dir)
        records: list[dict[str, Any]] = []
        if root.exists():
            for state_file in sorted(root.rglob("pipeline_state.json")):
                records.append(_load_state_file(state_file))

        self.initialize()
        with self._transaction() as conn:
            if clear_existing:
                conn.execute("DELETE FROM jobs")
            for record in records:
                self._upsert_with_conn(conn, record)

        return self.list_jobs()
