import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass

from .config import get_storage_root


@dataclass(frozen=True)
class Job:
    id: str
    project_id: str
    status: str
    stage: str
    approval_token: str
    payload: dict
    error: str | None = None


def _db_path() -> str:
    path = os.path.join(get_storage_root(), "jobs", "jobs.db")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_db_path())
    connection.execute("PRAGMA busy_timeout=5000")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            status TEXT NOT NULL,
            stage TEXT NOT NULL,
            approval_token TEXT NOT NULL,
            payload TEXT NOT NULL,
            error TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS approval_records (
            token_hash TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            plan_fingerprint TEXT NOT NULL,
            approved_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            consumed_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS job_checkpoints (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            file_path TEXT,
            file_hash TEXT,
            batch_number INTEGER,
            completed_chunks INTEGER NOT NULL DEFAULT 0,
            checkpoint_data TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return connection


def create_plan(project_id: str, payload: dict) -> Job:
    job_id = str(uuid.uuid4())
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    approval_token = uuid.uuid4().hex
    token_hash = hashlib.sha256(approval_token.encode("utf-8")).hexdigest()
    plan_fingerprint = hashlib.sha256(
        f"{project_id}:{raw}".encode("utf-8")
    ).hexdigest()
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=15)
    with closing(_connect()) as connection:
        connection.execute(
            "INSERT INTO jobs VALUES (?, ?, 'Planned', 'planning', ?, ?, NULL, CURRENT_TIMESTAMP)",
            (job_id, project_id, token_hash, raw),
        )
        connection.execute(
            """
            INSERT INTO approval_records
            (token_hash, job_id, plan_fingerprint, approved_at, expires_at, consumed_at)
            VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (
                token_hash,
                job_id,
                plan_fingerprint,
                now.isoformat(),
                expires.isoformat(),
            ),
        )
        connection.commit()
    return Job(job_id, project_id, "Planned", "planning", approval_token, payload)


def get_job(job_id: str) -> Job | None:
    with closing(_connect()) as connection:
        row = connection.execute(
            "SELECT id, project_id, status, stage, payload, error "
            "FROM jobs WHERE id=?",
            (job_id,),
        ).fetchone()
    if not row:
        return None
    return Job(row[0], row[1], row[2], row[3], "", json.loads(row[4]), row[5])


def update_job(
    job_id: str,
    *,
    status: str,
    stage: str,
    error: str | None = None,
) -> None:
    with closing(_connect()) as connection:
        connection.execute(
            "UPDATE jobs SET status=?, stage=?, error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (status, stage, error, job_id),
        )
        connection.commit()


def validate_approval(job_id: str, approval_token: str) -> bool:
    if not approval_token:
        return False
    token_hash = hashlib.sha256(approval_token.encode("utf-8")).hexdigest()
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect()) as connection:
        row = connection.execute(
            """
            SELECT expires_at, consumed_at
            FROM approval_records
            WHERE token_hash=? AND job_id=?
            """,
            (token_hash, job_id),
        ).fetchone()
        if not row or row[1] is not None:
            return False
        try:
            expires_at = datetime.fromisoformat(row[0])
        except ValueError:
            return False
        if expires_at <= datetime.now(timezone.utc):
            return False
        connection.execute(
            "UPDATE approval_records SET consumed_at=? WHERE token_hash=? AND job_id=?",
            (now, token_hash, job_id),
        )
        connection.commit()
        return True


def resolve_approval(approval_token: str) -> Job | None:
    if not approval_token:
        return None
    token_hash = hashlib.sha256(approval_token.encode("utf-8")).hexdigest()
    with closing(_connect()) as connection:
        row = connection.execute(
            """
            SELECT j.id
            FROM approval_records a
            JOIN jobs j ON j.id=a.job_id
            WHERE a.token_hash=? AND a.consumed_at IS NULL
            """,
            (token_hash,),
        ).fetchone()
    return get_job(row[0]) if row else None


def save_checkpoint(
    job_id: str,
    *,
    stage: str,
    file_path: str | None = None,
    file_hash: str | None = None,
    batch_number: int | None = None,
    completed_chunks: int = 0,
    checkpoint_data: dict | None = None,
) -> None:
    checkpoint_id = uuid.uuid4().hex
    with closing(_connect()) as connection:
        connection.execute(
            """
            INSERT INTO job_checkpoints
            (id, job_id, stage, file_path, file_hash, batch_number,
             completed_chunks, checkpoint_data)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                checkpoint_id,
                job_id,
                stage,
                file_path,
                file_hash,
                batch_number,
                completed_chunks,
                json.dumps(checkpoint_data or {}, sort_keys=True),
            ),
        )
        connection.commit()


def get_checkpoints(job_id: str) -> list[dict]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT stage, file_path, file_hash, batch_number,
                   completed_chunks, checkpoint_data, created_at
            FROM job_checkpoints
            WHERE job_id=? ORDER BY created_at, rowid
            """,
            (job_id,),
        ).fetchall()
    return [
        {
            "stage": row[0],
            "file_path": row[1],
            "file_hash": row[2],
            "batch_number": row[3],
            "completed_chunks": row[4],
            "data": json.loads(row[5]),
            "created_at": row[6],
        }
        for row in rows
    ]
