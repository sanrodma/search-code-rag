import hashlib
import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass

from .config import EMBEDDING_MODEL, get_storage_root


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    root: str
    aliases: tuple[str, ...]
    status: str = "unknown"


def _db_path() -> str:
    path = os.path.join(get_storage_root(), "registry", "indexes.db")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_db_path())
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            root TEXT NOT NULL UNIQUE,
            aliases TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'unknown',
            embedding_model TEXT NOT NULL DEFAULT '',
            last_sync TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    return connection


def project_id(root: str) -> str:
    return hashlib.sha256(os.path.normcase(os.path.abspath(root)).encode("utf-8")).hexdigest()[:16]


def register_project(root: str, name: str | None = None, aliases: list[str] | None = None) -> Project:
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise ValueError(f"Repository root does not exist: {root}")
    resolved_name = name or os.path.basename(root.rstrip("\\/"))
    pid = project_id(root)
    alias_values = tuple(dict.fromkeys([resolved_name, *(aliases or [])]))
    with closing(_connect()) as connection:
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, root TEXT NOT NULL UNIQUE, aliases TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'unknown', embedding_model TEXT NOT NULL DEFAULT '', last_sync TEXT, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        connection.execute(
            """
            INSERT INTO projects (id, name, root, aliases, embedding_model)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(root) DO UPDATE SET
                name=excluded.name,
                aliases=excluded.aliases,
                embedding_model=excluded.embedding_model,
                updated_at=CURRENT_TIMESTAMP
            """,
            (pid, resolved_name, root, json.dumps(list(alias_values)), EMBEDDING_MODEL),
        )
        row = connection.execute(
            "SELECT id, name, root, aliases, status FROM projects WHERE root=?",
            (root,),
        ).fetchone()
        connection.commit()
    return Project(row[0], row[1], row[2], tuple(json.loads(row[3])), row[4])


def list_projects() -> list[Project]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT id, name, root, aliases, status FROM projects ORDER BY name"
        ).fetchall()
    return [Project(r[0], r[1], r[2], tuple(json.loads(r[3])), r[4]) for r in rows]


def resolve_project(project: str) -> Project | None:
    exact = os.path.abspath(project) if os.path.isdir(project) else project.strip().lower()
    matches = []
    for item in list_projects():
        if exact == item.root or exact == item.id or exact == item.name.lower():
            matches.append(item)
        elif exact in {alias.lower() for alias in item.aliases}:
            matches.append(item)
    if len(matches) == 1:
        return matches[0]
    return None


def resolve_project_matches(project: str) -> list[Project]:
    needle = project.strip().lower()
    matches = []
    for item in list_projects():
        names = [item.name.lower(), *(alias.lower() for alias in item.aliases)]
        if needle in names or needle in item.id:
            matches.append(item)
    return matches


def set_project_status(root: str, status: str) -> None:
    with closing(_connect()) as connection:
        connection.execute(
            "UPDATE projects SET status=?, updated_at=CURRENT_TIMESTAMP WHERE root=?",
            (status, os.path.abspath(root)),
        )
        connection.commit()
