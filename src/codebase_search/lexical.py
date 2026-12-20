import os
import sqlite3


def _db_path(index_dir: str) -> str:
    lexical_dir = os.path.join(index_dir, "..", "lexical")
    lexical_dir = os.path.abspath(lexical_dir)
    os.makedirs(lexical_dir, exist_ok=True)
    return os.path.join(lexical_dir, "search.db")


def upsert_file(index_dir: str, relative_path: str, chunks) -> None:
    with sqlite3.connect(_db_path(index_dir)) as connection:
        connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks "
            "USING fts5(chunk_id UNINDEXED, file UNINDEXED, name, kind, "
            "start_line UNINDEXED, end_line UNINDEXED, content)"
        )
        connection.execute("DELETE FROM chunks WHERE file=?", (relative_path,))
        connection.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    chunk.chunk_id,
                    chunk.file,
                    chunk.name,
                    chunk.kind,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.text,
                )
                for chunk in chunks
            ],
        )


def delete_file(index_dir: str, relative_path: str) -> None:
    with sqlite3.connect(_db_path(index_dir)) as connection:
        connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks "
            "USING fts5(chunk_id UNINDEXED, file UNINDEXED, name, kind, "
            "start_line UNINDEXED, end_line UNINDEXED, content)"
        )
        connection.execute("DELETE FROM chunks WHERE file=?", (relative_path,))


def search(index_dir: str, query: str, limit: int, project_root: str | None = None) -> list[dict]:
    path = _db_path(index_dir)
    if not os.path.isfile(path):
        return []
    safe_query = " ".join(query.split())
    if not safe_query:
        return []
    with sqlite3.connect(path) as connection:
        try:
            rows = connection.execute(
                """
                SELECT chunk_id, file, name, kind, start_line, end_line, content
                FROM chunks
                WHERE chunks MATCH ?
                LIMIT ?
                """,
                (safe_query, limit),
            ).fetchall()
        except sqlite3.DatabaseError:
            return []
    matches = []
    for row in rows:
        if project_root:
            full_path = os.path.realpath(os.path.join(project_root, row[1]))
            if (
                os.path.commonpath([os.path.realpath(project_root), full_path])
                != os.path.realpath(project_root)
                or not os.path.isfile(full_path)
            ):
                continue
        matches.append({
            "chunk_id": row[0],
            "file": row[1],
            "name": row[2],
            "kind": row[3],
            "start_line": row[4],
            "end_line": row[5],
            "snippet": row[6][:500],
            "lexical_score": 1.0,
        })
    return matches
