"""Embedding calls and Chroma collection access — shared by
indexer.py (writes) and server.py (reads)."""

import sys
import time
import json
import os
import uuid
import os

import requests
import chromadb

from .config import (
    CHROMA_COLLECTION_NAME, EMBEDDING_CONNECT_TIMEOUT_SECONDS,
    EMBEDDING_MODEL, EMBEDDING_READ_TIMEOUT_SECONDS, EMBEDDING_RETRIES,
    LLM_BASE_URL, SEMANTIC_MIN_RELEVANCE, get_index_dir,
)


def embed(text: str) -> list[float]:
    """Call the configured OpenAI-compatible embeddings endpoint."""
    for attempt in range(EMBEDDING_RETRIES + 1):
        try:
            response = requests.post(
                f"{LLM_BASE_URL}/embeddings",
                json={"model": EMBEDDING_MODEL, "input": text},
                timeout=(
                    EMBEDDING_CONNECT_TIMEOUT_SECONDS,
                    EMBEDDING_READ_TIMEOUT_SECONDS,
                ),
            )
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
        except requests.exceptions.Timeout as exc:
            if attempt < EMBEDDING_RETRIES:
                print(
                    f"Embedding request timed out; retrying "
                    f"({attempt + 1}/{EMBEDDING_RETRIES})...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(min(2**attempt, 5))
                continue
            raise TimeoutError(
                "The configured embedding service did not respond within "
                f"{EMBEDDING_READ_TIMEOUT_SECONDS} seconds after "
                f"{EMBEDDING_RETRIES + 1} attempts. Check that the service is "
                "reachable and the embedding model is loaded."
            ) from exc
    raise RuntimeError("No embedding attempt was made; check EMBEDDING_RETRIES.")


def active_collection_name(index_dir: str) -> str:
    pointer = os.path.join(index_dir, "active_collection.json")
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8") as f:
                name = json.load(f).get("name")
            if isinstance(name, str) and name:
                return name
        except (OSError, json.JSONDecodeError):
            pass
    return CHROMA_COLLECTION_NAME


def get_collection(
    project_root: str | None = None,
    index_dir: str | None = None,
    collection_name: str | None = None,
):
    effective_index_dir = index_dir or get_index_dir(project_root)
    client = chromadb.PersistentClient(path=effective_index_dir)
    name = collection_name or active_collection_name(effective_index_dir)
    return client.get_or_create_collection(name)


def create_staging_collection(project_root: str, index_dir: str):
    client = chromadb.PersistentClient(path=index_dir)
    active_name = active_collection_name(index_dir)
    active = client.get_or_create_collection(active_name)
    staged_name = f"{CHROMA_COLLECTION_NAME}-staged-{uuid.uuid4().hex}"
    staged = client.create_collection(staged_name)

    existing = active.get(include=["embeddings", "documents", "metadatas"])
    if existing["ids"]:
        staged.add(
            ids=existing["ids"],
            embeddings=existing["embeddings"],
            documents=existing["documents"],
            metadatas=existing["metadatas"],
        )
    return client, active_name, staged_name, staged


def publish_collection(index_dir: str, staged_name: str, active_name: str) -> None:
    os.makedirs(index_dir, exist_ok=True)
    pointer = os.path.join(index_dir, "active_collection.json")
    temporary = f"{pointer}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump({"name": staged_name, "previous": active_name}, f)
    os.replace(temporary, pointer)


def begin_publication(
    index_dir: str,
    staged_name: str,
    active_name: str,
    new_manifest: dict[str, str],
) -> None:
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, "publication.json")
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump({
            "state": "publishing",
            "staged": staged_name,
            "previous": active_name,
            "new_manifest": new_manifest,
        }, f, sort_keys=True)
    os.replace(temporary, path)


def complete_publication(index_dir: str) -> None:
    path = os.path.join(index_dir, "publication.json")
    if os.path.isfile(path):
        os.unlink(path)


def reconcile_publication(index_dir: str) -> dict:
    path = os.path.join(index_dir, "publication.json")
    if not os.path.isfile(path):
        return {"status": "ok", "reconciled": False}
    try:
        with open(path, "r", encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"status": "error", "code": "INVALID_PUBLICATION_RECORD"}

    manifest_path = os.path.join(index_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            manifest = {}

    expected = record.get("new_manifest")
    if manifest == expected:
        complete_publication(index_dir)
        return {"status": "ok", "reconciled": True, "action": "committed"}

    publish_collection(index_dir, record["previous"], record["previous"])
    complete_publication(index_dir)
    return {"status": "ok", "reconciled": True, "action": "rolled_back"}


def audit_index(index_dir: str) -> dict:
    manifest_path = os.path.join(index_dir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            return {"status": "error", "code": "INVALID_MANIFEST"}

    collection = get_collection(index_dir=index_dir)
    records = collection.get(include=["metadatas"])
    ids = records["ids"]
    metadata = records["metadatas"] or []

    duplicate_ids = sorted({
        chunk_id for chunk_id in ids
        if ids.count(chunk_id) > 1
    })
    chunk_files = sorted({
        item.get("file")
        for item in metadata
        if item and item.get("file")
    })
    manifest_files = sorted(manifest)
    missing_files = sorted(set(manifest_files) - set(chunk_files))
    stale_files = sorted(set(chunk_files) - set(manifest_files))

    return {
        "status": "ok",
        "manifest_files": len(manifest_files),
        "vector_chunks": len(ids),
        "duplicate_chunk_ids": duplicate_ids,
        "missing_manifest_files": missing_files,
        "stale_vector_files": stale_files,
        "consistent": not duplicate_ids and not missing_files and not stale_files,
    }


def query_index(
    query: str,
    top_k: int,
    project_root: str | None = None,
    index_dir: str | None = None,
) -> list[dict]:
    collection = get_collection(project_root, index_dir)
    if collection.count() == 0:
        return []

    query_vector = embed(query)
    results = collection.query(query_embeddings=[query_vector], n_results=top_k)

    # A real query always populates these; assert narrows the type for Pylance
    # (chromadb's stubs mark them Optional since query() is also used for
    # get()-style calls that can omit them).
    assert results["metadatas"] is not None
    assert results["documents"] is not None
    assert results["distances"] is not None

    matches = []
    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        relevance_score = round(1 - results["distances"][0][i], 4)
        if relevance_score < SEMANTIC_MIN_RELEVANCE:
            continue
        if project_root:
            full_path = os.path.realpath(os.path.join(project_root, metadata["file"]))
            if (
                os.path.commonpath([os.path.realpath(project_root), full_path])
                != os.path.realpath(project_root)
                or not os.path.isfile(full_path)
            ):
                continue
        matches.append({
            "file": metadata["file"],
            "name": metadata["name"],
            "kind": metadata["kind"],
            "start_line": metadata["start_line"],
            "end_line": metadata["end_line"],
            "snippet": results["documents"][0][i],
            # Chroma returns distance (lower = closer); flip to an intuitive score.
            "relevance_score": relevance_score,
        })
    return matches