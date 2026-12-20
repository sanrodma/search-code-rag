"""Incrementally index changed codebase files in a local Chroma collection."""

import argparse
import fnmatch
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Sequence, TextIO

from codebase_search.chunker import Chunk, chunk_file
from codebase_search.config import (
    CHROMA_COLLECTION_NAME,
    CODE_EXTENSIONS,
    DEFAULT_IGNORE_DIRS,
    EMBEDDING_MODEL,
    INDEX_DIR_NAME,
    MANIFEST_FILENAME,
    TIMING_FILENAME,
    get_index_dir,
    get_project_root,
)
from codebase_search.search import (
    begin_publication,
    complete_publication,
    create_staging_collection,
    embed,
    get_collection,
    publish_collection,
    reconcile_publication,
)
from codebase_search.lexical import delete_file, upsert_file


@dataclass
class IndexPlan:
    repo_root: str
    index_dir: str
    new_manifest: dict[str, str]
    changed_files: list[str]
    deleted_files: list[str]
    chunks_by_file: dict[str, list[Chunk]]

    @property
    def total_chunks(self) -> int:
        return sum(len(chunks) for chunks in self.chunks_by_file.values())


@dataclass(frozen=True)
class TimingHistory:
    chunk_count: int
    elapsed_seconds: float

    @property
    def seconds_per_chunk(self) -> float:
        return self.elapsed_seconds / self.chunk_count


@dataclass(frozen=True)
class EmbeddingProbe:
    chunk_id: str
    embedding: list[float]
    elapsed_seconds: float


def load_ignore_patterns(repo_root: str) -> list[str]:
    """Read .clineignore, or .gitignore as a fallback, for extra glob patterns."""
    for filename in (".clineignore", ".gitignore"):
        path = os.path.join(repo_root, filename)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return [
                    line.strip()
                    for line in f
                    if line.strip() and not line.startswith("#")
                ]
    return []


def is_ignored(relative_path: str, patterns: list[str]) -> bool:
    normalized_path = relative_path.replace("\\", "/")
    parts = normalized_path.split("/")
    if any(part in DEFAULT_IGNORE_DIRS for part in parts):
        return True
    return any(fnmatch.fnmatch(normalized_path, pattern) for pattern in patterns)


def file_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def walk_codebase(repo_root: str) -> dict[str, str]:
    """Return file content keyed by path relative to the repository root."""
    patterns = load_ignore_patterns(repo_root)
    files = {}
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(
            dirname for dirname in dirnames if dirname not in DEFAULT_IGNORE_DIRS
        )
        for filename in sorted(filenames):
            if os.path.splitext(filename)[1] not in CODE_EXTENSIONS:
                continue
            full_path = os.path.join(dirpath, filename)
            relative_path = os.path.relpath(full_path, repo_root)
            if is_ignored(relative_path, patterns):
                continue
            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    files[relative_path] = f.read()
            except (UnicodeDecodeError, OSError):
                continue
    return files


def load_manifest(index_dir: str) -> dict[str, str]:
    manifest_path = os.path.join(index_dir, MANIFEST_FILENAME)
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict[str, str], index_dir: str) -> None:
    os.makedirs(index_dir, exist_ok=True)
    manifest_path = os.path.join(index_dir, MANIFEST_FILENAME)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_timing_history(index_dir: str) -> TimingHistory | None:
    history_path = os.path.join(index_dir, TIMING_FILENAME)
    if not os.path.exists(history_path):
        return None

    with open(history_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid indexing timing history: {history_path}")
    if data.get("model") != EMBEDDING_MODEL:
        return None

    chunk_count = data.get("chunk_count")
    elapsed_seconds = data.get("elapsed_seconds")
    if (
        not isinstance(chunk_count, int)
        or isinstance(chunk_count, bool)
        or chunk_count <= 0
        or not isinstance(elapsed_seconds, (int, float))
        or isinstance(elapsed_seconds, bool)
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds <= 0
    ):
        raise ValueError(f"Invalid indexing timing history: {history_path}")
    return TimingHistory(chunk_count, float(elapsed_seconds))


def save_timing_history(
    index_dir: str,
    previous: TimingHistory | None,
    chunk_count: int,
    elapsed_seconds: float,
) -> None:
    if chunk_count <= 0:
        return

    total_chunks = chunk_count + (previous.chunk_count if previous else 0)
    total_seconds = elapsed_seconds + (previous.elapsed_seconds if previous else 0)
    os.makedirs(index_dir, exist_ok=True)
    history_path = os.path.join(index_dir, TIMING_FILENAME)
    temporary_path = f"{history_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": EMBEDDING_MODEL,
            "chunk_count": total_chunks,
            "elapsed_seconds": total_seconds,
        }, f, indent=2)
    os.replace(temporary_path, history_path)


def prepare_index(repo_root: str, index_dir: str | None = None) -> IndexPlan:
    repo_root = os.path.abspath(repo_root)
    index_dir = index_dir or get_index_dir(repo_root)
    old_manifest = load_manifest(index_dir)
    current_files = walk_codebase(repo_root)
    new_manifest: dict[str, str] = {}
    changed_files = []

    for relative_path, content in sorted(current_files.items()):
        digest = file_hash(content)
        new_manifest[relative_path] = digest
        if old_manifest.get(relative_path) != digest:
            changed_files.append(relative_path)

    deleted_files = sorted(set(old_manifest) - set(current_files))
    chunks_by_file = {
        relative_path: chunk_file(relative_path, current_files[relative_path])
        for relative_path in changed_files
    }
    return IndexPlan(
        repo_root=repo_root,
        index_dir=index_dir,
        new_manifest=new_manifest,
        changed_files=changed_files,
        deleted_files=deleted_files,
        chunks_by_file=chunks_by_file,
    )


def measure_embedding_probe(plan: IndexPlan) -> EmbeddingProbe | None:
    first_chunk = next(
        (
            chunk
            for relative_path in plan.changed_files
            for chunk in plan.chunks_by_file[relative_path]
        ),
        None,
    )
    if first_chunk is None:
        return None

    started = time.perf_counter()
    try:
        vector = embed(first_chunk.text)
    except TimeoutError as exc:
        raise TimeoutError(
            f"ETA calibration failed for {first_chunk.file}, "
            f"{first_chunk.name} (lines {first_chunk.start_line}-"
            f"{first_chunk.end_line}): {exc}"
        ) from exc
    return EmbeddingProbe(
        chunk_id=first_chunk.chunk_id,
        embedding=vector,
        elapsed_seconds=max(time.perf_counter() - started, 0.001),
    )


def format_duration(seconds: float) -> str:
    if seconds < 1:
        return "under 1 second"
    total_seconds = math.ceil(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_left = divmod(remainder, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if seconds_left or not parts:
        parts.append(f"{seconds_left}s")
    return " ".join(parts)


class ProgressBar:
    def __init__(
        self,
        total: int,
        initial_seconds_per_chunk: float,
        precomputed_chunks: int = 0,
        stream: TextIO = sys.stderr,
    ) -> None:
        self.total = total
        self.initial_seconds_per_chunk = initial_seconds_per_chunk
        self.precomputed_chunks = precomputed_chunks
        self.stream = stream
        self.is_terminal = stream.isatty()
        self.report_interval = max(1, math.ceil(total / 40))
        self.last_reported: int | None = None
        self.displayed = False

    def update(self, completed: int, elapsed_seconds: float) -> None:
        if (
            not self.is_terminal
            and self.last_reported is not None
            and completed < self.total
            and completed - self.last_reported < self.report_interval
        ):
            return

        measured_chunks = max(completed - self.precomputed_chunks, 0)
        if measured_chunks and elapsed_seconds > 0:
            seconds_per_chunk = elapsed_seconds / measured_chunks
        else:
            seconds_per_chunk = self.initial_seconds_per_chunk
        remaining = max(self.total - completed, 0) * seconds_per_chunk

        width = 24
        filled = round(width * completed / self.total)
        bar = "=" * filled + "-" * (width - filled)
        percent = round(100 * completed / self.total)
        line = (
            f"[{bar}] {percent:3d}% ({completed}/{self.total} chunks) "
            f"ETA {format_duration(remaining)}"
        )
        if self.is_terminal:
            self.stream.write(f"\r{line}")
        else:
            self.stream.write(f"{line}\n")
        self.stream.flush()
        self.last_reported = completed
        self.displayed = True

    def close(self) -> None:
        if self.is_terminal and self.displayed:
            self.stream.write("\n")
            self.stream.flush()


def build_index(
    repo_root: str,
    plan: IndexPlan | None = None,
    probe: EmbeddingProbe | None = None,
    show_progress: bool = False,
    index_dir: str | None = None,
) -> None:
    plan = plan or prepare_index(repo_root, index_dir)
    if plan.index_dir:
        reconcile_publication(plan.index_dir)
    if not plan.changed_files and not plan.deleted_files:
        print("No changes since last index — nothing to do.")
        return

    timing_history = load_timing_history(plan.index_dir)
    initial_rate = (
        timing_history.seconds_per_chunk
        if timing_history
        else probe.elapsed_seconds if probe else 1.0
    )
    progress = (
        ProgressBar(
            plan.total_chunks,
            initial_rate,
            precomputed_chunks=1 if probe else 0,
        )
        if show_progress and plan.total_chunks
        else None
    )
    started = time.perf_counter()
    completed_chunks = 0
    staged_client = None
    staged_name = None
    active_name = None
    try:
        effective_index_dir = index_dir or plan.index_dir
        if index_dir:
            staged_client, active_name, staged_name, collection = create_staging_collection(
                plan.repo_root,
                effective_index_dir,
            )
        else:
            collection = get_collection(plan.repo_root)
        if progress:
            progress.update(0, 0)

        for relative_path in plan.changed_files:
            chunks = plan.chunks_by_file[relative_path]
            embeddings: list[Sequence[float]] = []
            for chunk in chunks:
                if probe and chunk.chunk_id == probe.chunk_id:
                    vector = probe.embedding
                else:
                    try:
                        vector = embed(chunk.text)
                    except TimeoutError as exc:
                        raise TimeoutError(
                            f"Indexing stopped at {chunk.file}, {chunk.name} "
                            f"(lines {chunk.start_line}-{chunk.end_line}): {exc}"
                        ) from exc
                embeddings.append(vector)
                completed_chunks += 1
                if progress:
                    progress.update(completed_chunks, time.perf_counter() - started)

            collection.delete(where={"file": relative_path})
            if chunks:
                collection.add(
                    ids=[chunk.chunk_id for chunk in chunks],
                    embeddings=embeddings,  # type: ignore[arg-type]
                    documents=[chunk.text for chunk in chunks],
                    metadatas=[{
                        "file": chunk.file,
                        "name": chunk.name,
                        "kind": chunk.kind,
                        "start_line": chunk.start_line,
                        "end_line": chunk.end_line,
                    } for chunk in chunks],
                )
                effective_index_dir = index_dir or get_index_dir(plan.repo_root)
                if not index_dir and os.path.basename(effective_index_dir) != INDEX_DIR_NAME:
                    upsert_file(effective_index_dir, relative_path, chunks)

        for relative_path in plan.deleted_files:
            collection.delete(where={"file": relative_path})
            effective_index_dir = index_dir or get_index_dir(plan.repo_root)
            if not index_dir and os.path.basename(effective_index_dir) != INDEX_DIR_NAME:
                delete_file(effective_index_dir, relative_path)

        elapsed_seconds = time.perf_counter() - started
        if probe:
            elapsed_seconds += probe.elapsed_seconds
        if staged_name and active_name:
            begin_publication(
                effective_index_dir,
                staged_name,
                active_name,
                plan.new_manifest,
            )
            publish_collection(effective_index_dir, staged_name, active_name)
            for relative_path in plan.changed_files:
                upsert_file(
                    effective_index_dir,
                    relative_path,
                    plan.chunks_by_file[relative_path],
                )
            for relative_path in plan.deleted_files:
                delete_file(effective_index_dir, relative_path)
            if active_name != CHROMA_COLLECTION_NAME:
                try:
                    staged_client.delete_collection(active_name)
                except Exception:
                    pass
        save_manifest(plan.new_manifest, plan.index_dir)
        complete_publication(plan.index_dir)
        save_timing_history(
            plan.index_dir,
            timing_history,
            plan.total_chunks,
            elapsed_seconds,
        )
    finally:
        if progress:
            progress.close()

    print(
        f"Indexed {len(plan.changed_files)} changed file(s) "
        f"({plan.total_chunks} chunks), removed {len(plan.deleted_files)} "
        "deleted file(s)."
    )


def report_estimate(
    plan: IndexPlan,
    history: TimingHistory | None,
    probe: EmbeddingProbe | None,
) -> None:
    print(
        f"Plan: {len(plan.changed_files)} changed file(s), "
        f"{plan.total_chunks} chunk(s) to embed, "
        f"{len(plan.deleted_files)} deleted file(s)."
    )
    if plan.total_chunks == 0:
        print("Estimated indexing time: under 1 second (no embeddings required).")
    elif history:
        estimate = plan.total_chunks * history.seconds_per_chunk
        print(
            f"Estimated indexing time: about {format_duration(estimate)} "
            f"(based on {history.chunk_count} prior chunk(s))."
        )
    elif probe:
        print(
            f"Calibration took {format_duration(probe.elapsed_seconds)}; "
            "that result will be reused."
        )
        estimate = max(plan.total_chunks - 1, 0) * probe.elapsed_seconds
        print(
            f"Estimated remaining indexing time after confirmation: about "
            f"{format_duration(estimate)} (based on one measured chunk; "
            "storage overhead may add time)."
        )
    else:
        print(
            "No timing history is available, so no reliable ETA can be "
            "calculated without a calibration request."
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        help="Root of the repo to index (defaults to CODEBASE_SEARCH_PROJECT_ROOT)",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip the confirmation prompt and proceed with indexing",
    )
    args = parser.parse_args(argv)

    repo_root = os.path.abspath(
        args.path if args.path is not None else get_project_root()
    )
    if not os.path.isdir(repo_root):
        print(f"Not a directory: {repo_root}", file=sys.stderr)
        return 1

    plan = prepare_index(repo_root)
    if not plan.changed_files and not plan.deleted_files:
        print("No changes since last index — nothing to do.")
        return 0

    history = load_timing_history(plan.index_dir)
    interactive = sys.stdin.isatty()
    probe = None
    if plan.total_chunks and history is None and (interactive or args.yes):
        print(
            "Calibrating the ETA with one local embedding request; "
            "the result will be reused if indexing proceeds."
        )
        try:
            probe = measure_embedding_probe(plan)
        except TimeoutError as exc:
            print(str(exc), file=sys.stderr)
            print("No index data was changed.", file=sys.stderr)
            return 1

    report_estimate(plan, history, probe)
    if not args.yes:
        if not interactive:
            print(
                "No interactive terminal is available; indexing was not "
                "started. Re-run with --yes to authorize it.",
                file=sys.stderr,
            )
            return 2
        answer = input("Continue with indexing? [y/N]: ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Indexing cancelled; no index data was changed.")
            return 0
    else:
        print("Proceeding because --yes was supplied.")

    try:
        build_index(repo_root, plan, probe, show_progress=True)
    except TimeoutError as exc:
        print(str(exc), file=sys.stderr)
        print(
            "The manifest was not updated; rerun indexing to retry any "
            "partially completed files.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())