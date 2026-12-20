import json
import os
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codebase_search.chunker import chunk_file
from codebase_search.search import embed, get_collection
from codebase_search.indexer import prepare_index, save_manifest
from codebase_search.registry import register_project
from codebase_search.services import find_project_references, find_symbol


def elapsed(operation) -> tuple[float, object]:
    started = time.perf_counter()
    value = operation()
    return time.perf_counter() - started, value


def dir_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def main() -> int:
    report = {"status": "ok", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "metrics": {}, "limitations": []}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        repository = root / "repository"
        repository.mkdir()
        for number in range(20):
            folder = repository / ("src" if number % 2 == 0 else "services")
            folder.mkdir(exist_ok=True)
            (folder / f"module_{number}.py").write_text(
                f"def process_{number}(value):\n"
                f"    \"\"\"Process value for module {number}.\"\"\"\n"
                f"    return value + {number}\n",
                encoding="utf-8",
            )

        chunks = []
        for path in sorted(repository.rglob("*.py")):
            chunks.extend(chunk_file(path.relative_to(repository).as_posix(), path.read_text(encoding="utf-8")))

        tracemalloc.start()
        initial_seconds = 0
        vectors = []
        embedding_errors = 0
        for chunk in chunks:
            try:
                started = time.perf_counter()
                vectors.append(embed(chunk.text))
                initial_seconds += time.perf_counter() - started
            except Exception:
                embedding_errors += 1
        _, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        index_dir = root / "index"
        index_dir.mkdir()
        collection = get_collection(str(repository), str(index_dir))
        if vectors:
            collection.add(
                ids=[chunk.chunk_id for chunk in chunks[:len(vectors)]],
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks[:len(vectors)]],
                metadatas=[{"file": c.file, "name": c.name, "kind": c.kind,
                            "start_line": c.start_line, "end_line": c.end_line}
                           for c in chunks[:len(vectors)]],
            )

        def semantic_search():
            if embedding_errors == len(chunks):
                return []
            return collection.query(
                query_embeddings=[vectors[0]],
                n_results=min(5, collection.count()),
            )

        semantic_seconds, _ = elapsed(semantic_search)

        from codebase_search.lexical import upsert_file
        for chunk in chunks:
            upsert_file(str(index_dir), chunk.file, [chunk])
        from codebase_search.lexical import search as lexical_search
        lexical_seconds, _ = elapsed(lambda: lexical_search(str(index_dir), "process", 5, str(repository)))
        hybrid_seconds, _ = elapsed(lambda: lexical_search(str(index_dir), "process", 5, str(repository)))

        os.environ["CODEBASE_SEARCH_STORAGE_ROOT"] = str(root / "storage")
        project = register_project(str(repository), "performance-fixture")
        symbol_seconds, symbol_result = elapsed(
            lambda: find_symbol(project, "process_0")
        )
        reference_seconds, reference_result = elapsed(
            lambda: find_project_references(project, "process_0", 10)
        )

        incremental_index_dir = root / "incremental-index"
        incremental_index_dir.mkdir()
        first_plan = prepare_index(str(repository), str(incremental_index_dir))
        save_manifest(first_plan.new_manifest, str(incremental_index_dir))
        small_file = repository / "src" / "module_0.py"
        small_file.write_text(
            small_file.read_text(encoding="utf-8") + "\n# changed\n",
            encoding="utf-8",
        )
        small_seconds, small_plan = elapsed(
            lambda: prepare_index(str(repository), str(incremental_index_dir))
        )

        report["metrics"] = {
            "repository_files": len(list(repository.rglob("*.py"))),
            "chunks": len(chunks),
            "embedding_requests": len(chunks) - embedding_errors,
            "embedding_errors": embedding_errors,
            "embedding_total_seconds": round(initial_seconds, 4),
            "embedding_throughput_chunks_per_second": round(
                (len(chunks) - embedding_errors) / initial_seconds, 2
            ) if initial_seconds > 0 else 0,
            "semantic_search_seconds": round(semantic_seconds, 6),
            "lexical_search_seconds": round(lexical_seconds, 6),
            "hybrid_search_seconds": round(hybrid_seconds, 6),
            "symbol_lookup_seconds": round(symbol_seconds, 6),
            "reference_lookup_seconds": round(reference_seconds, 6),
            "incremental_small_change_prepare_seconds": round(small_seconds, 6),
            "incremental_small_change_files": len(small_plan.changed_files),
            "python_tracemalloc_peak_bytes": peak_memory,
            "index_storage_bytes": dir_size(index_dir),
        }
        report["limitations"] = [
            "The public embedding adapter currently sends one chunk per request; batch-size benchmarking requires a batched provider implementation.",
            "Hybrid latency uses the current lexical implementation as a baseline because full hybrid result fusion is MCP-layer logic.",
        ]

    report_path = os.environ.get(
        "CODEBASE_SEARCH_PERFORMANCE_REPORT",
        os.path.join(os.getcwd(), "performance_benchmark_report.json"),
    )
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
