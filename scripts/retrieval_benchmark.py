import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codebase_search.chunker import chunk_file
from codebase_search.lexical import delete_file, search as lexical_search, upsert_file
from codebase_search.search import embed, get_collection, query_index


QUERIES = [
    {"id": "exact-symbol", "query": "recommend_movies", "strategy": "all",
     "relevant": [("src/recommender.py", "recommend_movies")]},
    {"id": "semantic", "query": "how does the application recommend movies",
     "strategy": "all", "relevant": [("src/recommender.py", "recommend_movies")]},
    {"id": "reference", "query": "recommend_movies usage",
     "strategy": "all", "relevant": [("src/api.py", "recommend_movies")]},
    {"id": "documentation", "query": "authentication configuration",
     "strategy": "all", "relevant": [("docs/authentication.md", "block 0")]},
    {"id": "multi-file", "query": "database repository movie data",
     "strategy": "all", "relevant": [
         ("src/database.py", "MovieRepository"),
         ("src/recommender.py", "recommend_movies"),
     ]},
    {"id": "cross-project", "query": "billing invoice implementation",
     "strategy": "all", "relevant": [("src/billing.py", "create_invoice")]},
    {"id": "negative", "query": "quantum cryptographic compiler",
     "strategy": "all", "relevant": []},
    {"id": "stale", "query": "legacy parser removed",
     "strategy": "all", "relevant": []},
]


def deterministic_embedding(text: str) -> list[float]:
    digest = hashlib.sha256(text.lower().encode("utf-8")).digest()
    values = [((digest[i % len(digest)] + i) % 255) / 255 for i in range(128)]
    norm = math.sqrt(sum(value * value for value in values)) or 1
    return [value / norm for value in values]


def write_fixture(root: Path) -> dict[str, str]:
    files = {
        "src/recommender.py": (
            "class MovieRecommender:\n"
            "    def recommend_movies(self, limit=5):\n"
            "        \"\"\"Recommend movies from the local catalog.\"\"\"\n"
            "        return []\n"
        ),
        "src/api.py": (
            "from src.recommender import recommend_movies\n\n"
            "def show_recommendations():\n"
            "    return recommend_movies(limit=10)\n"
        ),
        "src/database.py": (
            "class MovieRepository:\n"
            "    def load_movies(self):\n"
            "        return []\n"
        ),
        "docs/authentication.md": (
            "# Authentication\n"
            "Configure authentication using API tokens and environment variables.\n"
        ),
        "src/legacy.py": (
            "def legacy_parser_removed():\n"
            "    \"\"\"Legacy parser implementation.\"\"\"\n"
            "    return None\n"
        ),
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return files


def write_cross_project(root: Path) -> dict[str, str]:
    files = {
        "src/billing.py": (
            "def create_invoice(customer_id, items):\n"
            "    \"\"\"Create a customer invoice.\"\"\"\n"
            "    return {\"customer_id\": customer_id, \"items\": items}\n"
        ),
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return files


def index_project(root: Path, index_dir: Path) -> tuple[dict[str, list], str]:
    collection = get_collection(str(root), str(index_dir))
    chunks_by_file = {}
    vectors = []
    mode = "configured_embedding"
    for relative, content in sorted(write_fixture(root).items()):
        chunks = chunk_file(relative, content)
        chunks_by_file[relative] = chunks
        for chunk in chunks:
            try:
                vector = embed(chunk.text)
            except Exception:
                if mode == "configured_embedding":
                    mode = "deterministic_fallback"
                vector = deterministic_embedding(chunk.text)
            vectors.append((chunk, vector))
            upsert_file(str(index_dir), relative, [chunk])
    if vectors:
        collection.add(
            ids=[chunk.chunk_id for chunk, _ in vectors],
            embeddings=[vector for _, vector in vectors],
            documents=[chunk.text for chunk, _ in vectors],
            metadatas=[{
                "file": chunk.file,
                "name": chunk.name,
                "kind": chunk.kind,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
            } for chunk, _ in vectors],
        )
    return chunks_by_file, mode


def is_relevant(item: dict, relevant: list[tuple[str, str]]) -> bool:
    file = item.get("file", "").replace("\\", "/")
    name = item.get("name", "")
    return any(file == expected_file and (not expected_name or name == expected_name)
               for expected_file, expected_name in relevant)


def evaluate(query: dict, matches: list[dict]) -> dict:
    relevant = query["relevant"]
    ranks = []
    for rank, match in enumerate(matches[:10], 1):
        if is_relevant(match, relevant):
            ranks.append(rank)
    reciprocal_rank = 1 / ranks[0] if ranks else 0
    top5 = matches[:5]
    precision5 = sum(is_relevant(match, relevant) for match in top5) / 5
    found = sum(is_relevant(match, relevant) for match in matches[:10])
    recall10 = found / len(relevant) if relevant else (1 if not matches else 0)
    recall5 = sum(is_relevant(match, relevant) for match in matches[:5]) / len(relevant) if relevant else (1 if not top5 else 0)
    stale = sum(
        1
        for match in matches
        if match.get("file")
        and match.get("project_root")
        and not Path(match["project_root"]).joinpath(match["file"]).exists()
    )
    return {
        "reciprocal_rank": reciprocal_rank,
        "recall_at_5": recall5,
        "recall_at_10": recall10,
        "precision_at_5": precision5,
        "context_usefulness": precision5,
        "stale_result_count": stale,
    }


def hybrid_matches(
    semantic: list[dict],
    lexical: list[dict],
    limit: int = 10,
) -> list[dict]:
    combined = {f"{m.get('file')}:{m.get('name')}": dict(m) for m in semantic}
    for lexical_match in lexical:
        key = f"{lexical_match.get('file')}:{lexical_match.get('name')}"
        if key in combined:
            combined[key]["relevance_score"] = round(
                0.7 * combined[key].get("relevance_score", 0)
                + 0.3 * lexical_match.get("lexical_score", 0),
                4,
            )
        else:
            match = dict(lexical_match)
            match["relevance_score"] = round(0.3 * match.pop("lexical_score", 0), 4)
            combined[key] = match
    return sorted(
        combined.values(),
        key=lambda item: item.get("relevance_score", 0),
        reverse=True,
    )[:limit]


def main() -> int:
    report = {"status": "ok", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "strategies": {}, "queries": []}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        project_root = Path(temp) / "project-a"
        project_root.mkdir()
        index_dir = Path(temp) / "indexes" / "project-a"
        index_dir.mkdir(parents=True)
        _, embedding_mode = index_project(project_root, index_dir)
        report["embedding_mode"] = embedding_mode

        stale_source = project_root / "src" / "legacy.py"
        if stale_source.exists():
            stale_source.unlink()
            delete_file(str(index_dir), "src/legacy.py")

        cross_root = Path(temp) / "project-b"
        cross_root.mkdir()
        cross_files = write_cross_project(cross_root)
        cross_index = Path(temp) / "indexes" / "project-b"
        cross_index.mkdir(parents=True)
        cross_collection = get_collection(str(cross_root), str(cross_index))
        cross_vectors = []
        for relative, content in cross_files.items():
            for chunk in chunk_file(relative, content):
                vector = embed(chunk.text) if embedding_mode == "configured_embedding" else deterministic_embedding(chunk.text)
                try:
                    vector = embed(chunk.text)
                except Exception:
                    vector = deterministic_embedding(chunk.text)
                upsert_file(str(cross_index), relative, [chunk])
                cross_vectors.append((chunk, vector))
        if cross_vectors:
            cross_collection.add(
                ids=[chunk.chunk_id for chunk, _ in cross_vectors],
                embeddings=[vector for _, vector in cross_vectors],
                documents=[chunk.text for chunk, _ in cross_vectors],
                metadatas=[{"file": c.file, "name": c.name, "kind": c.kind,
                            "start_line": c.start_line, "end_line": c.end_line}
                           for c, _ in cross_vectors],
            )

        strategy_results = {"semantic": [], "lexical": [], "hybrid": []}
        for query in QUERIES:
            semantic = []
            try:
                semantic = query_index(query["query"], 10, str(project_root), str(index_dir))
            except Exception:
                pass
            lexical = lexical_search(str(index_dir), query["query"], 10, str(project_root))
            if query["id"] == "cross-project":
                semantic = query_index(query["query"], 10, str(cross_root), str(cross_index))
            for match in semantic:
                match["project_root"] = str(cross_root if query["id"] == "cross-project" else project_root)
            hybrid = hybrid_matches(
                semantic,
                lexical if query["id"] != "cross-project"
                else lexical_search(str(cross_index), query["query"], 10, str(cross_root)),
            )

            query_report = {"id": query["id"], "query": query["query"], "strategies": {}}
            for strategy, matches in (
                ("semantic", semantic),
                ("lexical", lexical),
                ("hybrid", hybrid),
            ):
                metrics = evaluate(query, matches)
                strategy_results[strategy].append(metrics)
                query_report["strategies"][strategy] = metrics
                query_report["strategies"][strategy]["top_paths"] = [
                    item.get("file") for item in matches[:5]
                ]
            report["queries"].append(query_report)

        for strategy, evaluations in strategy_results.items():
            count = len(evaluations)
            report["strategies"][strategy] = {
                "recall_at_5": round(sum(v["recall_at_5"] for v in evaluations) / count, 4),
                "recall_at_10": round(sum(v["recall_at_10"] for v in evaluations) / count, 4),
                "precision_at_5": round(sum(v["precision_at_5"] for v in evaluations) / count, 4),
                "context_usefulness": round(sum(v["context_usefulness"] for v in evaluations) / count, 4),
                "mrr": round(sum(v["reciprocal_rank"] for v in evaluations) / count, 4),
                "stale_result_count": sum(v["stale_result_count"] for v in evaluations),
            }

    report_path = os.environ.get(
        "CODEBASE_SEARCH_RETRIEVAL_REPORT",
        os.path.join(os.getcwd(), "retrieval_benchmark_report.json"),
    )
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
