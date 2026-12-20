import os
import tempfile
import unittest
import json
import subprocess
import sys
from io import StringIO
from unittest.mock import Mock, patch

from requests.exceptions import Timeout

from codebase_search import indexer, search, server
from codebase_search.config import get_index_dir
from codebase_search.chunker import chunk_javascript_file, chunk_python_file
from codebase_search.registry import register_project, resolve_project
from codebase_search.search import (
    active_collection_name,
    audit_index,
    begin_publication,
    create_staging_collection,
    get_collection,
    publish_collection,
    reconcile_publication,
)
from codebase_search.services import find_project_references, find_symbol
from codebase_search.jobs import create_plan, get_checkpoints, save_checkpoint


class _InteractiveInput(StringIO):
    def isatty(self) -> bool:
        return True


class ProjectPathTests(unittest.TestCase):
    def test_javascript_function_and_class_bodies_are_preserved(self) -> None:
        source = (
            "export class Recommender {\n"
            "  getMovies(limit) {\n"
            "    return [];\n"
            "  }\n"
            "}\n"
            "export async function recommendMovies(limit) {\n"
            "  return [];\n"
            "}\n"
        )
        chunks = chunk_javascript_file("src/recommender.ts", source)
        names = {chunk.name: chunk for chunk in chunks}
        self.assertIn("Recommender", names)
        self.assertIn("recommendMovies", names)
        self.assertIn("getMovies", names["Recommender"].text)
        self.assertIn("return []", names["recommendMovies"].text)
    def test_performance_benchmark_report_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            report_path = os.path.join(root, "performance.json")
            environment = os.environ.copy()
            environment["CODEBASE_SEARCH_PERFORMANCE_REPORT"] = report_path
            completed = subprocess.run(
                [sys.executable, os.path.join(os.getcwd(), "scripts", "performance_benchmark.py")],
                env=environment,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            metrics = report["metrics"]
            self.assertGreater(metrics["repository_files"], 0)
            self.assertGreater(metrics["chunks"], 0)
            self.assertGreaterEqual(metrics["incremental_small_change_files"], 1)
    def test_retrieval_benchmark_is_reproducible_and_negative_queries_are_empty(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            report_path = os.path.join(root, "retrieval.json")
            environment = os.environ.copy()
            environment["CODEBASE_SEARCH_RETRIEVAL_REPORT"] = report_path
            completed = subprocess.run(
                [sys.executable, os.path.join(os.getcwd(), "scripts", "retrieval_benchmark.py")],
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["strategies"]["semantic"]["stale_result_count"], 0)
            negative = next(item for item in report["queries"] if item["id"] == "negative")
            self.assertEqual(negative["strategies"]["semantic"]["top_paths"], [])
    def test_embedding_failure_keeps_previous_central_index_active(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            os.makedirs(os.path.join(root, "src"))
            with open(os.path.join(root, "src", "main.py"), "w", encoding="utf-8") as f:
                f.write("def new_function():\n    return 1\n")
            index_dir = os.path.join(root, ".index")
            os.makedirs(index_dir)
            active = get_collection(root, index_dir)
            active.add(
                ids=["old"],
                embeddings=[[0.1, 0.2]],
                documents=["old"],
                metadatas=[{"file": "old.py", "name": "old", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            plan = indexer.prepare_index(root, index_dir)
            with patch("codebase_search.indexer.embed", side_effect=TimeoutError("embedding failed")):
                with self.assertRaises(TimeoutError):
                    indexer.build_index(root, plan, index_dir=index_dir)
            self.assertEqual(get_collection(root, index_dir).count(), 1)
            self.assertEqual(get_collection(root, index_dir).get()["ids"], ["old"])

    def test_add_modify_delete_and_rename_plans_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            os.makedirs(os.path.join(root, "src"))
            old_path = os.path.join(root, "src", "old.py")
            with open(old_path, "w", encoding="utf-8") as f:
                f.write("def stable():\n    return 1\n")
            index_dir = os.path.join(root, ".index")
            os.makedirs(index_dir)
            first = indexer.prepare_index(root, index_dir)
            self.assertEqual(first.changed_files, [r"src\old.py"] if os.name == "nt" else ["src/old.py"])

            indexer.save_manifest(first.new_manifest, index_dir)
            os.rename(old_path, os.path.join(root, "src", "renamed.py"))
            second = indexer.prepare_index(root, index_dir)
            self.assertIn("renamed.py", second.changed_files[0])
            self.assertTrue(second.deleted_files)

            with open(os.path.join(root, "src", "renamed.py"), "a", encoding="utf-8") as f:
                f.write("\n")
            third = indexer.prepare_index(root, index_dir)
            self.assertTrue(third.changed_files)

    def test_job_checkpoints_persist_and_reconcile(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            with patch.dict(os.environ, {"CODEBASE_SEARCH_STORAGE_ROOT": os.path.join(root, "storage")}):
                job = create_plan("project-id", {"changed_files": 2})
                save_checkpoint(job.id, stage="embedding", batch_number=1,
                                completed_chunks=640, checkpoint_data={"file": "main.py"})
                checkpoints = get_checkpoints(job.id)
                self.assertEqual(checkpoints[0]["completed_chunks"], 640)
                self.assertEqual(checkpoints[0]["data"]["file"], "main.py")
    def test_publication_journal_rolls_back_uncommitted_manifest(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            index_dir = os.path.join(root, "vectors")
            os.makedirs(index_dir, exist_ok=True)
            active = get_collection(root, index_dir)
            active.add(
                ids=["old"],
                embeddings=[[0.1, 0.2]],
                documents=["old"],
                metadatas=[{"file": "old.py", "name": "old", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            _, active_name, staged_name, staged = create_staging_collection(root, index_dir)
            staged.delete(ids=["old"])
            staged.add(
                ids=["new"],
                embeddings=[[0.3, 0.4]],
                documents=["new"],
                metadatas=[{"file": "new.py", "name": "new", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            begin_publication(index_dir, staged_name, active_name, {"new.py": "newhash"})
            publish_collection(index_dir, staged_name, active_name)

            result = reconcile_publication(index_dir)

            self.assertEqual(result["action"], "rolled_back")
            self.assertEqual(get_collection(root, index_dir).count(), 1)
            self.assertEqual(get_collection(root, index_dir).get()["ids"], ["old"])

    def test_manifest_chroma_audit_detects_stale_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            index_dir = os.path.join(root, "vectors")
            os.makedirs(index_dir, exist_ok=True)
            collection = get_collection(root, index_dir)
            collection.add(
                ids=["stale"],
                embeddings=[[0.1, 0.2]],
                documents=["stale"],
                metadatas=[{"file": "deleted.py", "name": "stale", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            indexer.save_manifest({"missing.py": "hash"}, index_dir)

            result = audit_index(index_dir)

            self.assertFalse(result["consistent"])
            self.assertIn("deleted.py", result["stale_vector_files"])
            self.assertIn("missing.py", result["missing_manifest_files"])
    def test_find_symbol_without_explicit_path(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            os.makedirs(os.path.join(root, "src"))
            with open(os.path.join(root, "src", "main.py"), "w", encoding="utf-8") as f:
                f.write("def recommend_movies(limit: int = 5):\n    return []\n")
            from codebase_search.registry import register_project
            project = register_project(root, "symbol-fixture")
            result = find_symbol(project, "recommend_movies")
            self.assertEqual(result["path"], "src/main.py")
            self.assertEqual(result["symbol"], "recommend_movies")

    def test_project_references_are_verified_source_matches(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            os.makedirs(os.path.join(root, "src"))
            with open(os.path.join(root, "src", "main.py"), "w", encoding="utf-8") as f:
                f.write("def recommend_movies():\n    return []\n")
            from codebase_search.registry import register_project
            project = register_project(root, "reference-fixture")
            result = find_project_references(project, "recommend_movies")
            self.assertEqual(result["verification"], "verified_source_reference")
            self.assertGreaterEqual(len(result["references"]), 1)
    def test_crash_before_publish_preserves_active_collection(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            index_dir = os.path.join(root, "vectors")
            os.makedirs(index_dir, exist_ok=True)
            active = get_collection(root, index_dir)
            active.add(
                ids=["old"],
                embeddings=[[0.1, 0.2]],
                documents=["old implementation"],
                metadatas=[{"file": "old.py", "name": "old", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            _, active_name, staged_name, staged = create_staging_collection(root, index_dir)
            staged.add(
                ids=["new"],
                embeddings=[[0.3, 0.4]],
                documents=["new implementation"],
                metadatas=[{"file": "new.py", "name": "new", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )

            self.assertEqual(active_collection_name(index_dir), active_name)
            self.assertEqual(get_collection(root, index_dir).count(), 1)
            self.assertTrue(staged_name.startswith("codebase-staged-"))

    def test_successful_publish_switches_active_collection(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            index_dir = os.path.join(root, "vectors")
            os.makedirs(index_dir, exist_ok=True)
            active = get_collection(root, index_dir)
            active.add(
                ids=["old"],
                embeddings=[[0.1, 0.2]],
                documents=["old implementation"],
                metadatas=[{"file": "old.py", "name": "old", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )
            _, active_name, staged_name, staged = create_staging_collection(root, index_dir)
            staged.delete(ids=["old"])
            staged.add(
                ids=["new"],
                embeddings=[[0.3, 0.4]],
                documents=["new implementation"],
                metadatas=[{"file": "new.py", "name": "new", "kind": "function",
                            "start_line": 1, "end_line": 1}],
            )

            publish_collection(index_dir, staged_name, active_name)

            published = get_collection(root, index_dir)
            self.assertEqual(published.count(), 1)
            self.assertEqual(published.get(ids=["new"])["ids"], ["new"])
    def test_python_chunk_preserves_complete_function_body(self) -> None:
        source = "def sample():\n    value = 1\n    return value\n"
        chunks = chunk_python_file("sample.py", source)
        self.assertEqual(len(chunks), 1)
        self.assertIn("return value", chunks[0].text)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 3)

    def test_registry_resolves_exact_project_only(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {"CODEBASE_SEARCH_STORAGE_ROOT": os.path.join(root, "storage")}):
                project = register_project(root, "Temp Project")
                self.assertEqual(resolve_project("Temp Project").id, project.id)
                self.assertIsNone(resolve_project("missing"))
    def test_explicit_index_root_does_not_require_server_environment(self) -> None:
        with patch.dict(os.environ, {"CODEBASE_SEARCH_PROJECT_ROOT": ""}):
            root = os.path.abspath(r"C:\target")
            self.assertEqual(get_index_dir(root), os.path.join(root, ".codebase_index"))

    def test_indexer_cli_uses_explicit_path_without_server_environment(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            with open(os.path.join(root, "sample.py"), "w", encoding="utf-8") as f:
                f.write("def sample():\n    return 1\n")

            with (
                patch.dict(os.environ, {"CODEBASE_SEARCH_PROJECT_ROOT": ""}),
                patch.object(indexer.sys, "stdin", _InteractiveInput()),
                patch("builtins.input", return_value="y"),
                patch(
                    "codebase_search.indexer.embed",
                    return_value=[0.1, 0.2],
                ),
                patch("codebase_search.indexer.get_collection") as get_collection,
            ):
                exit_code = indexer.main(["--path", root])

            self.assertEqual(exit_code, 0)
            get_collection.assert_called_once_with(os.path.abspath(root))
            index_dir = os.path.join(root, ".codebase_index")
            self.assertTrue(os.path.isfile(os.path.join(index_dir, "manifest.json")))
            self.assertTrue(os.path.isfile(os.path.join(index_dir, "timing.json")))

    def test_declining_after_calibration_does_not_write_the_index(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            with open(os.path.join(root, "sample.py"), "w", encoding="utf-8") as f:
                f.write("def sample():\n    return 1\n")

            with (
                patch.object(indexer.sys, "stdin", _InteractiveInput()),
                patch("builtins.input", return_value="n"),
                patch("codebase_search.indexer.embed", return_value=[0.1]),
                patch("codebase_search.indexer.get_collection") as get_collection,
            ):
                exit_code = indexer.main(["--path", root])

            self.assertEqual(exit_code, 0)
            get_collection.assert_not_called()
            self.assertFalse(os.path.exists(os.path.join(root, ".codebase_index")))

    def test_calibration_timeout_stops_before_confirmation_or_indexing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "sample.py"), "w", encoding="utf-8") as f:
                f.write("def sample():\n    return 1\n")

            with (
                patch.object(indexer.sys, "stdin", _InteractiveInput()),
                patch("codebase_search.indexer.embed", side_effect=TimeoutError("slow")),
                patch("builtins.input") as prompt,
                patch("codebase_search.indexer.get_collection") as get_collection,
            ):
                exit_code = indexer.main(["--path", root])

            self.assertEqual(exit_code, 1)
            prompt.assert_not_called()
            get_collection.assert_not_called()
            self.assertFalse(os.path.exists(os.path.join(root, ".codebase_index")))

    def test_noninteractive_indexing_requires_yes_without_probing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "sample.py"), "w", encoding="utf-8") as f:
                f.write("def sample():\n    return 1\n")

            with (
                patch.object(indexer.sys, "stdin", StringIO()),
                patch("codebase_search.indexer.embed") as embed,
                patch("codebase_search.indexer.get_collection") as get_collection,
            ):
                exit_code = indexer.main(["--path", root])

            self.assertEqual(exit_code, 2)
            embed.assert_not_called()
            get_collection.assert_not_called()

    def test_yes_allows_noninteractive_indexing(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            with open(os.path.join(root, "sample.py"), "w", encoding="utf-8") as f:
                f.write("def sample():\n    return 1\n")

            with (
                patch.object(indexer.sys, "stdin", StringIO()),
                patch("codebase_search.indexer.embed", return_value=[0.1]),
                patch("codebase_search.indexer.get_collection") as get_collection,
                patch("builtins.input") as prompt,
            ):
                exit_code = indexer.main(["--path", root, "--yes"])

            self.assertEqual(exit_code, 0)
            get_collection.assert_called_once_with(os.path.abspath(root))
            prompt.assert_not_called()

    def test_ignore_patterns_match_git_style_paths_on_windows(self) -> None:
        self.assertTrue(
            indexer.is_ignored(r"src\generated\client.py", ["src/generated/*"])
        )

    def test_mcp_reindex_uses_configured_project_root(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            with (
                patch("codebase_search.server.get_project_root", return_value=root),
                patch("codebase_search.indexer.build_index") as build_index,
            ):
                result = server.reindex_codebase()

            self.assertEqual(result, {"status": "ok", "message": f"Reindexed {root}"})
            build_index.assert_called_once()
            self.assertEqual(build_index.call_args.args[0], root)

    def test_progress_bar_reports_completion(self) -> None:
        stream = StringIO()
        progress = indexer.ProgressBar(2, 1.0, stream=stream)
        progress.update(0, 0)
        progress.update(1, 1.0)
        progress.update(2, 2.0)

        self.assertIn("0% (0/2 chunks)", stream.getvalue())
        self.assertIn("100% (2/2 chunks)", stream.getvalue())

    def test_embedding_timeout_retries_once(self) -> None:
        response = Mock()
        response.json.return_value = {"data": [{"embedding": [0.25]}]}
        with (
            patch(
                "codebase_search.search.requests.post",
                side_effect=[Timeout("slow"), response],
            ) as post,
            patch("codebase_search.search.time.sleep"),
        ):
            result = search.embed("sample")

        self.assertEqual(result, [0.25])
        self.assertEqual(post.call_count, 2)
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 120))

    def test_embedding_timeout_has_actionable_error_after_retry(self) -> None:
        with (
            patch(
                "codebase_search.search.requests.post",
                side_effect=Timeout("slow"),
            ) as post,
            patch("codebase_search.search.time.sleep"),
            self.assertRaisesRegex(TimeoutError, "after 2 attempts"),
        ):
            search.embed("sample")

        self.assertEqual(post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
