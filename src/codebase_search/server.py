"""MCP interface for codebase-search.

The MCP layer is intentionally thin: project resolution, indexing, search,
source retrieval, and diagnostics live in shared application services.
"""

import ast
import os
from typing import Literal

from mcp.server.fastmcp import FastMCP

from .config import EMBEDDING_MODEL, TOP_K_DEFAULT, get_project_index_dir, get_project_root
from .indexer import build_index, prepare_index
from .jobs import (
    create_plan,
    get_job,
    resolve_approval,
    update_job,
    validate_approval,
)
from .registry import (
    list_projects,
    register_project,
    resolve_project,
    resolve_project_matches,
    set_project_status,
)
from .search import audit_index, get_collection, query_index, reconcile_publication
from .lexical import search as lexical_search
from .services import (
    file_outline,
    find_references,
    find_project_references,
    find_symbol,
    project_overview,
    resolve_repository_file,
    retrieve_symbol,
)

mcp = FastMCP("codebase-search")


def _project_error(project: str) -> dict:
    matches = resolve_project_matches(project)
    if matches:
        return {
            "status": "error",
            "code": "PROJECT_AMBIGUOUS",
            "message": "Project name is ambiguous.",
            "matches": [{"id": p.id, "name": p.name, "root": p.root} for p in matches],
            "next_action": "Call project(action='resolve', project='<exact project id or name>').",
        }
    return {
        "status": "error",
        "code": "PROJECT_NOT_FOUND",
        "message": "Project is not registered.",
        "next_action": "Call project(action='list').",
    }


@mcp.tool()
def project(
    action: Literal["list", "resolve", "overview", "status", "register"],
    project: str = "",
    detail: Literal["brief", "standard"] = "brief",
) -> dict:
    """Resolve, register, and inspect repositories and indexes."""
    if action == "list":
        items = list_projects()
        return {
            "status": "ok",
            "projects": [
                {"id": p.id, "name": p.name, "root": p.root, "status": p.status}
                for p in items
            ],
        }
    if action == "register":
        if not project:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "project is required.", "next_action": "Provide an absolute repository path."}
        try:
            p = register_project(project)
            return {"status": "ok", "project": {"id": p.id, "name": p.name, "root": p.root, "status": p.status}}
        except ValueError as exc:
            return {"status": "error", "code": "INVALID_PROJECT", "message": str(exc), "next_action": "Provide an existing absolute repository path."}

    if not project:
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": "project is required.", "next_action": "Call project(action='list')."}
    p = resolve_project(project)
    if p is None:
        return _project_error(project)
    if action == "resolve":
        return {"status": "ok", "project": {"id": p.id, "name": p.name, "root": p.root, "index_status": p.status}}
    if action == "overview":
        return {"status": "ok", **project_overview(p)}
    set_project_status(p.root, "unknown")
    central_index_dir = get_project_index_dir(p.id)
    plan = prepare_index(p.root, central_index_dir)
    status = "stale" if plan.changed_files or plan.deleted_files else "current"
    set_project_status(p.root, status)
    return {
        "status": "ok",
        "project": p.name,
        "project_id": p.id,
        "index_status": status,
        "changed_files": len(plan.changed_files),
        "deleted_files": len(plan.deleted_files),
    }


@mcp.tool()
def search(
    query: str,
    project: str = "",
    scope: Literal["project", "general", "cross_project"] = "project",
    mode: Literal["hybrid", "semantic", "lexical"] = "hybrid",
    limit: int = TOP_K_DEFAULT,
    content: Literal["preview", "none"] = "preview",
) -> dict:
    """Find relevant code or documentation using bounded, concise results."""
    limit = max(1, min(limit, 10))
    if not query.strip():
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": "query is required.", "next_action": "Provide a focused code search query."}
    if scope == "project":
        if not project:
            projects = list_projects()
            if len(projects) != 1:
                return {
                    "status": "error",
                    "code": "PROJECT_REQUIRED",
                    "message": "No exact project was supplied and resolution is ambiguous.",
                    "next_action": "Call project(action='list'), then provide the exact project id.",
                }
            p = projects[0]
        else:
            p = resolve_project(project)
            if p is None:
                return _project_error(project)
        try:
            collection = get_collection(p.root, get_project_index_dir(p.id))
        except Exception as exc:
            return {"status": "error", "code": "SEARCH_UNAVAILABLE", "message": str(exc), "next_action": "Call diagnostics(action='health')."}
        if collection.count() == 0:
            return {"status": "ok", "matches": [], "next_action": "Call index(action='plan', project='<resolved project>')."}
        index_dir = get_project_index_dir(p.id)
        if mode == "lexical":
            matches = lexical_search(index_dir, query, limit, p.root)
        else:
            matches = query_index(query, limit, p.root, index_dir)
            if mode == "hybrid":
                lexical_matches = lexical_search(index_dir, query, limit, p.root)
                by_id = {m.get("chunk_id", f"{m['file']}:{m['name']}"): m for m in matches}
                for match in lexical_matches:
                    key = match["chunk_id"]
                    if key in by_id:
                        combined = by_id[key]
                        combined["relevance_score"] = round(
                            0.7 * combined.get("relevance_score", 0)
                            + 0.3 * match["lexical_score"],
                            4,
                        )
                    else:
                        by_id[key] = {
                            "file": match["file"],
                            "name": match["name"],
                            "kind": match["kind"],
                            "start_line": match["start_line"],
                            "end_line": match["end_line"],
                            "snippet": match["snippet"],
                            "relevance_score": round(0.3 * match["lexical_score"], 4),
                        }
                matches = sorted(
                    by_id.values(),
                    key=lambda item: item.get("relevance_score", 0),
                    reverse=True,
                )[:limit]
        if content == "none":
            matches = [{k: v for k, v in m.items() if k != "snippet"} for m in matches]
        return {"status": "ok", "project": p.name, "mode": mode, "matches": matches}
    matches = []
    for item in list_projects()[:50]:
        index_dir = get_project_index_dir(item.id)
        collection = get_collection(item.root, index_dir)
        if collection.count() == 0:
            continue
        project_matches = query_index(query, max(1, limit // 2), item.root, index_dir)
        for match in project_matches:
            match["project"] = item.name
            matches.append(match)
    matches.sort(key=lambda item: item.get("relevance_score", 0), reverse=True)
    matches = matches[:limit]
    return {
        "status": "ok",
        "scope": scope,
        "mode": mode,
        "matches": matches,
        "note": "Cross-project search currently aggregates registered project indexes.",
    }


@mcp.tool()
def inspect(
    action: Literal["symbol", "file_outline", "references", "dependencies", "context", "file"],
    project: str,
    path: str = "",
    symbol: str = "",
    limit: int = 10,
    token_budget: int = 3000,
) -> dict:
    """Retrieve current source code and structural context from registered repositories."""
    p = resolve_project(project)
    if p is None:
        return _project_error(project)
    limit = max(1, min(limit, 50))
    token_budget = max(100, min(token_budget, 6000))

    if action == "file_outline":
        if not path:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "path is required.", "next_action": "Provide a repository-relative file path."}
        try:
            return {"status": "ok", **file_outline(p, path)}
        except ValueError:
            return {"status": "error", "code": "PATH_OUTSIDE_PROJECT", "message": "File is outside the registered repository.", "next_action": "Provide a repository-relative path."}
        except FileNotFoundError:
            return {"status": "error", "code": "FILE_NOT_FOUND", "message": "File does not exist.", "next_action": "Check the path with file_outline."}

    if action == "symbol":
        if not symbol:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "symbol is required.", "next_action": "Provide the exact symbol name."}
        try:
            result = (
                retrieve_symbol(p, path, symbol)
                if path
                else find_symbol(p, symbol)
            )
            if len(result["source"]) // 4 > token_budget:
                result["source"] = result["source"][: token_budget * 4]
                result["truncated"] = True
            return {"status": "ok", **result}
        except (LookupError, SyntaxError):
            return {"status": "error", "code": "SYMBOL_NOT_FOUND", "message": "Symbol was not found in the current file.", "next_action": "Call inspect(action='file_outline', path='<path>')."}
        except ValueError:
            return {"status": "error", "code": "PATH_OUTSIDE_PROJECT", "message": "File is outside the registered repository.", "next_action": "Provide a repository-relative path."}

    if action == "references":
        if not symbol:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "symbol is required.", "next_action": "Provide the exact symbol name."}
        return {"status": "ok", **find_project_references(p, symbol, limit)}

    if action in {"references", "dependencies", "context", "file"}:
        if not path:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "path is required.", "next_action": "Provide a repository-relative file path."}
        try:
            full_path = resolve_repository_file(p, path)
        except ValueError:
            return {"status": "error", "code": "PATH_OUTSIDE_PROJECT", "message": "File is outside the registered repository.", "next_action": "Provide a repository-relative path."}
        except FileNotFoundError:
            return {"status": "error", "code": "FILE_NOT_FOUND", "message": "File does not exist.", "next_action": "Check the repository path."}

        if action == "file":
            with open(full_path, "r", encoding="utf-8") as f:
                source = f.read()
            chars = token_budget * 4
            truncated = len(source) > chars
            return {
                "status": "ok",
                "project": p.name,
                "path": path,
                "source": source[:chars],
                "truncated": truncated,
                "token_estimate": min(len(source) // 4, token_budget),
            }

        if action == "references":
            try:
                return {"status": "ok", **find_references(p, path, symbol, limit)}
            except ValueError:
                return {"status": "error", "code": "PATH_OUTSIDE_PROJECT", "message": "File is outside the registered repository.", "next_action": "Provide a repository-relative path."}

        with open(full_path, "r", encoding="utf-8") as f:
            source = f.read()
        if action == "dependencies" and full_path.lower().endswith(".py"):
            try:
                tree = ast.parse(source)
                dependencies = sorted({
                    (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
                    for node in ast.walk(tree)
                    for alias in ([*getattr(node, "names", [])] if isinstance(node, (ast.Import, ast.ImportFrom)) else [])
                })
            except SyntaxError:
                dependencies = []
            return {"status": "ok", "project": p.name, "path": path, "dependencies": dependencies[:limit], "relationship": "verified_import"}

        needle = symbol
        matches = []
        if needle:
            for number, line in enumerate(source.splitlines(), 1):
                if needle in line:
                    matches.append({"line": number, "text": line[:240]})
                    if len(matches) >= limit:
                        break
        return {"status": "ok", "project": p.name, "path": path, "action": action, "matches": matches}
    return {"status": "error", "code": "INVALID_ACTION", "message": "Unsupported inspection action.", "next_action": "Use symbol, file_outline, references, dependencies, context, or file."}


@mcp.tool()
def index(
    action: Literal["plan", "sync", "resume"],
    project: str,
    mode: Literal["incremental", "full"] = "incremental",
    job_id: str = "",
    approval_token: str = "",
) -> dict:
    """Plan or execute an approved, project-scoped indexing operation."""
    p = resolve_project(project)
    if p is None:
        return _project_error(project)
    if action == "resume":
        if not job_id:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": "job_id is required for resume.", "next_action": "Call job(job_id='<id>')."}
        job = get_job(job_id)
        if job is None or job.project_id != p.id:
            return {"status": "error", "code": "JOB_NOT_FOUND", "message": "Job is not available for this project.", "next_action": "Call job(job_id='<id>') or index(action='plan')."}
        if not validate_approval(job.id, approval_token):
            return {"status": "error", "code": "APPROVAL_REQUIRED", "message": "Explicit approval is required.", "next_action": "Pass the approval_token for this job."}
    plan = prepare_index(p.root, get_project_index_dir(p.id))
    if action in {"plan", "sync"}:
        payload = {
            "project_id": p.id,
            "mode": mode,
            "changed_files": len(plan.changed_files),
            "deleted_files": len(plan.deleted_files),
            "chunks": plan.total_chunks,
            "remote_embedding": str(EMBEDDING_MODEL).startswith("http"),
        }
        if action == "plan":
            job = create_plan(p.id, payload)
            set_project_status(p.root, "stale" if plan.changed_files or plan.deleted_files else "current")
            return {
                "status": "ok",
                "job_id": job.id,
                "approval_required": True,
                "plan": payload,
                "next_action": "Present this plan to the user. A human-approved sync requires an out-of-band approval token.",
            }
        approved_job = resolve_approval(approval_token)
        if approved_job is None or approved_job.project_id != p.id:
            return {"status": "error", "code": "APPROVAL_REQUIRED", "message": "Explicit approval is required.", "next_action": "Pass the approval_token returned by index(action='plan')."}
        if not validate_approval(approved_job.id, approval_token):
            return {"status": "error", "code": "APPROVAL_REQUIRED", "message": "Approval is missing, expired, or already consumed.", "next_action": "Create a new plan."}
        job = approved_job
        if mode == "full":
            payload["full_requested"] = True

    update_job(job.id, status="Running", stage="embedding")
    try:
        build_index(
            p.root,
            plan,
            show_progress=False,
            index_dir=get_project_index_dir(p.id),
        )
    except Exception as exc:
        update_job(job.id, status="Interrupted", stage="embedding", error=str(exc))
        return {
            "status": "error",
            "code": "INDEX_INTERRUPTED",
            "message": "Indexing interrupted; the previous active index remains available.",
            "job_id": job.id,
            "next_action": "Retry with index(action='resume', project='<project>', job_id='<job_id>', approval_token='<token>').",
        }
    update_job(job.id, status="Completed", stage="published")
    set_project_status(p.root, "current")
    return {
        "status": "ok",
        "job_id": job.id,
        "message": "Index synchronization checkpoint completed.",
        "next_action": "Call job(job_id='<job_id>') to inspect status.",
    }


@mcp.tool()
def job(job_id: str) -> dict:
    """Inspect an indexing job without modifying it."""
    if not job_id:
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": "job_id is required.", "next_action": "Use the job_id returned by index."}
    item = get_job(job_id)
    if item is None:
        return {"status": "error", "code": "JOB_NOT_FOUND", "message": "Job was not found.", "next_action": "Create a plan with index(action='plan')."}
    return {
        "status": "ok",
        "job_id": item.id,
        "project_id": item.project_id,
        "job_status": item.status,
        "stage": item.stage,
        "payload": item.payload,
        "errors": item.error,
        "resume_possible": item.status in {"Interrupted", "Failed", "Planned"},
    }


@mcp.tool()
def diagnostics(
    action: Literal["health", "index", "storage", "embedding"],
    project: str = "",
) -> dict:
    """Inspect system and index health without modifying indexes."""
    if action == "health":
        return {"status": "ok", "storage": "available", "embedding_model": EMBEDDING_MODEL}
    if action == "index" and project:
        p = resolve_project(project)
        if p is None:
            return _project_error(project)
        plan = prepare_index(p.root, get_project_index_dir(p.id))
        index_dir = get_project_index_dir(p.id)
        reconcile_publication(index_dir)
        integrity = audit_index(index_dir)
        return {
            "status": "ok",
            "project": p.name,
            "changed_files": len(plan.changed_files),
            "deleted_files": len(plan.deleted_files),
            "chunks": plan.total_chunks,
            "integrity": integrity,
        }
    if action == "storage":
        return {"status": "ok", "storage": "available"}
    if action == "embedding":
        return {"status": "ok", "embedding_model": EMBEDDING_MODEL}
    return {"status": "ok", "action": action}


def reindex_codebase() -> dict:
    """Backward-compatible in-process helper."""
    try:
        root = get_project_root()
    except RuntimeError:
        return {"status": "error", "code": "PROJECT_NOT_CONFIGURED", "message": "CODEBASE_SEARCH_PROJECT_ROOT is not set."}
    p = register_project(root)
    index_dir = get_project_index_dir(p.id)
    plan = prepare_index(p.root, index_dir)
    from .indexer import build_index
    build_index(p.root, plan, show_progress=False, index_dir=index_dir)
    job = create_plan(p.id, {"changed_files": len(plan.changed_files), "deleted_files": len(plan.deleted_files)})
    update_job(job.id, status="Completed", stage="published")
    set_project_status(p.root, "current")
    return {"status": "ok", "message": f"Reindexed {p.root}"}


def search_codebase(query: str, top_k: int = TOP_K_DEFAULT) -> list[dict]:
    """Backward-compatible in-process search helper."""
    root = os.environ.get("CODEBASE_SEARCH_PROJECT_ROOT")
    if not root:
        return []
    p = register_project(root)
    collection = get_collection(p.root, get_project_index_dir(p.id))
    if collection.count() == 0:
        return []
    return query_index(query, top_k)


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
