import ast
import fnmatch
import os
from dataclasses import dataclass

from .config import DEFAULT_IGNORE_DIRS
from .registry import Project


@dataclass(frozen=True)
class OutlineSymbol:
    name: str
    kind: str
    start_line: int
    end_line: int


def project_overview(project: Project) -> dict:
    structure = []
    important = []
    for dirpath, dirnames, filenames in os.walk(project.root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in DEFAULT_IGNORE_DIRS
            and d not in {"storage", "logs", "cache", "registry", "jobs"}
            and not d.startswith(".")
        )
        rel_dir = os.path.relpath(dirpath, project.root)
        if rel_dir != ".":
            structure.append(rel_dir.replace("\\", "/"))
        for name in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, name), project.root).replace("\\", "/")
            lower = name.lower()
            if lower in {"readme.md", "pyproject.toml", "package.json", "dockerfile"}:
                important.append(rel)
            if lower.startswith("test") or "/test" in "/" + rel.lower():
                important.append(rel)
        if len(structure) > 40:
            break
    return {
        "project": project.name,
        "project_id": project.id,
        "root": project.root,
        "directories": structure[:40],
        "important_files": sorted(set(important))[:40],
    }


def file_outline(project: Project, relative_path: str) -> dict:
    full_path = resolve_repository_file(project, relative_path)
    source = read_current_file(full_path)
    symbols = []
    if full_path.lower().endswith(".py"):
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    symbols.append(OutlineSymbol(
                        node.name,
                        "class" if isinstance(node, ast.ClassDef) else "function",
                        node.lineno,
                        getattr(node, "end_lineno", node.lineno),
                    ))
        except SyntaxError:
            pass
    symbols.sort(key=lambda item: (item.start_line, item.name))
    return {
        "status": "ok",
        "project": project.name,
        "path": relative_path,
        "language": os.path.splitext(full_path)[1].lstrip(".") or "text",
        "line_count": len(source.splitlines()),
        "symbols": [
            {"name": s.name, "kind": s.kind, "start_line": s.start_line, "end_line": s.end_line}
            for s in symbols
        ],
    }


def resolve_repository_file(project: Project, relative_path: str) -> str:
    root = os.path.realpath(project.root)
    full_path = os.path.realpath(os.path.join(root, relative_path))
    if os.path.commonpath([root, full_path]) != root:
        raise ValueError("PATH_OUTSIDE_PROJECT")
    if not os.path.isfile(full_path):
        raise FileNotFoundError(relative_path)
    return full_path


def read_current_file(full_path: str) -> str:
    with open(full_path, "r", encoding="utf-8") as f:
        return f.read()


def retrieve_symbol(project: Project, relative_path: str, symbol: str) -> dict:
    full_path = resolve_repository_file(project, relative_path)
    source = read_current_file(full_path)
    if full_path.lower().endswith(".py"):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == symbol:
                    segment = ast.get_source_segment(source, node) or ""
                    return {
                        "status": "ok",
                        "project": project.name,
                        "path": relative_path,
                        "symbol": symbol,
                        "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "source": segment,
                        "fresh": True,
                    }
    raise LookupError(symbol)


def find_symbol(project: Project, symbol: str) -> dict:
    for dirpath, dirnames, filenames in os.walk(project.root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in DEFAULT_IGNORE_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            if not filename.lower().endswith(".py"):
                continue
            full_path = os.path.join(dirpath, filename)
            relative_path = os.path.relpath(full_path, project.root).replace("\\", "/")
            try:
                return retrieve_symbol(project, relative_path, symbol)
            except (LookupError, SyntaxError, FileNotFoundError):
                continue
    raise LookupError(symbol)


def find_references(project: Project, relative_path: str, symbol: str, limit: int = 20) -> dict:
    full_path = resolve_repository_file(project, relative_path)
    source = read_current_file(full_path)
    matches = []
    for number, line in enumerate(source.splitlines(), 1):
        if symbol and symbol in line:
            matches.append({"path": relative_path, "line": number, "text": line[:240], "relationship": "verified_text_reference"})
            if len(matches) >= limit:
                break
    return {
        "status": "ok",
        "project": project.name,
        "symbol": symbol,
        "references": matches,
        "verification": "verified_source_reference",
    }


def find_project_references(project: Project, symbol: str, limit: int = 20) -> dict:
    matches = []
    for dirpath, dirnames, filenames in os.walk(project.root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in DEFAULT_IGNORE_DIRS and not d.startswith(".")
        )
        for filename in sorted(filenames):
            if not filename.lower().endswith((".py", ".js", ".ts", ".tsx", ".jsx")):
                continue
            full_path = os.path.join(dirpath, filename)
            relative_path = os.path.relpath(full_path, project.root).replace("\\", "/")
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                source = f.read()
            for number, line in enumerate(source.splitlines(), 1):
                if symbol and symbol in line:
                    matches.append({
                        "path": relative_path,
                        "line": number,
                        "text": line[:240],
                        "relationship": "verified_text_reference",
                    })
                    if len(matches) >= limit:
                        return {
                            "status": "ok",
                            "project": project.name,
                            "symbol": symbol,
                            "references": matches,
                            "verification": "verified_source_reference",
                        }
    return {
        "status": "ok",
        "project": project.name,
        "symbol": symbol,
        "references": matches,
        "verification": "verified_source_reference",
    }
