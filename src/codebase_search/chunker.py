"""Splits source files into function/class-level chunks (Python, via ast)
or fixed-size line blocks (everything else)."""

import ast
import re
from dataclasses import dataclass

from .config import FALLBACK_CHUNK_LINES, MAX_CHUNK_CHARS


@dataclass
class Chunk:
    chunk_id: str       # stable id: "<relative_path>::<name>" or "<relative_path>::block<N>"
    file: str            # relative path
    name: str             # function/class name, or "block N" for fallback chunks
    kind: str              # "function" | "class" | "block"
    start_line: int
    end_line: int
    text: str               # what actually gets embedded


def chunk_python_file(relative_path: str, source: str) -> list[Chunk]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_fallback(relative_path, source)

    chunks: list[Chunk] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            segment = ast.get_source_segment(source, node) or ""
            docstring = ast.get_docstring(node) or ""
            kind = "class" if isinstance(node, ast.ClassDef) else "function"

            # Embed the docstring + signature-level context, not the full body —
            # keeps the chunk focused on *what it does*, which is what a semantic
            # query like "where does X happen" actually matches against.
            header = segment.splitlines()[0] if segment else f"def {node.name}(...):"
            embed_text = f"{kind} {node.name}\n{header}\n{docstring}\n{segment}"

            chunks.append(Chunk(
                chunk_id=f"{relative_path}::{node.name}:{node.lineno}",
                file=relative_path,
                name=node.name,
                kind=kind,
                start_line=node.lineno,
                end_line=getattr(node, "end_lineno", node.lineno),
                text=embed_text,
            ))

    if not chunks:
        # File had no top-level functions/classes (e.g. a script) — fall back.
        return chunk_fallback(relative_path, source)
    return chunks


def chunk_fallback(relative_path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()
    chunks: list[Chunk] = []
    for i in range(0, len(lines), FALLBACK_CHUNK_LINES):
        block_lines = lines[i:i + FALLBACK_CHUNK_LINES]
        text = "\n".join(block_lines)[:MAX_CHUNK_CHARS]
        block_num = i // FALLBACK_CHUNK_LINES
        chunks.append(Chunk(
            chunk_id=f"{relative_path}::block{block_num}",
            file=relative_path,
            name=f"block {block_num}",
            kind="block",
            start_line=i + 1,
            end_line=i + len(block_lines),
            text=text,
        ))
    return chunks


def chunk_file(relative_path: str, source: str) -> list[Chunk]:
    if relative_path.endswith(".py"):
        return chunk_python_file(relative_path, source)
    if relative_path.lower().endswith((".js", ".jsx", ".ts", ".tsx")):
        return chunk_javascript_file(relative_path, source)
    return chunk_fallback(relative_path, source)


def _find_matching_brace(source: str, start: int) -> int:
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(source)):
        char = source[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"', "`"}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return len(source)


def chunk_javascript_file(relative_path: str, source: str) -> list[Chunk]:
    patterns = [
        (re.compile(r"\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)"), "function"),
        (re.compile(r"\b(?:export\s+)?(?:default\s+)?class\s+([A-Za-z_$][\w$]*)"), "class"),
        (re.compile(r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"), "function"),
    ]
    chunks = []
    seen = set()
    for pattern, kind in patterns:
        for match in pattern.finditer(source):
            name = match.group(1)
            brace = source.find("{", match.start())
            if brace < 0:
                continue
            end = _find_matching_brace(source, brace)
            segment = source[match.start():end]
            start_line = source.count("\n", 0, match.start()) + 1
            end_line = source.count("\n", 0, end) + 1
            key = (name, start_line)
            if key in seen:
                continue
            seen.add(key)
            chunks.append(Chunk(
                chunk_id=f"{relative_path}::{name}:{start_line}",
                file=relative_path,
                name=name,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                text=f"{kind} {name}\n{segment}"[:MAX_CHUNK_CHARS],
            ))
    if not chunks:
        return chunk_fallback(relative_path, source)
    return sorted(chunks, key=lambda chunk: (chunk.start_line, chunk.name))