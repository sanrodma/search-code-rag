"""Shared configuration for the codebase-search indexer and MCP server."""

import math
import os
import tomllib
from pathlib import Path

# OpenAI-compatible endpoint.
LLM_BASE_URL = os.environ.get(
    "CODEBASE_SEARCH_LLM_BASE_URL",
    "http://localhost:13305/api/v1",
)

# Model identifier recognized by the configured embedding service.
EMBEDDING_MODEL = os.environ.get(
    "CODEBASE_SEARCH_EMBEDDING_MODEL",
    "Qwen3-Embedding-8B-GGUF",
)

# Index lives inside the project it belongs to — one per project.
INDEX_DIR_NAME = ".codebase_index"
CHROMA_COLLECTION_NAME = "codebase"
MANIFEST_FILENAME = "manifest.json"
TIMING_FILENAME = "timing.json"

EMBEDDING_CONNECT_TIMEOUT_SECONDS = 5
_embedding_timeout = os.environ.get("CODEBASE_SEARCH_EMBEDDING_TIMEOUT_SECONDS", "120")
try:
    EMBEDDING_READ_TIMEOUT_SECONDS = float(_embedding_timeout)
except ValueError as exc:
    raise ValueError(
        "CODEBASE_SEARCH_EMBEDDING_TIMEOUT_SECONDS must be a positive number."
    ) from exc
if not math.isfinite(EMBEDDING_READ_TIMEOUT_SECONDS) or EMBEDDING_READ_TIMEOUT_SECONDS <= 0:
    raise ValueError(
        "CODEBASE_SEARCH_EMBEDDING_TIMEOUT_SECONDS must be a positive number."
    )
EMBEDDING_RETRIES = 1

# Directories never walked, regardless of .clineignore contents.
DEFAULT_IGNORE_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "build", "dist", ".idea", ".vscode", "egg-info", INDEX_DIR_NAME,
}

# File extensions eligible for indexing.
CODE_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".md", ".txt"}

# For non-Python files, chunk by this many non-empty lines per chunk.
FALLBACK_CHUNK_LINES = 50

# Max characters of a chunk's source sent to the embedding model.
MAX_CHUNK_CHARS = 4000

TOP_K_DEFAULT = 5
SEMANTIC_MIN_RELEVANCE = 0.15


def expand_windows_path(value: str) -> str:
    return os.path.abspath(os.path.expandvars(os.path.expanduser(value)))


def get_storage_root() -> str:
    configured = os.environ.get("CODEBASE_SEARCH_STORAGE_ROOT")
    if configured:
        return expand_windows_path(configured)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return os.path.join(local_app_data, "codebase-search")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "codebase-search")


def load_config() -> dict:
    path = os.environ.get(
        "CODEBASE_SEARCH_CONFIG",
        os.path.join(get_storage_root(), "config", "config.toml"),
    )
    if not os.path.isfile(path):
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_project_root() -> str:
    """Return the project root configured for the MCP server."""
    project_root = os.environ.get("CODEBASE_SEARCH_PROJECT_ROOT")
    if not project_root:
        raise RuntimeError(
            "CODEBASE_SEARCH_PROJECT_ROOT is not set. Set it in the MCP server's "
            "'env' config (or your shell) to the absolute path of the project "
            "this server instance should index and search."
        )
    return os.path.abspath(project_root)


def get_index_dir(project_root: str | None = None) -> str:
    """Return the index directory for an explicit or configured project root."""
    if project_root is None:
        project_root = get_project_root()
    return os.path.join(os.path.abspath(project_root), INDEX_DIR_NAME)


def get_project_index_dir(project_id: str) -> str:
    """Return the centralized vector index directory for a registered project."""
    path = os.path.join(get_storage_root(), "indexes", "projects", project_id, "vectors")
    os.makedirs(path, exist_ok=True)
    return path