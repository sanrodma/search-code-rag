# codebase-search

A local-first MCP codebase intelligence system for semantic, lexical, and
hybrid retrieval, backed by Chroma and an OpenAI-compatible embedding endpoint.
It maintains centralized project indexes and exposes a compact six-tool MCP
interface for project routing, search, source inspection, indexing, jobs, and
diagnostics.

## Setup

Use Python 3.14 or newer and install the project dependencies:

```powershell
uv sync
```

Configure `CODEBASE_SEARCH_LLM_BASE_URL` and
`CODEBASE_SEARCH_EMBEDDING_MODEL` as environment variables, or edit the
defaults in `src/codebase_search/config.py`. Start the embedding service before
indexing or searching.

## Build the index

Run the indexer against the repository you want to search:

```powershell
uv run codebase-search-index --path C:\path\to\your\project
```

If `--path` is omitted, set `CODEBASE_SEARCH_PROJECT_ROOT` in the environment.
The legacy local indexer remains available for a repository without registry
setup, but the CLI and MCP use centralized indexes under
`%LOCALAPPDATA%\codebase-search\indexes\projects\<project-id>`.

Indexing is incremental: only changed files are re-embedded, and deleted files
are removed from the index.
The MCP reindex tool refreshes the same target selected by
`CODEBASE_SEARCH_PROJECT_ROOT`.

Before indexing in an interactive terminal, the indexer counts changed chunks
and estimates the remaining time. On a first run it sends one representative
chunk to the configured embedding service for calibration, then reuses that
result if you continue; declining leaves the index unchanged. Accepted runs
show an updating progress bar, and successful runs save timing history in
`.codebase_index/timing.json`. Pass `--yes` to skip the prompt. Non-interactive
runs stop unless `--yes` is given.

Embedding requests have a 120-second response timeout and retry once. Override
the response timeout with `CODEBASE_SEARCH_EMBEDDING_TIMEOUT_SECONDS`. If both
attempts time out, the indexer reports the file and chunk and exits without
updating the manifest. Earlier completed files may already be in Chroma; a
rerun retries them because their manifest hashes remain unchanged.

## Initialize and register repositories

```powershell
uv run codebase-search-cli init
uv run codebase-search-cli discover C:\path\to\your\project --name "My Project"
uv run codebase-search-cli list
```

Central data is stored under `%LOCALAPPDATA%\codebase-search` by default.
Override it with `CODEBASE_SEARCH_STORAGE_ROOT`.

## Register the MCP server

Open **Configure MCP Servers** in Cline and add an entry like this, replacing
the paths with your local project and target repository:

```json
{
  "mcpServers": {
    "codebase-search": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "C:\\absolute\\path\\to\\search-codebase",
        "codebase-search"
      ],
      "env": {
        "CODEBASE_SEARCH_PROJECT_ROOT": "C:\\absolute\\path\\to\\your\\project"
      }
    }
  }
}
```

Restart VS Code after saving. Confirm `codebase-search` is connected and lists
the `project`, `search`, `inspect`, `index`, `job`, and `diagnostics` tools.

## Run the server directly

From the project directory, set `CODEBASE_SEARCH_PROJECT_ROOT` to the target
repository and run:

```powershell
uv run codebase-search
```

The server provides bounded read-only search and source inspection. Indexing
is approval-gated and project-scoped. Planning, synchronization, and resumed
jobs use shared application services with the CLI.

## TDD alignment

The implementation retains the TDD's compact six-tool MCP design, centralized
SQLite metadata and job state, Chroma vector storage, incremental indexing,
filesystem source-of-truth retrieval, and OpenAI-compatible embeddings.
SQLite FTS5 now supplies lexical and hybrid search support, CLI indexing uses
the same centralized project indexes as MCP indexing, and approval tokens are
short-lived, random, single-use, and stored only by hash.

## Test against the local LM Studio model

Run the small 10-scenario tool-call harness when LM Studio is available:

```powershell
$env:CODEBASE_SEARCH_LLM_MODEL = "qwen_qwen3.5-9b"
uv run python scripts\llm_tool_harness.py
```

Set `CODEBASE_SEARCH_LLM_BASE_URL` to override the default
`http://127.0.0.1:1234/v1`. The harness reports success rate, tool-call count,
invalid calls, repeated calls, retrieved tokens, and final answers.

## Benchmarks and reliability reports

Run the reproducible benchmark scripts:

```powershell
uv run python scripts\retrieval_benchmark.py
uv run python scripts\performance_benchmark.py
uv run python scripts\language_analysis.py
```

Reports are written to `retrieval_benchmark_report.json`,
`performance_benchmark_report.json`, and `language_analysis_report.json` by
default.

Priority 1 findings:
- Centralized indexing stages Chroma writes before publication.
- A publication journal reconciles interrupted active-index changes.
- The previous active collection remains usable when embedding fails.
- SQLite checkpoint records persist completed batch progress.

Priority 2 findings:
- The synthetic benchmark measured 0.875 Recall@5 and 0.625 MRR for semantic
  retrieval and 0.875 Recall@5 for hybrid retrieval.
- Lexical retrieval measured 0.375 Recall@5.
- A 0.15 semantic relevance floor removed negative and stale results.

Priority 3 findings:
- The 20-chunk baseline required about 18.2 seconds for embedding.
- Embedding throughput was about 1.1 chunks/second with the configured service.
- Semantic search measured approximately 3-5 ms.
- Lexical search measured approximately 3-4 ms.
- Incremental planning detected one changed file in about 10 ms.
- The provider currently sends one text per request, so batch-size evaluation
  remains deferred until a batched embedding adapter is implemented.

Priority 4 findings:
- Python remains the primary structural language in the current workspace.
- Dependency-free JS/TS structural chunking was added for functions, arrow
  functions, and classes.
- Tree-sitter remains deferred until registered repositories demonstrate a
  need beyond the implemented JS/TS and existing Python parsers.
