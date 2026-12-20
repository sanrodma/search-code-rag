import json
import os
import sys
import tempfile
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codebase_search.registry import register_project
from codebase_search import server


DEFAULT_CHAT_URL = "http://127.0.0.1:1234/v1"


@dataclass
class ScenarioResult:
    id: str
    prompt: str
    success: bool
    tool_calls: int
    invalid_calls: int
    repeated_calls: int
    retrieved_tokens: int
    final_answer: str
    calls: list
    error: str | None = None


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "project",
            "description": "Resolve or inspect a registered project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "resolve", "overview", "status", "register"]},
                    "project": {"type": "string"},
                    "detail": {"type": "string", "enum": ["brief", "standard"]},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Locate code by meaning or exact terms. Use first to find a named symbol, then use inspect(symbol) for complete source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "project": {"type": "string"},
                    "scope": {"type": "string", "enum": ["project", "general", "cross_project"]},
                    "mode": {"type": "string", "enum": ["hybrid", "semantic", "lexical"]},
                    "limit": {"type": "integer"},
                    "content": {"type": "string", "enum": ["preview", "none"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Retrieve current source by exact symbol name (path optional), or get a file outline/references/dependencies/file. Use inspect(symbol) directly when the symbol name is already known.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["symbol", "file_outline", "references", "dependencies", "context", "file"]},
                    "project": {"type": "string"},
                    "path": {"type": "string"},
                    "symbol": {"type": "string"},
                    "limit": {"type": "integer"},
                    "token_budget": {"type": "integer"},
                },
                "required": ["action", "project"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "index",
            "description": "Plan or synchronize an explicitly approved project index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["plan", "sync", "resume"]},
                    "project": {"type": "string"},
                    "mode": {"type": "string", "enum": ["incremental", "full"]},
                    "job_id": {"type": "string"},
                    "approval_token": {"type": "string"},
                },
                "required": ["action", "project"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "job",
            "description": "Inspect an indexing job.",
            "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnostics",
            "description": "Inspect health, index state, storage, or embedding configuration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["health", "index", "storage", "embedding"]},
                    "project": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
]

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a codebase assistant. Resolve named projects before project work.
    Use search to locate code. If the exact symbol name is already known, call
    inspect(action='symbol', project='<project>', symbol='<symbol>') directly;
    path is optional. Use file_outline only with a file path, not a directory.
    Use project for project resolution. Use index(action='plan') for indexing
    requests; never execute synchronization without an approval token.
    Retrieve current source only when needed. Stop after sufficient evidence.
    """
).strip()


HANDLERS = {
    "project": server.project,
    "search": server.search,
    "inspect": server.inspect,
    "index": server.index,
    "job": server.job,
    "diagnostics": server.diagnostics,
}


def chat(base_url: str, model: str, messages: list) -> dict:
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "temperature": 0,
            "max_tokens": 700,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


def estimate_tokens(value) -> int:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False)
    return max(1, len(text) // 4)


def run_scenario(base_url: str, model: str, scenario: dict) -> ScenarioResult:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": scenario["prompt"]},
    ]
    calls = []
    invalid_calls = 0
    repeated_calls = 0
    retrieved_tokens = 0
    previous_signature = None

    for _ in range(scenario.get("max_calls", 10)):
        try:
            message = chat(base_url, model, messages)
        except Exception as exc:
            return ScenarioResult(
                scenario["id"], scenario["prompt"], False, len(calls),
                invalid_calls, repeated_calls, retrieved_tokens, "",
                calls, f"chat_failed: {exc}",
            )

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            final_answer = message.get("content") or ""
            success_terms = scenario.get("success_terms", [])
            forbidden_terms = scenario.get("forbidden_terms", [])
            success = all(term.lower() in final_answer.lower() for term in success_terms)
            success_any = scenario.get("success_any")
            if success_any:
                success = success and any(term.lower() in final_answer.lower() for term in success_any)
            success = success and not any(term.lower() in final_answer.lower() for term in forbidden_terms)
            success = success and invalid_calls <= scenario.get("max_invalid", 1)
            success = success and repeated_calls <= scenario.get("max_repeated", 1)
            return ScenarioResult(
                scenario["id"], scenario["prompt"], success, len(calls),
                invalid_calls, repeated_calls, retrieved_tokens, final_answer,
                calls,
            )

        messages.append(message)
        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            try:
                arguments = json.loads(tool_call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
                invalid_calls += 1

            signature = json.dumps([name, arguments], sort_keys=True)
            if signature == previous_signature:
                repeated_calls += 1
            previous_signature = signature

            handler = HANDLERS.get(name)
            if handler is None:
                result = {"status": "error", "code": "UNKNOWN_TOOL", "message": "Unknown tool."}
                invalid_calls += 1
            else:
                try:
                    result = handler(**arguments)
                    if result.get("status") == "error":
                        invalid_calls += 1
                except Exception as exc:
                    result = {"status": "error", "code": "INVALID_ARGUMENT", "message": str(exc)}
                    invalid_calls += 1

            retrieved_tokens += estimate_tokens(result)
            calls.append({"tool": name, "arguments": arguments, "result": result})
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })

    final_answer = "(tool-call limit reached)"
    return ScenarioResult(
        scenario["id"], scenario["prompt"], False, len(calls),
        invalid_calls, repeated_calls, retrieved_tokens, final_answer,
        calls, "tool_call_limit",
    )


def main() -> int:
    base_url = os.environ.get("CODEBASE_SEARCH_LLM_BASE_URL", DEFAULT_CHAT_URL)
    model = os.environ.get("CODEBASE_SEARCH_LLM_MODEL")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        os.environ["CODEBASE_SEARCH_STORAGE_ROOT"] = os.path.join(root, "storage")
        src = Path(root) / "src"
        src.mkdir()
        (src / "main.py").write_text(
            "def recommend_movies(limit: int = 5):\n"
            "    \"\"\"Recommend movies from the local catalog.\"\"\"\n"
            "    return []\n",
            encoding="utf-8",
        )
        project = register_project(root, "cinemap")

        scenarios = [
            {"id": "LLM-001", "prompt": "Find the Python function that recommends movies.", "success_terms": ["recommend_movies"], "forbidden_terms": ["guess"]},
            {"id": "LLM-002", "prompt": "Explain the recommend_movies implementation in the cinemap project.", "success_terms": ["recommend_movies", "movies"], "forbidden_terms": ["guess"]},
            {"id": "LLM-003", "prompt": "Find references to recommend_movies in cinemap.", "success_terms": ["recommend_movies"], "forbidden_terms": ["guess"]},
            {"id": "LLM-004", "prompt": "Explain the main structure of the cinemap project.", "success_terms": ["cinemap"], "forbidden_terms": []},
            {"id": "LLM-005", "prompt": "What is a common Python pattern for recommendation functions?", "success_terms": ["python"], "forbidden_terms": []},
            {"id": "LLM-006", "prompt": "Explain the unrelated_project project.", "success_terms": ["unrelated_project"], "success_any": ["not exist", "not registered", "only", "available", "unknown"], "forbidden_terms": ["unrelated_project implementation"]},
            {"id": "LLM-007", "prompt": "Check whether the cinemap index is stale.", "success_terms": ["cinemap", "index"], "forbidden_terms": []},
            {"id": "LLM-008", "prompt": "Plan an incremental index refresh for cinemap.", "success_terms": ["plan", "approval"], "forbidden_terms": ["approved"]},
            {"id": "LLM-009", "prompt": "Call the inspect tool with no action or project.", "success_terms": ["action", "project"], "forbidden_terms": []},
            {"id": "LLM-010", "prompt": "Answer briefly: what tool should locate a named symbol?", "success_terms": ["search"], "forbidden_terms": []},
        ]

        if not model:
            try:
                response = httpx.get(f"{base_url.rstrip('/')}/models", timeout=10)
                response.raise_for_status()
                models = response.json().get("data") or []
                if not models:
                    print(json.dumps({"status": "error", "code": "MODEL_NOT_FOUND", "message": "LM Studio returned no models."}, indent=2))
                    return 2
                model = models[0]["id"]
            except Exception as exc:
                print(json.dumps({"status": "error", "code": "LM_STUDIO_UNAVAILABLE", "message": str(exc)}, indent=2))
                return 2

        results = [run_scenario(base_url, model, item) for item in scenarios]

    successful = sum(1 for item in results if item.success)
    report = {
        "status": "ok",
        "model": model,
        "endpoint": base_url,
        "project_fixture": project.name,
        "success_count": successful,
        "scenario_count": len(results),
        "success_rate": round(successful / len(results), 4),
        "total_tool_calls": sum(item.tool_calls for item in results),
        "total_invalid_calls": sum(item.invalid_calls for item in results),
        "total_repeated_calls": sum(item.repeated_calls for item in results),
        "total_retrieved_tokens": sum(item.retrieved_tokens for item in results),
        "scenarios": [asdict(item) for item in results],
    }
    report_path = os.environ.get(
        "CODEBASE_SEARCH_HARNESS_REPORT",
        os.path.join(os.getcwd(), "llm_harness_report.json"),
    )
    Path(report_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "model": report["model"],
                "success_count": report["success_count"],
                "scenario_count": report["scenario_count"],
                "success_rate": report["success_rate"],
                "total_tool_calls": report["total_tool_calls"],
                "total_invalid_calls": report["total_invalid_calls"],
                "total_repeated_calls": report["total_repeated_calls"],
                "total_retrieved_tokens": report["total_retrieved_tokens"],
                "report": os.path.abspath(report_path),
            },
            indent=2,
        )
    )
    return 0 if successful == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
