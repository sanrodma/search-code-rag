import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codebase_search.registry import list_projects


EXTENSION_LANGUAGE = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".c": "C",
    ".cpp": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".rs": "Rust",
    ".php": "PHP",
    ".rb": "Ruby",
    ".kt": "Kotlin",
    ".swift": "Swift",
    ".sql": "SQL",
    ".ps1": "PowerShell",
    ".sh": "Shell",
    ".html": "HTML",
    ".css": "CSS",
    ".md": "Markdown",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".toml": "TOML",
    ".xml": "XML",
}


def analyze_project(root: str) -> Counter:
    counts = Counter()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames
            if name not in {".git", ".venv", "venv", "node_modules", "dist", "build"}
        ]
        for filename in filenames:
            extension = os.path.splitext(filename)[1].lower()
            language = EXTENSION_LANGUAGE.get(extension)
            if language:
                counts[language] += 1
    return counts


def main() -> int:
    totals = Counter()
    projects = []
    for project in list_projects():
        if not os.path.isdir(project.root):
            continue
        counts = analyze_project(project.root)
        totals.update(counts)
        projects.append({
            "project": project.name,
            "root": project.root,
            "languages": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
        })
    report = {
        "status": "ok",
        "project_count": len(projects),
        "language_totals": dict(sorted(totals.items(), key=lambda item: (-item[1], item[0]))),
        "projects": projects,
        "recommendation": (
            "Python remains the highest-value structural parser."
            if totals.get("Python", 0) >= totals.get("JavaScript", 0) + totals.get("TypeScript", 0)
            else "JavaScript/TypeScript are the highest-value structural parser expansion."
        ),
    }
    report_path = os.environ.get(
        "CODEBASE_SEARCH_LANGUAGE_REPORT",
        os.path.join(os.getcwd(), "language_analysis_report.json"),
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
