import argparse
import os

from .config import get_storage_root
from .config import get_project_index_dir
from .indexer import build_index, prepare_index
from .registry import list_projects, register_project, resolve_project


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="codebase-search")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    discover = sub.add_parser("discover")
    discover.add_argument("path")
    discover.add_argument("--name")
    sub.add_parser("list")
    plan = sub.add_parser("plan")
    plan.add_argument("project")
    plan.add_argument("--full", action="store_true")
    index = sub.add_parser("index")
    index.add_argument("project")
    index.add_argument("--yes", action="store_true")
    update = sub.add_parser("update")
    update.add_argument("project")
    update.add_argument("--yes", action="store_true")
    sub.add_parser("doctor")
    sub.add_parser("version")
    args = parser.parse_args(argv)

    if args.command == "init":
        os.makedirs(os.path.join(get_storage_root(), "config"), exist_ok=True)
        os.makedirs(os.path.join(get_storage_root(), "indexes"), exist_ok=True)
        os.makedirs(os.path.join(get_storage_root(), "registry"), exist_ok=True)
        print(f"Initialized {get_storage_root()}")
        return 0
    if args.command == "discover":
        try:
            p = register_project(args.path, args.name)
            print(f"Registered {p.name}: {p.root}")
            return 0
        except ValueError as exc:
            print(str(exc))
            return 1
    if args.command == "list":
        for p in list_projects():
            print(f"{p.id}\t{p.name}\t{p.status}\t{p.root}")
        return 0
    if args.command == "doctor":
        print(f"Storage: {get_storage_root()}")
        print("Status: OK")
        return 0
    if args.command == "version":
        print("codebase-search 0.2.0")
        return 0
    if args.command in {"index", "update"}:
        p = resolve_project(args.project)
        if p is None:
            print("Project not found or ambiguous.")
            return 1
        if not args.yes:
            print("Explicit approval is required. Re-run with --yes.")
            return 2
        plan_result = prepare_index(p.root, get_project_index_dir(p.id))
        if not plan_result.changed_files and not plan_result.deleted_files:
            print("No changes since last index — nothing to do.")
            return 0
        try:
            build_index(
                p.root,
                plan_result,
                show_progress=True,
                index_dir=get_project_index_dir(p.id),
            )
            return 0
        except Exception as exc:
            print(str(exc))
            return 1
    if args.command == "plan":
        p = resolve_project(args.project)
        if p is None:
            print("Project not found or ambiguous.")
            return 1
        from .indexer import prepare_index
        plan_result = prepare_index(p.root)
        print(
            f"Changed files: {len(plan_result.changed_files)}; "
            f"deleted files: {len(plan_result.deleted_files)}; "
            f"chunks: {plan_result.total_chunks}; "
            f"mode: {'full' if args.full else 'incremental'}"
        )
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
