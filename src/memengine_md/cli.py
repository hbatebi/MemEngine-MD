from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from importlib import resources
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from . import __version__
from .compare import compare_results
from .config import engine_argv, load_yaml
from .data import DEFAULT_DATA_ROOT, install_local
from .validation import validate_config


def _run_engine(argv: list[str]) -> None:
    from . import engine
    old = sys.argv[:]
    try:
        sys.argv = ["memengine-md engine", *argv]
        engine.main()
    finally:
        sys.argv = old


def cmd_validate(args: argparse.Namespace) -> int:
    config, path = load_yaml(args.config)
    report = validate_config(config, path)
    print(json.dumps(report, indent=2))
    return 1 if report["errors"] else 0


def cmd_run(args: argparse.Namespace) -> int:
    config, path = load_yaml(args.config)
    report = validate_config(config, path)
    if report["errors"]:
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 2
    if report["warnings"]:
        for warning in report["warnings"]:
            print(f"[warning] {warning}")
    _run_engine(engine_argv(config, path))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    project, project_path = load_yaml(args.project)
    systems = project.get("systems", [])
    if not systems:
        raise ValueError("Batch project must contain a non-empty 'systems' list")
    for system in systems:
        p = Path(system)
        if not p.is_absolute():
            p = project_path.parent / p
        print(f"\n=== Running {p} ===")
        code = cmd_run(argparse.Namespace(config=str(p)))
        if code and not args.keep_going:
            return code
    return 0


def _examples_root() -> Path:
    return Path(resources.files("memengine_md") / "resources" / "examples")


def cmd_example_copy(args: argparse.Namespace) -> int:
    source = _examples_root() / args.name
    if not source.exists():
        raise FileNotFoundError(f"Unknown example '{args.name}'. Available: minimal, a2a_zm241385_quick")
    dest = Path(args.destination).expanduser().resolve()
    if dest.exists():
        if not args.force:
            raise FileExistsError(f"Destination exists: {dest}; use --force to replace")
        shutil.rmtree(dest)
    shutil.copytree(source, dest)
    print(dest)
    return 0


def cmd_example_run(args: argparse.Namespace) -> int:
    source_dir = _examples_root() / args.name
    if not source_dir.exists():
        raise FileNotFoundError(source_dir)

    # Never write outputs into site-packages. Copy the complete example into a
    # user-writable working directory and run the copied configuration there.
    if args.workdir:
        workdir = Path(args.workdir).expanduser().resolve()
    else:
        workdir = (Path.cwd() / f"memengine-md-example-{args.name}").resolve()
    if workdir.exists():
        if not args.force:
            raise FileExistsError(
                f"Example work directory exists: {workdir}; use --force or --workdir"
            )
        shutil.rmtree(workdir)
    shutil.copytree(source_dir, workdir)
    print(f"Example copied to: {workdir}")
    return cmd_run(argparse.Namespace(config=str(workdir / "config.yaml")))


def cmd_data_install(args: argparse.Namespace) -> int:
    dest = install_local(args.archive, args.dataset_name, args.root)
    print(f"Installed dataset at: {dest}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    csv_path, fig_path = compare_results(args.results, args.output)
    print(csv_path)
    print(fig_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memengine-md",
        description="Memory-resolved friction and MFPT analysis from umbrella sampling.",
    )
    parser.add_argument("--version", action="version", version=f"MemEngine-MD {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="Validate inputs and sampling before an expensive run")
    p.add_argument("config")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="Run one YAML-configured analysis")
    p.add_argument("config")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("batch", help="Run multiple system configurations")
    p.add_argument("project")
    p.add_argument("--keep-going", action="store_true")
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("compare", help="Compare completed MemEngine-MD result directories")
    p.add_argument("results", nargs="+")
    p.add_argument("--output", default="comparison")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("engine", help="Use the complete low-level legacy-compatible CLI")
    p.add_argument("engine_args", nargs=argparse.REMAINDER)
    p.set_defaults(func=lambda a: (_run_engine(a.engine_args) or 0))

    p_ex = sub.add_parser("example", help="Copy or run packaged examples")
    ex_sub = p_ex.add_subparsers(dest="example_command", required=True)
    p = ex_sub.add_parser("copy")
    p.add_argument("name")
    p.add_argument("destination")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_example_copy)
    p = ex_sub.add_parser("run")
    p.add_argument("name", choices=["minimal", "a2a_zm241385_quick"])
    p.add_argument("--workdir", default=None,
                   help="Writable directory for the copied example and its outputs")
    p.add_argument("--force", action="store_true",
                   help="Replace an existing example work directory")
    p.set_defaults(func=cmd_example_run)

    p_data = sub.add_parser("data", help="Manage external trajectory datasets")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    p = data_sub.add_parser("install-local", help="Install a local ZIP dataset into the MemEngine-MD cache")
    p.add_argument("archive")
    p.add_argument("--dataset-name", default="a2a-wt-quick")
    p.add_argument("--root", default=None)
    p.set_defaults(func=cmd_data_install)
    p = data_sub.add_parser("path", help="Print the default external data directory")
    p.set_defaults(func=lambda a: (print(DEFAULT_DATA_ROOT) or 0))
    return parser


def main() -> None:
    # The low-level scientific engine exposes many options. Bypass the wrapper
    # parser so flags such as --pmf and --pullx pass through unchanged.
    if len(sys.argv) > 1 and sys.argv[1] == "engine":
        _run_engine(sys.argv[2:])
        raise SystemExit(0)
    parser = build_parser()
    args = parser.parse_args()
    try:
        code = int(args.func(args) or 0)
    except Exception as exc:
        parser.exit(2, f"memengine-md: error: {exc}\n")
    raise SystemExit(code)
