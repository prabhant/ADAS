#!/usr/bin/env python3
"""CLI for inspecting discovered ADAS agents and building the D3.js Design Explorer.

Examples:
    python -m visualization list --selected-only
    python -m visualization inspect pdr_qwen3.5-27b_a:28 --format summary
    python -m visualization inspect pdr_qwen3.5-27b_a:28 --format svg -o /tmp/drop_winner.svg
    python -m visualization build --output adas-design-explorer.html
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from .render import (
    build_explorer_html,
    inspect_design,
    load_archive_file,
    load_discovered_agents,
)

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_ERROR = 2

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool = False) -> None:
    """Configure logging based on verbosity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m visualization",
        description="Inspect and visualise ADAS discovered agent architectures.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_p = subparsers.add_parser("list", help="List discovered and seed agent designs.")
    list_p.add_argument("--experiment", type=str, help="Filter by experiment id (e.g. mmlu, mgsm, drop, arc, copilot-haiku).")
    list_p.add_argument("--designer", type=str, help="Filter by designer key (e.g. qwen27, oss120, haiku, luna).")
    list_p.add_argument("--selected-only", action="store_true", help="Only show validation-selected winners per cell.")
    list_p.add_argument("--motif", type=str, help="Filter by motif name (e.g. majority_voting, critic_loop, routing).")
    list_p.add_argument("--archive", type=Path, help="List designs from a specific archive .json or .py file instead.")
    list_p.add_argument("--limit", type=int, default=60, help="Maximum rows to print (default: 60).")

    insp_p = subparsers.add_parser("inspect", help="Inspect or export a single agent design.")
    insp_p.add_argument("target", type=str, help="Design ID, cell[:gen], design name, archive .json, or .py file.")
    insp_p.add_argument("--generation", type=str, help="Generation number or 'initial' when target is a cell or archive.")
    insp_p.add_argument("--index", type=int, help="0-based index when target is an archive file.")
    insp_p.add_argument(
        "--format",
        choices=("summary", "svg", "mermaid", "dot", "json", "html"),
        default="summary",
        help="Output representation format.",
    )
    insp_p.add_argument("--runtime", action="store_true", help="Prefer runtime call-log graph when available.")
    insp_p.add_argument("--direction", choices=("LR", "TB"), default="LR", help="Diagram layout direction.")
    insp_p.add_argument("-o", "--output", type=Path, help="Write output to file instead of stdout.")

    build_p = subparsers.add_parser("build", help="Build the standalone offline D3.js Design Explorer HTML page.")
    build_p.add_argument("-o", "--output", type=Path, help="Destination HTML path (defaults to adas-design-explorer.html).")
    build_p.add_argument(
        "--archive",
        type=Path,
        action="append",
        default=[],
        help="Additional ADAS archive .json or .py file(s) to bundle into the explorer.",
    )

    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    records = load_archive_file(args.archive) if args.archive else load_discovered_agents()
    if args.experiment:
        records = [r for r in records if r.get("experiment") == args.experiment]
    if args.designer:
        records = [r for r in records if r.get("designer") == args.designer]
    if args.selected_only:
        records = [r for r in records if r.get("selected")]
    if args.motif:
        records = [r for r in records if args.motif in (r.get("motifs") or ())]

    print(f"{'ID':<38} {'EXP':<14} {'DESIGNER':<9} {'GEN':<6} {'VAL':>6} {'TEST':>6}  {'NAME'}")
    print("-" * 112)
    for rec in records[: args.limit]:
        gen = str(rec.get("generation") if rec.get("generation") is not None else "-")
        if rec.get("selected"):
            gen += "*"
        val = f"{rec['validation']:.1f}" if rec.get("validation") is not None else "-"
        tst = f"{rec['test']:.1f}" if rec.get("test") is not None else "-"
        print(
            f"{str(rec['id'])[:37]:<38} {str(rec.get('experiment') or '-')[:13]:<14} "
            f"{str(rec.get('designer') or '-')[:8]:<9} {gen:<6} {val:>6} {tst:>6}  {rec.get('name') or ''}"
        )
    if len(records) > args.limit:
        print(f"... ({len(records) - args.limit} more; pass --limit to show all {len(records)} matching designs)")
    else:
        print(f"Total: {len(records)} design(s)")
    return EXIT_SUCCESS


def _cmd_inspect(args: argparse.Namespace) -> int:
    gen: int | str | None = args.generation
    if isinstance(gen, str) and gen.isdigit():
        gen = int(gen)
    report = inspect_design(args.target, generation=gen, index=args.index)

    fmt = args.format
    if fmt == "summary":
        rendered = report.summary()
    elif fmt == "svg":
        rendered = report.to_svg(use_runtime=args.runtime, direction=args.direction)
    elif fmt == "mermaid":
        md_dir = "TD" if args.direction == "TB" else "LR"
        rendered = report.to_mermaid(use_runtime=args.runtime, direction=md_dir)
    elif fmt == "dot":
        rendered = report.to_dot(use_runtime=args.runtime)
    elif fmt == "json":
        rendered = json.dumps(report.to_dict(), indent=2)
    elif fmt == "html":
        rendered = report.to_html()
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {fmt} visualization for '{report.name}' to {args.output}")
    else:
        print(rendered)
    return EXIT_SUCCESS


def _cmd_build(args: argparse.Namespace) -> int:
    built = build_explorer_html(output=args.output, extra_archives=args.archive)
    print(f"Built standalone D3.js explorer: {built} ({built.stat().st_size:,} bytes)")
    return EXIT_SUCCESS


def run(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    if args.command == "list":
        return _cmd_list(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "build":
        return _cmd_build(args)
    return EXIT_ERROR


def main() -> int:
    """Main entry point with standard signal and error handling."""
    try:
        return run()
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130
    except BrokenPipeError:
        sys.stderr.close()
        return EXIT_FAILURE
    except (FileNotFoundError, LookupError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
