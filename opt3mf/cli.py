"""Command-line interface for opt3mf."""

from __future__ import annotations

import argparse
import os
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from xml.etree import ElementTree as ET

from . import __version__, gcode as motion
from .search import GOAL_PRESETS
from .diagnose import cmd_diagnose
from .verify import cmd_verify


def _validate_optimize_options(parser, args):
    if args.jobs < 1:
        parser.error("--jobs must be a positive integer")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="opt3mf", description="Optimize Bambu Studio projects.")
    ap.add_argument("--version", action="version", version=f"opt3mf {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "optimize", help="slice candidate settings and export the best verified result",
        usage="%(prog)s INPUT [-o OUTPUT] [--goal GOAL | --yolo] [--budget N] [options]",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples\n"
            "  opt3mf optimize part.3mf --goal fast\n"
            "  opt3mf optimize part.3mf --yolo\n"
            "  opt3mf optimize part.3mf --baseline-output original.3mf"
        ),
    )
    p.add_argument("input", type=Path, metavar="INPUT", help="project or mesh to optimize")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--goal", choices=sorted(GOAL_PRESETS), help="optimization goal (default: balanced)")
    mode.add_argument("--yolo", action="store_true", help="search for lower print time and higher modeled capacity")
    p.add_argument("--budget", type=int, metavar="N",
                   help="budget for baseline slices, candidate evaluations, and verification. Cached candidates count. "
                        "Defaults to 30 for ordinary goals and 200 for YOLO")
    p.add_argument("-o", "--output", type=Path,
                   help="editable .3mf destination (ordinary goals also support raw .gcode). "
                        "Default: an uppercase goal suffix beside the input, e.g. part_BALANCED.3mf")
    p.add_argument("--slicer", choices=("bambu", "orca"), default="bambu", help="slicer CLI (default: bambu)")
    p.add_argument("--plate", type=int, default=1, metavar="N", help="plate to optimize (default: 1)")
    p.add_argument("--printer", help="target printer preset (default A1 mini 0.4 for YOLO and geometry imports, embedded printer for other native projects)")
    advanced = p.add_argument_group("Advanced search")
    advanced.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                          help="parallel candidate workers (default: up to 8 CPUs; use 1 for serial)")
    advanced.add_argument("--experimental-toolpaths", action="store_true",
                   help="try custom toolpaths on finalists")
    advanced.add_argument("--no-optimize-inner-walls", dest="optimize_inner_walls", action="store_false",
                          default=None, help="disable automatic inner-wall replay")
    advanced.add_argument("--allow-reorient", action="store_true",
                   help="redundant: YOLO tries eligible orientations automatically in every mode")
    regions = p.add_argument_group(
        "Regional settings",
        "Automatic by default. Regional trials are eligible with at least six\n"
        "search slices left after baseline and export reserves, or with an\n"
        "explicit surface error target.",
    )
    regions.add_argument("--surface-error-mm", type=float,
                         help="maximum modeled cusp error for adaptive layers in mm (default: each face's stock error)")
    paired = p.add_argument_group("Paired prints")
    paired.add_argument("--machine", help="printer label recorded in exported provenance")
    paired.add_argument("--baseline-output", type=Path, help="save a matched baseline project for a paired print")
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("verify", help="verify an editable project, sliced package, or exported G-code checksum")
    p.add_argument("project", type=Path)
    p.add_argument("--plate", type=int, help="verify only the selected plate")
    p.add_argument("--fresh-only", action="store_true",
                   help="slice an editable project without checking its provenance")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("diagnose", help="inspect a project or analyze a slice")
    p.add_argument("project", type=Path)
    p.add_argument("--json", action="store_true", help="show the full project summary as JSON")
    p.add_argument("--slice", action="store_true", help="measure motion and local deposition timing")
    p.add_argument("--plate", type=int, help="analyze the selected plate (default 1)")
    p.set_defaults(func=cmd_diagnose)

    return ap


def cmd_optimize(args: argparse.Namespace) -> int:
    if args.slicer == "orca":
        if args.experimental_toolpaths:
            raise ValueError("--experimental-toolpaths requires Bambu Studio")
        args.optimize_inner_walls = False
    args.goal = "yolo" if args.yolo else (args.goal or "balanced")
    from .yolo import optimize
    return optimize(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "optimize":
            _validate_optimize_options(parser, args)
            from . import quality, geometry_checks, section_scoring

            suffixes = tuple(EXTENSION_SUFFIXES)
            modules = (motion, quality, geometry_checks, section_scoring)
            if (section_scoring.integrate is None or section_scoring._contacts is None
                    or any(not module.__file__.endswith(suffixes) for module in modules)):
                print("[INFO] Native extensions missing. Build with `python -m pip install -e .`", file=sys.stderr)
            elif any((source := Path(module.__file__).parent
                      / f"{module.__name__.rsplit('.', 1)[-1]}.py").exists()
                     and source.stat().st_mtime > Path(module.__file__).stat().st_mtime
                     for module in modules):
                print("[WARN] Native extensions are older than their sources. "
                      "Rebuild with `python -m pip install -e .`", file=sys.stderr)
        return int(args.func(args))
    except (OSError, ValueError, ET.ParseError, NotImplementedError, RuntimeError) as e:
        print(f"opt3mf: {e}", file=sys.stderr)
        return 2
