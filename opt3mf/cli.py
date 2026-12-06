"""Command-line interface for opt3mf."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import tempfile
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from xml.etree import ElementTree as ET

from . import __version__, gcode as motion
from .print_log import cmd_log
from .runtime import cpu_pool, run_stats
from .slicer import parallel_slices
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
    mode.add_argument("--goal", choices=sorted((*GOAL_PRESETS, "all")), help="optimization goal (default: balanced)")
    mode.add_argument("--yolo", action="store_true", help="search for lower print time and higher modeled capacity")
    p.add_argument("--budget", type=int, metavar="N",
                   help="budget for baseline slices, candidate evaluations, and verification. Cached candidates count. "
                        "Defaults to 30 for one goal, 65 for all, and 200 for YOLO")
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
                   help="enable orientation trials for other supported ordinary goals (automatic for Strong). "
                        "YOLO tries eligible orientations automatically")
    regions = p.add_argument_group(
        "Regional settings",
        "Automatic by default. Regional trials are eligible with at least six\n"
        "search slices left after baseline and export reserves, or with an\n"
        "explicit surface error target.",
    )
    regions.add_argument("--surface-error-mm", type=float,
                         help="maximum modeled cusp error for adaptive layers in mm (default: each face's stock error)")
    paired = p.add_argument_group("Calibration and paired prints")
    paired.add_argument("--machine", help="physical printer ID used in the print log")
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
    p.add_argument("--revisit-seconds", type=float, help="time window for nearby extrusion passes in seconds (default 1.0)")
    p.add_argument("--routing", action="store_true", help="classify whole-job travel, interruptions and service time")
    p.add_argument("--revisit-radius-mm", type=float, help="distance for nearby extrusion passes in mm (default 0.8)")
    p.set_defaults(func=cmd_diagnose)

    p = sub.add_parser("log", help="record a finished print's real time, weight, and issues")
    p.add_argument("project", type=Path, nargs="?", default=None, help="path to .3mf (omit with --calibrate)")
    p.add_argument("--plate", type=int, default=1)
    p.add_argument("--time", type=float, help="real print duration (seconds, including fractions)")
    p.add_argument("--grams", type=float, help="finished part weight on scale")
    p.add_argument("--total-grams", type=float, help="total filament consumed, including purge and supports")
    p.add_argument("--failure-load-n", type=float, help="peak failure load in newtons")
    p.add_argument("--machine", help="physical printer ID used for calibration")
    p.add_argument("--outcome", choices=["ok", "partial", "failed"], default="ok")
    p.add_argument("--issue", action="append", default=[])
    p.add_argument("--defect-location", action="append", default=[], help="location for the corresponding --issue")
    p.add_argument("--confirmed-knob", help="record the setting confirmed to cause a defect in paired prints")
    p.add_argument("--nozzle-temp", type=float, help="actual printing nozzle temperature in °C")
    p.add_argument("--bed-temp", type=float, help="actual printing bed temperature in °C")
    p.add_argument("--printer", default=None, help="printer name")
    p.add_argument("--nozzle", default=None, help="nozzle diameter")
    p.add_argument("--filament", default=None, help="filament name")
    p.add_argument("--dimensions", default=None, help="measured part size WxDxH in mm")
    p.add_argument("--note", default="", help="free-form note")
    p.add_argument("--calibrate", action="store_true", help="show calibration from logged prints")
    p.set_defaults(func=cmd_log)

    return ap


def cmd_optimize(args: argparse.Namespace) -> int:
    jobs = args.jobs
    if args.slicer == "orca":
        if args.experimental_toolpaths:
            raise ValueError("--experimental-toolpaths requires Bambu Studio")
        args.optimize_inner_walls = False
    if args.yolo:
        from .yolo import optimize
        return optimize(args)
    from . import optimize as ordinary

    args.goal = args.goal or "balanced"
    token = run_stats.set({"runtime": {}, "geometry": OrderedDict(), "rejections": Counter()})
    try:
        if jobs == 1:
            return ordinary._cmd_optimize(args)
        workers = min(jobs, max(1, args.budget or 65))
        assessments = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        with tempfile.TemporaryDirectory(prefix="opt3mf-assessment-") as scratch, \
                assessments as assessment_pool, parallel_slices(workers) as (pool, processes):
            cpu_token = cpu_pool.set(assessment_pool)
            try:
                return ordinary._cmd_optimize(args, pool=pool, processes=processes, assessment_pool=assessment_pool,
                                              assessment_context=Path(scratch) / "baseline")
            finally:
                cpu_pool.reset(cpu_token)
    finally:
        run_stats.reset(token)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "optimize":
            _validate_optimize_options(parser, args)
            from . import quality, geometry_checks, section_scoring

            suffixes = tuple(EXTENSION_SUFFIXES)
            if (section_scoring.integrate is None or section_scoring._contacts is None
                    or any(not module.__file__.endswith(suffixes)
                           for module in (motion, quality, geometry_checks, section_scoring))):
                print("[INFO] Native extensions missing. Build with `python -m pip install -e .`", file=sys.stderr)
        return int(args.func(args))
    except (OSError, ValueError, ET.ParseError, NotImplementedError, RuntimeError) as e:
        print(f"opt3mf: {e}", file=sys.stderr)
        return 2
