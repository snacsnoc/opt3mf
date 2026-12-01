"""Inspect projects and report sliced motion."""

from __future__ import annotations

import argparse
import json
import math
import sys

from . import gcode as motion, slicer
from .gcode import RevisitSampleLimit, _slow_down_layer_time
from .project import A1_MINI_DEFAULTS, Project
from .project_input import with_legacy_filament_indices


def cmd_diagnose(args: argparse.Namespace) -> int:
    for option, value in (("--revisit-seconds", args.revisit_seconds), ("--revisit-radius-mm", args.revisit_radius_mm)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{option} must be positive and finite")
    revisit_requested = args.revisit_seconds is not None or args.revisit_radius_mm is not None
    project = Project(args.project)
    if not (args.slice or args.routing or args.plate is not None or revisit_requested):
        return _print_project_summary(project, args.json)
    args.plate = 1 if args.plate is None else args.plate
    if project.kind == "bambu_3mf":
        project = with_legacy_filament_indices(project)
    data = (project.bootstrap_stl(**A1_MINI_DEFAULTS) if project.kind == "stl"
            else project.bootstrap_3mf(**A1_MINI_DEFAULTS) if project.kind == "geometry_3mf" else project.data)

    result = slicer.slice_bytes(data, args.plate)
    if issues := slicer.slice_issues(result, result.warning):
        raise RuntimeError(f"diagnostics failed on plate {args.plate}: " + ", ".join(issues))
    if result.warning:
        print(f"Slicer warning: {result.warning}", file=sys.stderr)
    if not result.gcode_path:
        raise RuntimeError("diagnostics require sliced G-code")

    from .routing import MotionLedger, islands
    ledger = MotionLedger() if getattr(args, "routing", False) else None
    gcode = motion.analyze(result.gcode_path, track_deposition=True, routing=ledger)
    state = project if data is project.data else Project(args.project, data=data)
    report = {
        "warning": result.warning, "time_s": result.total_s, "grams": result.grams,
        "support_g": gcode.extrusion_grams("Support"), "flush_g": gcode.extrusion_grams("Flush"),
        "travel_s": gcode.time_by_feature()["Travel"], "features": gcode.bottlenecks(_slow_down_layer_time(gcode.config)),
    }
    if ledger is not None:
        try:
            island = islands(state, args.plate, gcode)
        except ValueError as exc:
            print(f"Island attribution unavailable: {exc}.", file=sys.stderr)
            island = None
        report["routing"] = ledger.report(gcode, island)
    if ledger is None or revisit_requested:
        window, radius = args.revisit_seconds or 1.0, args.revisit_radius_mm or 0.8
        try:
            report["thermal"] = gcode.thermal_revisits(window, radius)
        except RevisitSampleLimit as exc:
            report["thermal"] = {"status": "skipped", "reason": str(exc), "radius_mm": radius, "window_s": window}
            print(f"Thermal analysis skipped: {exc}.", file=sys.stderr)
    print(json.dumps(report, indent=2), flush=True)
    continuity = report.get("routing", {}).get("perimeter_continuity", {})
    if advice := continuity.get("recommendation"):
        print(f"Perimeter interruptions took {continuity['seconds']:.1f} s in replay "
              f"({continuity['share_of_replay_pct']:.1f}% of total time) and recurred on "
              f"{continuity['recurring_layers']} layers. {advice}", file=sys.stderr)
    return 0


def _print_project_summary(project: Project, as_json: bool) -> int:
    if project.kind == "stl":
        from .project import parse_stl

        vertices, triangles = parse_stl(project.data)
        if not triangles or any(not all(map(math.isfinite, v)) for v in vertices):
            raise ValueError("STL must contain a nonempty mesh with finite coordinates")
    info = project.info()
    print(json.dumps(info, indent=2) if as_json else
          f"{info['file']} ({info['kind']}) · {info['printer']} · {info['process']}\n"
          f"plates: {len(info['plates'])}, objects: {len(info['objects'])}, paint: {info['has_paint']}")
    return 0
