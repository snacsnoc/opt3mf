"""Inspect projects and report sliced motion."""

from __future__ import annotations

import argparse
import json
import math
import sys

from . import gcode as motion, slicer
from .gcode import _slow_down_layer_time
from .project import A1_MINI_DEFAULTS, Project
from .project_input import with_legacy_filament_indices


def cmd_diagnose(args: argparse.Namespace) -> int:
    project = Project(args.project)
    if not (args.slice or args.plate is not None):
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

    gcode = motion.analyze(result.gcode_path)
    report = {
        "warning": result.warning, "time_s": result.total_s, "grams": result.grams,
        "support_g": gcode.extrusion_grams("Support"), "flush_g": gcode.extrusion_grams("Flush"),
        "travel_s": gcode.time_by_feature()["Travel"], "features": gcode.bottlenecks(_slow_down_layer_time(gcode.config)),
    }
    print(json.dumps(report, indent=2), flush=True)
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
