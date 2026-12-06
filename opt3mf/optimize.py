"""Search and verify ordinary optimization goals."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import io
import itertools
import json
import math
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from xml.etree import ElementTree as ET

from . import (
    calibration as _cal, construction_repair, construction_search, deposition, export,
    gcode as motion, geometry, geometry_checks, inner_walls, piece_capacity, plate_layout, project_input,
    project_rotation, regions as layer_regions, routing, section_scoring, sliced_package, slicer, thermal,
)
from .gcode import ReplayError, _first, _slow_down_layer_time, _tool_setting
from .piece_capacity import single_capacity as _strong_capacity
from .project import A1_MINI_DEFAULTS, Change, Project, find_bambu_profiles, flatten_preset
from .quality import (
    VERSION as QUALITY_VERSION, air_regression as _air_regression,
    fast_construction_regression, local_shell_change, score, shell_regression,
    shell_sampling_depth as _shell_sampling_depth, stiffness_index, stiffness_ratio, structural_volumes,
)
from .regions import structural_ranges as _structural_ranges
from .runtime import (
    bed_dimensions, check_positive_finite, count, distinct_normal, duration as _duration,
    measure_toolpath, read_json_cache, run_stats, savings, sha256_bytes, timed, verify_package,
    write_json_cache,
)
from . import search as search_mod
from .search import (
    A1_MINI_CATALOG, BLOCK_INPUTS, GOAL_KNOBS, GOAL_PRESETS, HIGHER_IS_BETTER, PREFERRED, PRIMARY_METRIC,
    bead_area, check_scope, combination_trials, defer_speed_probe, deliberate_blocks, feasible,
    goal_gain as _goal_gain, goal_policy, goal_trials, interaction_trials, interleave_trials, joint_wall_speed,
    joint_wall_trials, neighbor_trials, prioritized_trial, prune_knobs, recoverable_seconds,
    refinement_archive, select_winner, shell_thickness,
)
from .slicer import SliceResult, slice_issues as _slice_issues, slice_processes


def _shell_minimums(base_settings: dict) -> dict[str, float]:
    return {face: min((_first(s, f"{face}_shell_thickness") for s in base_settings.values()), default=0.0)
            for face in ("top", "bottom")}


def _replay_seconds(metrics: dict, path: Path) -> float:
    return metrics["replay_s"] if metrics.get("replay_s") is not None else motion.analyze(path).total_s


def _flow_cap(config: dict) -> float:
    return _first(config, "filament_max_volumetric_speed", 21.0)


SINGLE_GOAL_BUDGET = 30


def _has_filament_changes(result, flush_g):
    if result.filament_changes is not None:
        return result.filament_changes > 0
    has_flush = type(flush_g) in (int, float) and 0 < flush_g < math.inf
    print(f"  Filament-change count unavailable, {'using measured flush extrusion' if has_flush else 'skipping flush trials without measured extrusion'}.")
    return has_flush


def _executable_gcode_digest(path):
    digest = hashlib.sha256()
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        for line in stream:
            if command := line.partition(b";")[0].strip():
                digest.update(command + b"\n")
    return digest.digest()


def _bead_summary(gcode):
    raw, cumulative = dict(gcode.wall_beads), 0.
    histogram = raw.pop("width_length_mm")
    quantiles = {"p10_width_mm": 0.1, "median_width_mm": 0.5, "p90_width_mm": 0.9}
    raw.update(dict.fromkeys(quantiles))
    for width, length in sorted(histogram.items(), key=lambda item: float(item[0])):
        cumulative += length
        for key, fraction in quantiles.items():
            if raw[key] is None and cumulative >= fraction * raw["length_mm"]:
                raw[key] = float(width)
    motion = hashlib.sha256(json.dumps(gcode.features).encode())
    for field in ("feat", "speed", "time", "width", "height", "ttime"):
        motion.update(memoryview(getattr(gcode, field)))
    motion.update(gcode.travel_arc_digest)
    return {**raw, "area_mm2": raw["volume_mm3"] / raw["length_mm"] if raw["length_mm"] else None,
            "motion_sha256": motion.hexdigest(), "replay_s": gcode.total_s}


def _load_baseline(project: Project, plate: int, budget: int, *, repeats: int, replay=None, orca=False) -> tuple[SliceResult, dict, dict, dict]:
    """Slice baseline, analyze G-code, compute proxies."""
    print(f"[1/{budget}] Slicing baseline...")
    with timed("slice_and_cache_s"):
        base_result = slicer.slice_bytes(project.data, plate, repeats=repeats,
                                         orca=orca)
    print(f"  time={base_result.total_s:.1f}s  grams={base_result.grams:.1f}g  wall={base_result.wall_s:.1f}s  cached={base_result.cached}")
    if orca and base_result.warning:
        print(f"  OrcaSlicer warning: {base_result.warning}")
    if base_result.samples > 1:
        print(f"  Baseline slice variation: {base_result.noise_s or 0:.2f}s, {base_result.noise_g or 0:.4f}g")
    if not base_result.gcode_path:
        raise RuntimeError("baseline is missing sliced G-code for quality checks")
    print("  Analyzing G-code...")
    base_settings = {oid: project.settings_snapshot(oid) for oid in project.editable_objects(plate)}
    summary = _toolpath_summary(base_result.gcode_path, float(_shell_sampling_depth(base_settings)),
                               gcode_sha256=base_result.gcode_sha256, replay=replay)
    if (stats := run_stats.get()) is not None and stats["geometry"]:
        stats["baseline_geometry"] = next(iter(stats["geometry"]))
    aspects = [k for k in ("slopes", "walls", "air", "top") if summary["quality"].get(k)]
    print(f"  quality aspects measured: {', '.join(aspects) or 'none'}  (baseline index = 100)")
    return base_result, summary, base_settings, _part_bbox(base_result)


def _part_bbox(result: SliceResult) -> dict:
    """Bounding box of the largest object on the plate, in mm."""
    def vol(b):
        try:
            return float(b.get("width") or 0) * float(b.get("depth") or 0) * float(b.get("height") or 0)
        except (TypeError, ValueError):
            return 0.0
    return max((b for o in (result.objects or []) if (b := o.get("bbox"))), key=vol, default={})


def _object_bounds(triangles: dict) -> dict:
    bounds = {}
    for oid, mesh in triangles.items():
        xmin, xmax, ymin, ymax = geometry.compute_footprint(mesh)
        z = [v[2] for triangle in mesh for v in triangle]
        if xmin < xmax and ymin < ymax and min(z) < max(z):
            bounds[oid] = {"width": xmax - xmin, "depth": ymax - ymin, "height": max(z) - min(z)}
    return bounds


def _stiffness_changes(project: Project, base_settings: dict, bounds: dict,
                       base_volumes: dict, candidate_volumes: dict,
                       sections=None, baseline_ranges=None, *, multi_object=False) -> dict:
    if not base_settings or not base_settings.keys() <= bounds.keys():
        return {}
    def section_index(settings, spans, ranges):
        compliance, height = 0.0, spans[-1].z1
        for span in spans:
            mid, w, d = (span.z0 + span.z1) / 2, span.width, span.depth
            overrides = next((opts for lo, hi, opts in ranges if lo <= mid < hi), {})
            proxy = stiffness_index({**settings, **overrides}, {"width": w, "depth": d, "height": height})
            factor = min(1.0, 12 * span.inertia_x / (w * d**3), 12 * span.inertia_y / (d * w**3))
            compliance += (span.z1 - span.z0) / max(proxy * factor, 1e-9)
        return 1 / compliance

    current_ranges = _structural_ranges(project) if sections is not None or baseline_ranges is not None else {}
    result = {}
    for oid, settings in sorted(base_settings.items()):
        current = dict(project.settings_snapshot(oid))
        if current.get("sparse_infill_pattern") != settings.get("sparse_infill_pattern"):
            if multi_object or len(base_settings) > 1:
                return {}  # Plate-wide infill cannot establish any affected object's stiffness.
            if (old_fill := base_volumes.get("Sparse infill", 0)) > 0:
                nominal = float((Project._setting_text(current.get("sparse_infill_density")) or "20").rstrip("%"))
                prior = float((Project._setting_text(settings.get("sparse_infill_density")) or "20").rstrip("%"))
                current["sparse_infill_density"] = min(nominal, prior * candidate_volumes.get("Sparse infill", 0) / old_fill)
        old, new, spans = (baseline_ranges or {}).get(oid, []), current_ranges.get(oid, []), (sections or {}).get(oid)
        if old != new and not spans:
            return {}
        ratio = (100 * section_index(current, spans, new) / section_index(settings, spans, old)
                 if spans and (old or new) else stiffness_ratio(current, settings, bounds[oid]))
        result[oid] = round(ratio, 2)
    return result


_SHELL_PATH_KEYS = {
    "layer_height", "initial_layer_print_height", "wall_loops", "wall_generator", "line_width",
    "outer_wall_line_width", "inner_wall_line_width", "sparse_infill_density", "sparse_infill_pattern", "infill_direction",
    "sparse_infill_line_width", "internal_solid_infill_line_width", "infill_combination", "bridge_flow",
    "top_surface_line_width", "top_surface_pattern", "bottom_surface_pattern", "ensure_vertical_shell_thickness",
    "top_shell_layers", "bottom_shell_layers", "top_shell_thickness", "bottom_shell_thickness",
    "enable_support", "support_type", "support_style", "support_on_build_plate_only",
    "support_base_pattern_spacing", "support_interface_spacing", "support_interface_top_layers",
    "support_top_z_distance", "support_bottom_z_distance",
}


def _mixed_shell_change(base, candidate, plate, *, reoriented=False):
    if base is None:
        return False
    ids = next((p["objects"] for p in base.info()["plates"] if p["plate"] == plate), [])
    if len(ids) < 2:
        return False
    if reoriented:
        return True
    keys = _SHELL_PATH_KEYS
    for oid in set(ids):
        before, after = base.settings_snapshot(oid), candidate.settings_snapshot(oid)
        if any(Project._setting_text(before.get(k)) != Project._setting_text(after.get(k)) for k in keys):
            return True
    old_profiles, old_ranges, _ = layer_regions.existing_regions(base)
    new_profiles, new_ranges, _ = layer_regions.existing_regions(candidate)
    if old_profiles != new_profiles:
        return True
    def shell_ranges(root):
        return [(obj.get("id"), band.get("min_z"), band.get("max_z"), opt.get("opt_key"), opt.text)
                for obj in root.findall("object") for band in obj.findall("range")
                for opt in band.findall("option") if opt.get("opt_key") in _SHELL_PATH_KEYS]
    return shell_ranges(old_ranges) != shell_ranges(new_ranges)


# Bump when the motion analysis or cached summary changes.
_TOOLPATH_SUMMARY_VERSION = 20


def _capacity_roads_known(gcode):
    return (all(gcode.features[f] not in section_scoring.PART for f in gcode.uncertain_extrusion_features)
            and all(gcode.features[f] not in section_scoring.PART or _tool_setting(gcode.config, "filament_diameter", tool, 0) > 0
                    for f, tool in gcode.extrusion_mm_by_feature_tool))


def _summary_cache_path(path, shell_depth):
    return path.with_name(f"analysis-{_TOOLPATH_SUMMARY_VERSION}-{QUALITY_VERSION}-{shell_depth.hex()}.json")


_SUMMARY_DIAG_KEYS = {"feature_s", "config", "flow", "bottlenecks"}
_SUMMARY_WALL_KEYS = {"axis_limits_ok", "known", "median_width_mm", "paths", "length_mm",
                      "volume_mm3", "peak_flow_mm3_s", "over_cap_s", "replay_s", "motion_sha256"}
_SUMMARY_KEYS = {"diagnostics", "wall_beads", "support_g", "support_mm3", "flush_g",
                 "volumes", "near_cap_s", "flow_cap", "deposition_digest", "quality"}


def _read_cached_summary(cache, gcode_sha256):
    def parse(record):
        summary = record["summary"]
        if (record["gcode_sha256"] == gcode_sha256 and isinstance(summary, dict) and _SUMMARY_KEYS <= summary.keys()
                and isinstance(summary["diagnostics"], dict) and _SUMMARY_DIAG_KEYS <= summary["diagnostics"].keys()
                and isinstance(summary["wall_beads"], dict) and _SUMMARY_WALL_KEYS <= summary["wall_beads"].keys()
                and isinstance(summary["quality"], dict)):
            return summary
        return None

    return read_json_cache(cache, parse, hit_event="exact_summary_hits")


def _toolpath_summary(path: Path, shell_depth: float, *, replay=None, gcode_sha256=None) -> dict:
    cache = None
    if path.suffix == ".gz":
        if gcode_sha256 is None:
            with gzip.open(path, "rb") as stream:
                gcode_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        cache = _summary_cache_path(path, shell_depth)
        if (summary := _read_cached_summary(cache, gcode_sha256)) is not None:
            return summary

    gcode, deposition, quality = measure_toolpath(path, shell_depth, replay=replay, reuse_quality=cache is not None)
    summary = {
        "wall_beads": _bead_summary(gcode), "support_g": gcode.extrusion_grams("Support"),
        "support_mm3": gcode.extrusion_volume("Support"), "flush_g": gcode.extrusion_grams("Flush"),
        "volumes": structural_volumes(gcode), "deposition_digest": deposition, "near_cap_s": gcode.near_cap_s,
        "flow_cap": _first(gcode.config, "filament_max_volumetric_speed"), "quality": quality,
        "diagnostics": {
            "feature_s": gcode.time_by_feature(), "config": gcode.config, "header": gcode.header,
            "layers": gcode.layers, "layer_heights": gcode.layer_heights(),
            "bottlenecks": gcode.bottlenecks(_slow_down_layer_time(gcode.config)),
            "flow": {"cap": _flow_cap(gcode.config), "near_cap_s": gcode.near_cap_s,
                     "near_cap_pct": 100 * gcode.near_cap_s / gcode.part_extrusion_s if gcode.part_extrusion_s else 0},
        },
    }
    if cache is not None:
        summary["capacity_roads_known"] = _capacity_roads_known(gcode)
        write_json_cache(cache, {"gcode_sha256": gcode_sha256, "summary": summary})
    return summary


def _batch_summary(path, depth, gcode_sha256=None, retain_replay=False):
    stats = {"runtime": {}}
    token = run_stats.set(stats)
    try:
        replay = cache(motion.analyze)
        summary = _toolpath_summary(path, depth, gcode_sha256=gcode_sha256, replay=replay)
        if retain_replay and replay.cache_info().currsize:
            summary = dict(summary, _analysis=replay(path))
        return summary, stats["runtime"]
    finally:
        run_stats.reset(token)


def _orientation_repair(project, oid, base, measured, minimums):
    before, after = base.get("air") or {}, measured.get("air") or {}
    air = _air_regression(before, after, reoriented=True)
    shell = shell_regression(base, measured, minimums)
    settings = project.settings_snapshot(oid)
    if shell and not air and not shell_regression({"bottom": base.get("bottom")}, measured, minimums):
        top = (measured.get("top") or {}).get("min_solid_mm")
        height, layers = _first(settings, "layer_height"), _first(settings, "top_shell_layers", -1)
        if top is not None and top > 0 and height > 0 and layers >= 0:
            stock = base["top"]["min_solid_mm"]
            floor = min(stock, minimums["top"] or stock)
            needed = int(layers) + max(1, math.ceil((floor - top - .005) / height))
            limit = max(int(v) for k in A1_MINI_CATALOG if k["key"] == "top_shell_layers" for v in k["values"])
            if needed <= limit:
                return {"top_shell_layers": str(needed)}
    if (air and not shell
            and all(after.get(k) is not None for k in before if k in ("bridges_mm", "area_mm2", "longest_bridge_mm"))
            and any(after.get(k, 0) > before[k] + .1 for k in ("bridges_mm", "longest_bridge_mm")
                    if before.get(k) is not None and after.get(k) is not None)):
        build_plate_only = project.get_effective("support_on_build_plate_only", oid) == "1"
        edits = {**({"enable_support": "1"} if project.get_effective("enable_support", oid) != "1" else {}),
                 **({"support_on_build_plate_only": "0"} if build_plate_only else {})}
        return edits or None
    return None


def _recovery_affects_placement(original, candidate, plate, feature, *, rotated=None):
    objects = {feature["object_id"]} if feature.get("object_id") else original.editable_objects(plate)
    if "road_object_ids" in feature:
        owners = feature["road_object_ids"]
        objects = objects | set(owners) if owners else original.editable_objects(plate)
    keys = _SHELL_PATH_KEYS | construction_repair.LOCAL_SETTINGS | {
        "wall_sequence", "xy_hole_compensation", "xy_contour_compensation",
    }
    for oid in objects:
        if oid == rotated or any(original.get_effective(k, oid) != candidate.get_effective(k, oid) for k in keys):
            return True
    # Regional edits live outside the ordinary object settings.
    ranges = [layer_regions.structural_ranges(state) for state in (original, candidate)]
    for oid in objects:
        z = feature.get("z_mm")
        half_height = float((feature.get("deepest") or {}).get("height_mm")
                            or original.get_effective("layer_height", oid) or .2) / 2
        before, after = (
            [band for band in bands.get(oid, ())
             if z is None or feature.get("kind") == "missing_z_coverage"
             or band[0] <= z + half_height and band[1] >= z - half_height]
            for bands in ranges
        )
        if before != after:
            return True
    return False


def _check_candidate_mesh(project, plate, replay, *, baseline=False):
    stats = run_stats.get()
    if stats is None:
        return geometry_checks.check_geometry(project, plate, replay, baseline_openings=None if baseline else ())
    identity = geometry_checks.mesh_identity(project, plate, stats.setdefault("model_members", {}))
    cache = stats.get("candidate_mesh")
    if cache is None or cache["identity"] != identity:
        cache = stats["candidate_mesh"] = {"identity": identity}
    signature = geometry_checks.verification_signature(project, plate, replay, identity, motion.deposition_digest(replay))
    verdicts = cache.setdefault("verdicts", {})
    openings = None if baseline else stats.get("baseline_opening_deviations", ())

    def measure_verdict():
        try:
            return geometry_checks.check_geometry(project, plate, replay, mesh_cache=cache,
                                                  baseline_openings=openings)
        except ValueError as exc:
            return type(exc), str(exc), getattr(exc, "feature", None)

    if signature in verdicts:
        count("geometry_verdict_cache_hits")
    elif (directory := stats.get("geometry_verdict_dir")) is not None:
        # Each worker needs the same verdict for identical deposited geometry.
        name = sha256_bytes(json.dumps((signature, openings), sort_keys=True).encode())
        with (directory / name).open("a+b") as receipt:
            fcntl.flock(receipt, fcntl.LOCK_EX)
            receipt.seek(0)
            try:
                verdicts[signature] = pickle.load(receipt)
                count("geometry_verdict_cache_hits")
            except (EOFError, pickle.UnpicklingError):
                verdicts[signature] = measure_verdict()
                receipt.seek(0)
                receipt.truncate()
                pickle.dump(verdicts[signature], receipt)
    else:
        verdicts[signature] = measure_verdict()
    verdict = verdicts[signature]
    if isinstance(verdict, tuple):
        kind, message, feature = verdict
        if baseline:
            stats["baseline_opening_deviations"] = (feature or {}).get("baseline_opening_deviations", [])
        raise (kind(message, feature) if issubclass(kind, geometry_checks.GeometryFailure) else kind(message))
    if baseline:
        stats["baseline_opening_deviations"] = verdict.get("baseline_opening_deviations", [])
    return verdict


def _check_bead_acceptance(bead_trial, summary, result, near_cap_s, q):
    beads = summary["wall_beads"]
    bead_trial.update(measured=beads, near_cap_s=near_cap_s, grams=result.grams,
                      time_s=result.total_s, top=q.get("top"), bottom=q.get("bottom"), air=q.get("air"))
    width = beads["median_width_mm"]
    if (not beads["known"] or not beads["axis_limits_ok"] or width is None or beads["over_cap_s"] > 0 or
            not 0 < beads["peak_flow_mm3_s"] <= bead_trial["flow_limit"] * 1.001):
        return "unmeasurable inner walls or motion outside the flow or axis limits"
    if bead_trial["requested_width"] > bead_trial["stock_width"] and width <= bead_trial["stock_median"]:
        return "no measured increase in median inner-wall width"
    return None


@timed("candidate_assessment_s")
def _evaluate_candidate(
    result: SliceResult,
    cand_proj: Project,
    quality_base: dict,
    base_settings: dict,
    bounds: dict,
    base_volumes: dict,
    quality_comparable: bool = True,
    sections=None,
    baseline_ranges=None,
    baseline_project=None,
    baseline_deposition=None,
    bead_trial=None,
    strong_capacity=None,
    fast_context=None,
    capacity_compare=None,
    rotation=None,
    orientation_probe=None,
    piece_compare=None,
    target=None,
    summary=None,
    analysis=None,
    retain_replay=None,
    shell_probe=None,
    fast_raster_probe=None,
    baseline_analysis=None,
    baseline_toolpath=None,
    measure_roads=False,
    log_prefix="",
) -> dict | None:
    def reject(reason):
        if bead_trial is not None:
            bead_trial["rejection"] = reason
        print(f"  Rejected: {reason}")
        return None

    if piece_compare is None and _mixed_shell_change(baseline_project, cand_proj, result.plate, reoriented=not quality_comparable):
        return reject("shell-changing edits require attributable toolpaths on a multi-object plate")
    if (path := result.gcode_path) is None:
        return reject("no sliced G-code for quality checks")

    if (path.suffix == ".gz" and baseline_toolpath and result.gcode_sha256
            and result.gcode_sha256 == baseline_toolpath[0] and analysis is None and summary is None):
        analysis, summary = baseline_analysis, baseline_toolpath[1]
    if summary is not None:
        analysis = summary.pop("_analysis", analysis)
    @cache
    def replay(path):
        has_actual_flow = analysis is not None and any(
            "peak_actual_flow_mm3_s" in row for row in analysis.feature_motion.values())
        parsed = analysis if analysis is not None and (not measure_roads or has_actual_flow) else motion.analyze(
            path, measure_roads=measure_roads)
        if retain_replay is not None and result.gcode_sha256:
            retain_replay[:] = [(result.gcode_sha256, parsed)]
        return parsed

    try:
        if summary is None:
            summary = _toolpath_summary(path, float(_shell_sampling_depth(base_settings)),
                                        gcode_sha256=result.gcode_sha256, replay=replay)
    except ReplayError as exc:
        return reject(str(exc))
    q = summary["quality"]
    air = q.get("air") or {}
    metrics = {
        "time_s": result.total_s, "grams": result.grams, "support_s": result.support_s,
        "quality_index": 100.0, "quality_worst": 100.0, "stiffness_pct": None,
        "feature_s": summary["diagnostics"]["feature_s"],
        "deposition_digest": summary["deposition_digest"],
        "bridges_mm": round(air.get("bridges_mm") or 0.0, 1),
        "longest_bridge_mm": air.get("longest_bridge_mm"),
        "overhang_mm2": round(air.get("area_mm2") or 0.0, 1),
        **{key: summary[key] for key in ("support_g", "support_mm3", "flush_g", "near_cap_s", "flow_cap")},
    }
    if (replay_s := (summary.get("wall_beads") or {}).get("replay_s")) is not None:
        metrics["replay_s"] = replay_s
    if bead_trial is not None and (bead_reason := _check_bead_acceptance(bead_trial, summary, result, metrics["near_cap_s"], q)):
        return reject(bead_reason)
    minimums = _shell_minimums(base_settings)
    if piece_compare is not None:
        reason = None
    elif fast_context:
        reason = fast_construction_regression(quality_base, q, fast_context["minimums"])
    else:
        reason = (shell_regression(quality_base, q, minimums)
                  or _air_regression(quality_base.get("air") or {}, air, reoriented=not quality_comparable))
    if reason:
        if shell_probe is not None and reason.startswith("measured ") and " shell below " in reason:
            face = reason.split()[1]
            try:
                evidence = local_shell_change(baseline_analysis or motion.analyze(shell_probe["baseline"]), replay(path),
                                              face, _shell_sampling_depth(base_settings))
            except (ReplayError, ValueError, KeyError, IndexError):
                evidence = None
            shell_probe.update(reason=reason, local=evidence)
            print(f"  Local {face} shell comparison: {evidence or 'unavailable'}")
        reject(reason)
        if orientation_probe is None:
            return None
        if not (repair := _orientation_repair(cand_proj, orientation_probe["target"], quality_base, q, minimums)):
            print("  Orientation retry skipped: no single measured shell or bridge repair")
            return None
    if quality_comparable:
        stiffness = _stiffness_changes(cand_proj, base_settings, bounds, base_volumes,
                                       summary["volumes"], sections, baseline_ranges,
                                       multi_object=any(len(p["objects"]) > 1 for p in cand_proj.info()["plates"]
                                                        if p["plate"] == result.plate))
        if summary["deposition_digest"] == baseline_deposition:
            stiffness = {oid: min(value, 100.0) for oid, value in stiffness.items()}
        metrics.update(stiffness_pct=min(stiffness.values(), default=None), stiffness_by_object=stiffness)

    if piece_compare is not None:
        try:
            metrics.update(piece_compare(cand_proj, replay(path), rotation, target))
        except ValueError as exc:
            return reject(str(exc))
    sq = score(q, quality_base, **({"measured_shell": True} if fast_context else {}))
    if sq is None and fast_raster_probe is None:
        return reject("quality proxies could not be measured")
    if fast_context:
        try:
            parsed = replay(path)
            geometry_checks = _check_candidate_mesh(cand_proj, result.plate, parsed)
            if not geometry_checks.get("closed_mesh_sections"):
                raise ValueError("Fast construction requires attributable mesh sections")
            flow_evidence = _checked_fast_flow(result, parsed, fast_context)
            capacity = fast_context["capacity"](cand_proj, parsed)
            if not feasible(capacity, {"deposited_capacity_pct": goal_policy("fast", raster_piece=True).floors["deposited_capacity_pct"]}):
                if fast_raster_probe is not None and (cap := capacity.get("deposited_capacity_pct")) is not None and math.isfinite(cap) and cap > 0:
                    fast_raster_probe["rejected_capacity_pct"] = cap
                raise ValueError("deposited capacity below Fast structural floor or unmeasured")
        except ValueError as exc:
            return reject(str(exc))
        metrics.update(capacity, fast_only=True, fast_flow=flow_evidence, fast_geometry=geometry_checks,
                       fast_air=air, fast_shell={face: q.get(face) for face in ("top", "bottom")})

    if sq is None:
        return reject("quality proxies could not be measured")
    if bead_trial is not None:
        bead_trial.update(quality_floor_terms=sq["floor_terms"], stiffness_pct=metrics["stiffness_pct"],
                          deposition_sha256=summary["deposition_digest"])
    metrics.update(quality_floor_terms=sq["floor_terms"], quality_evidence=sq, quality_index=sq["index"],
                   **({"quality_worst": min(metrics["quality_worst"], sq["worst"])} if "balanced_piece_quality" in metrics
                      else {"quality_worst": sq["worst"]} if piece_compare is None else {}),
                   **({} if quality_comparable else {"quality_proxy": {"index": sq["index"], "worst": sq["worst"], "comparable": False}}))

    if rotation is not None:
        try:
            metrics["orientation_geometry"] = _check_candidate_mesh(cand_proj, result.plate, replay(path))
        except ValueError as exc:
            return reject(str(exc))
    if replay is not None and strong_capacity and not fast_context:
        if path.suffix == ".gz" and rotation is None and summary.get("capacity_roads_known") is True:
            cached_slice = (path.with_name(f"capacity-1-{_TOOLPATH_SUMMARY_VERSION}.json"),
                            result.sha256, result.gcode_sha256)
            metrics.update(strong_capacity(cand_proj, summary=summary, replay_path=lambda: replay(path),
                                           cached_slice=cached_slice))
        else:
            metrics.update(strong_capacity(cand_proj, replay(path), *((rotation,) if rotation is not None else ())))
    if capacity_compare is not None and metrics.get("deposited_capacity_pct") is None:
        try:
            measured = capacity_compare(cand_proj, replay(path), rotation, target)
        except ValueError as exc:
            return reject(str(exc))
        metrics.update({key: measured[key] for key in ("deposited_capacity_pct", "deposited_capacity") if key in measured})
    if reason:
        orientation_probe.update(repair=repair, failure=reason, metrics=metrics)
        return None
    quality = (f"q_idx={metrics['quality_index']} q_worst={metrics['quality_worst']}"
               if quality_comparable else "bridge and overhang gate passed")
    capacity = metrics.get("deposited_capacity_pct")
    print(f"  {log_prefix}time={metrics['time_s']:.1f}s grams={metrics['grams']:.1f}g {quality} stiff={metrics['stiffness_pct']}%"
          f"{f' deposited_capacity={capacity:.2f}%' if capacity is not None else ''}")
    return metrics


def _fast_infill_report(project, eligible, bottlenecks):
    leader = max(bottlenecks, key=lambda role: bottlenecks[role].get("extrusion_s", 0), default=None)
    report = {}
    if leader == "Sparse infill" and (seconds := bottlenecks[leader].get("extrusion_s", 0)) > 0:
        report["plate_sparse_infill_bottleneck_s"] = seconds
    keys = ("sparse_infill_pattern", "sparse_infill_density")
    pins = [dict(object_id=oid, settings=settings) for oid in sorted(eligible)
            if (settings := {key: value for key, value in project.object_overrides(oid).items() if key in keys})]
    if pins:
        report["object_infill_pins"] = pins
    return report


def _build_changes(project: Project, plate: int, assignment: dict[str, str], region_keys=None) -> list[Change]:
    eligible = project.editable_objects(plate)
    print_wide = sum(bool(p["objects"]) for p in project.info()["plates"]) == 1 and eligible == {o["id"] for o in project.objects_on_plate(plate)}
    overrides = {oid: project.object_overrides(oid) for oid in sorted(eligible)}
    changes = []
    for key, value in sorted(assignment.items()):
        knob = next((k for k in A1_MINI_CATALOG if k["key"] == key), None)
        scope = knob["scope"] if knob else "print-wide" if key == "slow_down_layer_time" else "object"
        check_scope(key, per_object=(scope == "object"))
        if scope == "object":
            shell_min = key.replace("_shell_layers", "_shell_thickness")
            changes.extend(Change(key, value, oid) for oid, pinned in overrides.items()
                           if key not in pinned and shell_min not in pinned
                           and key not in (region_keys or {}).get(oid, ()) and project.get_effective(key, oid) != value)
        elif (print_wide and project.get_effective(key) != value
              and not (key in ("filament_max_volumetric_speed", "slow_down_layer_time") and len(project.info()["filaments"]) != 1)
              and not any(key in pinned for pinned in overrides.values())):
            changes.append(project.print_setting_change(key, value))
    return changes


def _assignment_from_changes(changes: list[Change]) -> dict[str, str]:
    values = {}
    for change in changes:
        values.setdefault(change.key, []).append(Project._setting_text(change.value))
    return {key: vals[0] for key, vals in values.items() if all(value == vals[0] for value in vals)}


def _extend_scoped_edits(parent: list[Change], added: list[Change]) -> list[Change]:
    """Extend a parent's edits without collapsing conflicting per-object values."""
    replaced = {(change.key, change.object_id) for change in added}
    combined = [change for change in parent if (change.key, change.object_id) not in replaced]
    claimed = {(change.key, change.object_id) for change in combined}
    for change in added:
        if (change.key, change.object_id) not in claimed:
            combined.append(change)
            claimed.add((change.key, change.object_id))
    return combined


def _seed_targets(changes: list[Change], eligible: set[str]) -> frozenset[str]:
    scopes = {}
    for change in changes:
        scopes.setdefault(change.key, set()).update(eligible if change.object_id is None else {change.object_id})
    distinct = {frozenset(targets) for targets in scopes.values()}
    return distinct.pop() if len(distinct) == 1 else frozenset()


def _finer_quality_settings(settings, slope, catalog):
    """Try one finer layer when stock is already at the catalog minimum."""
    if not slope.get("step_um") or not slope.get("area_mm2"):
        return None
    try:
        height, minimum = float(settings["layer_height"]), float(settings["min_layer_height"])
        catalog_min = min(float(v) for k in catalog if k["key"] == "layer_height" for v in k["values"])
        finer = max(round(height - .02, 4), minimum)
        if height > catalog_min + 1e-9 or finer >= height - 1e-9 or finer <= 0:
            return None
        return {"layer_height": f"{finer:g}", **construction_search.shell_layers(settings, finer)}
    except (KeyError, TypeError, ValueError):
        return None


def _preserves_seed_edits(seed: list[Change], changes: list[Change], eligible: set[str]) -> bool:
    targets = _seed_targets(seed, eligible)
    if not targets or any(change not in changes for change in seed):
        return False
    added = [change for change in changes if change not in seed]
    return len({change.key for change in added}) == 1 and {change.object_id for change in added} == targets


def _candidate_policy(goal, trial, *, orientation_capacity=False, limits=None, structural_metric="stiffness_pct"):
    deposited = trial.get("fast_only") or trial.get("raster_piece") or trial.get("source") == "plate layout"
    return goal_policy(goal, orientation_capacity=orientation_capacity,
                       reoriented=trial["reoriented"], raster_piece=deposited, limits=limits,
                       structural_metric=structural_metric)


def _combined_raster_changes(project, parent, eligible, angle):
    """Keep the measured recipe while changing its combination and phase."""
    if not eligible:
        return None
    changes = list(parent["changes"])
    owned_angles = {c.object_id for c in changes if c.key == "infill_direction"}
    for oid in sorted(eligible):
        overrides, current = project.object_overrides(oid), project.get_effective("infill_direction", oid)
        if ("infill_combination" in overrides or project.get_effective("infill_combination", oid) == "1"
                or ("infill_direction" in overrides and current != angle and oid not in owned_angles)):
            return None
        if current != angle or oid in owned_angles:
            changes = [c for c in changes if not (c.object_id == oid and c.key == "infill_direction")] + [Change("infill_direction", angle, oid)]
        changes.append(Change("infill_combination", "1", oid))
    return changes


def _placement_floors(goal):
    floors = goal_policy(goal, raster_piece=True).floors
    capacity = floors.get("deposited_capacity_pct") or floors.get("stiffness_pct")
    return capacity[1] if capacity is not None else None, floors["quality_worst"][1]


def _placement_rejection(measured, goal):
    if measured["piece_quality_rejections"]:
        return "; ".join(measured["piece_quality_rejections"])
    capacity, quality = measured.get("deposited_capacity_pct"), measured.get("quality_worst")
    min_cap, min_qual = _placement_floors(goal)
    if min_cap is not None and (capacity is None or not math.isfinite(capacity) or capacity < min_cap):
        return "per-placement capacity below goal floor or unknown"
    if quality is None or not math.isfinite(quality) or quality < min_qual:
        return "per-placement quality below goal floor or unknown"
    return None


def _checked_fast_flow(result, analysis, context):
    limit = context["flow"]
    *_, peak = deposition.checked_road_metrics(result, analysis, context["env"])
    evidence = {"peak_commanded_mm3_s": peak}
    if peak <= limit * 1.001:
        return evidence
    roads, stock = deposition.over_limit_roads(analysis, limit), context.get("stock_over_limit")
    if not roads or stock is None or roads - stock():
        raise ValueError("new commanded deposition exceeds Fast process flow limit")
    replay = motion.analyze(result.gcode_path, measure_roads=True)
    actual = {role: row.get("peak_actual_flow_mm3_s") for role, row in replay.feature_motion.items()
              if role in deposition.PART and row.get("extrusion_s", 0) > 0}
    if any(road[0] not in actual for road in roads) or not all(v is not None and 0 < v <= limit * 1.001 for v in actual.values()):
        raise ValueError("actual deposition flow is unknown or exceeds Fast process flow limit")
    return {**evidence, "peak_actual_mm3_s": max(actual.values()), "inherited_roads": sum(roads.values())}


def _checked_actual_flow(result, limit, analysis=None):
    if analysis is None or not any("peak_actual_flow_mm3_s" in row for row in analysis.feature_motion.values()):
        analysis = motion.analyze(result.gcode_path, measure_roads=True)
    peak = max((row.get("peak_actual_flow_mm3_s", 0) for row in analysis.feature_motion.values()), default=0)
    if not 0 < peak <= limit * 1.001:
        raise ValueError("actual deposition flow is unknown or exceeds process flow limit")
    return peak


def _sparse_phase_layers(gcode):
    layers = {}
    for i, feature in enumerate(gcode.feat):
        if gcode.features[feature] == "Sparse infill" and gcode.volume[i] > 0 and ((dx := gcode.x1[i] - gcode.x0[i]) or (dy := gcode.y1[i] - gcode.y0[i])):
            dy = gcode.y1[i] - gcode.y0[i]
            buckets = layers.setdefault(gcode.layer[i], {})
            k = (round((math.degrees(math.atan2(dy, dx)) % 180) / 5) * 5 % 180, round(gcode.height[i], 3))
            buckets[k] = buckets.get(k, 0) + gcode.volume[i]
    return [{"layer": layer, "z_mm": gcode.layers[layer]["z"], "dominant_angle_deg": (best := max(buckets, key=buckets.get))[0],
             "dominant_bead_height_mm": best[1], "volume_mm3": round(sum(buckets.values()), 3)} for layer, buckets in sorted(layers.items())]


def _metric_delta(left, right, key):
    return (left[key] - right[key]) if HIGHER_IS_BETTER.get(key) else (right[key] - left[key])


def _union_beats_parents(candidate, parents, goal, weights, resolution):
    """Require a measured improvement over each recipe used to make a union."""
    primary, relevant = PRIMARY_METRIC.get(goal), [key for key, weight in weights.items() if weight > 0]
    for parent in parents:
        tols = {**resolution, "time_s": max(resolution.get("time_s", 0), candidate["result"].tolerance_s, parent["result"].tolerance_s)}
        if any(candidate.get(k) is None or parent.get(k) is None or not (math.isfinite(candidate[k]) and math.isfinite(parent[k])) for k in relevant):
            return False
        if primary:
            delta, tol = _metric_delta(candidate, parent, primary), tols.get(primary, 0)
            if delta < -tol or (delta <= tol and parent["time_s"] - candidate["time_s"] <= tols["time_s"]):
                return False
        elif _goal_gain(candidate, parent, weights) <= 0 or not any(_metric_delta(candidate, parent, k) > tols.get(k, 0) for k in relevant):
            return False
    return True


def _compatible_additions(first, second):
    values = {(c.key, c.object_id): c.value for c in first}
    return (all(values.get((c.key, c.object_id), c.value) == c.value for c in second)
            and any((c.key, c.object_id) not in values for c in second))


def _complementary_recipes(first, second):
    return (first["project"] is second["project"]
            and not any(first.get(k) or second.get(k) for k in
                        ("regions", "reoriented", "construction_repair", "piece_trial",
                         "raster_piece", "bead_record"))
            and _compatible_additions(first["changes"], second["changes"])
            and _compatible_additions(second["changes"], first["changes"]))


_ACCEL_CATALOG_KEYS = {k["key"] for k in A1_MINI_CATALOG if k["key"].endswith("_acceleration")}


def _guard_changes(project: Project, changes: list[Change], shapes: dict,
                   eligible: set[str], caps: dict, validated_flow: float = 0, *,
                   block: bool = False, joint_wall=False, joint_wall_target=None, fast_context=None,
                   motion_only=False) -> str | None:
    """Reject unsafe candidate edits before invoking the slicer."""
    for oid in sorted(eligible):
        overrides = {c.key: Project._setting_text(c.value) for c in changes if c.object_id in (None, oid)}
        if not overrides:
            continue
        settings = project.settings_snapshot(oid)
        before = {k: Project._setting_text(v) for k, v in settings.items()}
        after = {**before, **overrides}
        density = float((after.get("sparse_infill_density") or "0").rstrip("%"))
        walls = float(after.get("wall_loops") or "2")
        if walls < (1 if fast_context else 2) and not (motion_only and walls == 1):
            return f"object {oid} has fewer than two walls"
        if not (fast_context or motion_only) and 0 < density < 100 and float(after.get("top_shell_layers") or "3") < 3:
            return f"object {oid} has fewer than three top layers over sparse infill"
        if "layer_height" in overrides and not (
            float(before.get("min_layer_height") or "0.08") <= float(overrides["layer_height"])
            <= float(before.get("max_layer_height") or "0.28")
        ):
            return f"object {oid} layer height is outside the project’s nozzle profile"
        for face in ("top", "bottom"):
            key = f"{face}_shell_thickness"
            if key in overrides and float(overrides[key]) < (fast_context["minimums"][face] if fast_context else float(before.get(key) or "0")):
                return f"object {oid} would lower its configured {face} shell thickness"
            if (block and not fast_context and "layer_height" in overrides
                    and before.get(f"{face}_shell_layers") is not None
                    and shell_thickness(after, face) + 1e-9 < shell_thickness(before, face)):
                return f"object {oid} would lose {face} shell thickness"
        if overrides.get("support_style") == "snug" and after.get("support_type") != "normal(auto)":
            return f"object {oid} snug support style requires normal automatic supports"
        for key in overrides.keys() & _ACCEL_CATALOG_KEYS:
            limits = [_first(settings, f"machine_max_acceleration_{axis}") for axis in ("x", "y", "extruding")]
            if min(limits) <= 0 or not 0 < float(overrides[key]) <= min(limits):
                return f"{key} exceeds the loaded machine acceleration limits"
        for feature in ("sparse_infill", "internal_solid_infill", "inner_wall"):
            width_key, speed_key = f"{feature}_line_width", f"{feature}_speed"
            joint_inner_wall = joint_wall and feature == "inner_wall" and joint_wall_target in (None, oid)
            if width_key not in overrides and not joint_inner_wall:
                continue
            try:
                height, width, speed = (float(after[k]) for k in ("layer_height", width_key, speed_key))
                old_height = float(before["layer_height"])
                old_width = float(before.get(width_key) or 0) or float(before.get("line_width") or 0)
                nozzle = float(before["nozzle_diameter"])
                limit = min(float(after.get("filament_max_volumetric_speed") or 0),
                            float(before[speed_key]) * bead_area(old_width, old_height))
            except (KeyError, ValueError, TypeError):
                return f"object {oid} lacks a numeric extrusion envelope for {feature}"
            max_width = 1.25 * nozzle
            if joint_inner_wall:
                if (before.get("printer_settings_id") != A1_MINI_DEFAULTS["printer"]
                        or before.get("filament_settings_id") != A1_MINI_DEFAULTS["filament"]
                        or before.get("filament_type") != "PLA"):
                    return "experimental wall widths require the tested A1 mini PLA Basic profile"
                if nozzle != 0.4 or not 2 <= int(after["wall_loops"]) <= 5 or width not in (0.45, 0.5, 0.6, 0.7):
                    return "unsupported experimental inner-wall geometry"
                max_width = 0.70
            if not height < width <= max_width + 1e-9 or speed * bead_area(width, height) > limit + 1e-9:
                return f"object {oid} wider extrusion exceeds its nozzle or stock flow envelope"
        risky, tall = shapes.get(oid, (True, None))
        if risky and (overrides.get("enable_support") == "0" or overrides.get("support_on_build_plate_only") == "1"):
            return f"object {oid} may require supports beyond the build plate"
        if tall is not False and overrides.keys() & {"brim_type", "brim_width", "enable_height_slowdown"} and (
            after.get("brim_type") in ("none", "no_brim")
            or float(after.get("brim_width") or "0") < max(6, float(before.get("brim_width") or "0"))
            or after.get("enable_height_slowdown") != "1"
        ):
            return f"object {oid} requires a brim and height slowdown"
        flow_key = "filament_max_volumetric_speed"
        if flow_key in overrides and float(overrides[flow_key]) > (
            fast_context["flow"] if fast_context else max(float(before.get(flow_key) or "0"), validated_flow)
        ):
            return "volumetric flow increase exceeds settings from successful prints on this setup"
        for key in overrides.keys() & caps.keys():
            if overrides[key] is not None and float(overrides[key].rstrip("%")) >= caps[key]:
                return f"{key} meets or exceeds a logged defect cap"
    return None


def _inactive_infill_combination(project, changes, eligible):
    toggles = {c.object_id for c in changes if c.key == "infill_combination" and c.value == "1"}
    targets = eligible if None in toggles else eligible & toggles
    if not targets:
        return False
    _, _, protected = layer_regions.existing_regions(project)
    indices = project.object_indices()
    for oid in targets:
        if indices.get(oid) in protected:
            return False
        settings = {**project.settings_snapshot(oid),
                    **{c.key: c.value for c in changes if c.object_id in (None, oid)}}
        diameters = settings.get("nozzle_diameter")
        if (isinstance(diameters, (list, tuple)) and len(diameters) != 1
                or isinstance(diameters, str) and "," in diameters):
            return False
        height, nozzle = _first(settings, "layer_height"), _first(settings, "nozzle_diameter")
        # Studio allows 1e-4 mm of slack when summing heights.
        if not (0 < height < math.inf and 0 < nozzle < math.inf) or construction_search.combination_eligible(height, nozzle + 1e-4):
            return False
    return True


def _plate_shapes(project: Project, eligible: set[str]) -> tuple[dict, dict]:
    if not eligible:
        return {}, {}
    tris, tall = {}, set()
    for oid, mesh in geometry.iter_placement_triangles(io.BytesIO(project.data)):
        if oid in eligible:
            tris.setdefault(oid, []).extend(mesh)
            if geometry.compute_slenderness(mesh) > 4:
                tall.add(oid)
    return tris, {oid: (geometry.support_risk(mesh), oid in tall) for oid, mesh in tris.items()}


class _FreshQualityFailure(RuntimeError):
    pass


def _quality_floor_detail(evidence, limiting):
    name = limiting.removesuffix("_retention")
    aspect = (evidence.get("aspects") or {}).get(name) or {}
    before, after = aspect.get("now") or {}, aspect.get("then") or {}
    keys = {
        "air": ("bridges_mm", "longest_bridge_mm", "area_mm2", "unsupported_start_mm"),
        "slopes": ("step_um",), "walls": ("seams_per_100mm",),
        "top": ("solid_mm", "thin_solid_mm", "solid_layers", "solid_coverage"),
        "bottom": ("solid_mm", "thin_solid_mm", "solid_layers", "solid_coverage"),
    }.get(name, ())
    if limiting.endswith("_retention"):
        keys = tuple(k for k in keys if k != "solid_coverage")
    pairs = [(k, before[k], after[k]) for k in keys
             if isinstance(before.get(k), (int, float)) and isinstance(after.get(k), (int, float))]
    if not pairs:
        return f"limiting quality {limiting}={evidence['floor_terms'][limiting]}"
    def retention(pair):
        _, old, new = pair
        if old == new:
            return 1.0
        if name in ("top", "bottom"):
            return new / old if old else 1.5
        return old / new if new else 1.5
    key, old, new = min(pairs, key=retention)
    return f"limiting quality {limiting}={evidence['floor_terms'][limiting]} {key}: control={old} fresh={new}"


@dataclass
class _ExportVerification:
    budget: int
    slices_used: int
    pending_goals: int
    retry_slots: int
    baseline_slice: SliceResult | None = None
    orca: bool = False

    def remaining_fresh_slices(self):
        return self.budget - self.pending_goals - self.slices_used

    def verify(self, path, plate, check, *, gcode_dir=None, reuse_baseline=False, allow_retry=True,
               retry_quality_floor=None):
        observations, cached = [], (self.baseline_slice if reuse_baseline else None)
        while True:
            if cached is not None:
                verified = cached
            else:
                try:
                    verified = slicer.slice_file(path, plate, use_cache=False,
                                                 orca=self.orca,
                                                 **({"gcode_dir": gcode_dir} if gcode_dir is not None else {}))
                except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
                    self.slices_used += 1
                    raise
                self.slices_used += verified.runs
            metrics, fresh_beads, reason = check(verified)
            can_retry = allow_retry and self.retry_slots and not observations and cached is None and self.remaining_fresh_slices() > 0
            retry_msg = reason if reason and retry_quality_floor and retry_quality_floor(metrics) else None
            if retry_msg is not None and can_retry:
                observations.append(verified.total_s)
                self.retry_slots -= 1
                print(f"  {retry_msg}. Retrying the same export once.")
                continue
            if not reason:
                observations.append(verified.total_s)
            return verified, metrics, fresh_beads, observations, reason


def _stage_verified_goals(stack, outputs, comparisons, verification, stage_goal, *, allow_partial):
    staged, failed_goals = [], []
    for goal, output in outputs.items():
        verification.pending_goals -= 1
        try:
            with timed("fresh_export_s"):
                run_stats.get()["in_export"] = True
                try:
                    staged.append(stage_goal(stack, goal, output, comparisons.get(goal), verification))
                finally:
                    run_stats.get()["in_export"] = False
        except _FreshQualityFailure as exc:
            if not allow_partial:
                raise
            failed_goals.append(goal)
            print(f"  {goal} export skipped: {exc}")
    return staged, failed_goals


def _fast_construction_context(project, info, plate, config, capacity, validated_flow, caps, *, multi=False):
    objects = project.objects_on_plate(plate)
    if not capacity or len(info["filaments"]) != 1 or (not multi and len(objects) != 1):
        return None
    profiles, printer, filament = find_bambu_profiles(), info["printer"], info["filaments"][0]
    if not profiles or any(not isinstance(n, str) or Path(n).name != n for n in (printer, filament)):
        return None
    try:
        machine, preset_name, preset_kind = routing.resolve_machine_preset(printer, config)
        env = motion.envelope(config, machine, validated_flow)
    except (OSError, ValueError, KeyError):
        return None
    if not all(0 < env[k] < math.inf for k in ("axis_speed_z", "build_height", "nominal_flow")):
        return None
    configured, profile_flow = env["nominal_flow"], 0
    try:
        material = flatten_preset(profiles, "filament", filament)
        if printer in material.get("compatible_printers", []):
            profile_flow = _first(material, "filament_max_volumetric_speed")
    except (OSError, ValueError, KeyError):
        pass
    flow = min(max(configured, profile_flow, validated_flow), env["feed_ceiling_mm3_s"],
               caps.get("filament_max_volumetric_speed", math.inf) * .999)
    oid = objects[0]["id"]
    explicit = set(project.object_overrides(oid)) | set(
        Project._setting_text(project.print_settings.get("different_settings_to_system") or [""]).split(";"))
    settings = project.settings_snapshot(oid)
    minimums = {face: _first(settings, f"{face}_shell_thickness") if f"{face}_shell_thickness" in explicit else 0.0
                for face in ("top", "bottom")}
    return {"capacity": capacity, "env": env, "flow": flow, "minimums": minimums,
            "hardware_preset": {"name": preset_name, "kind": preset_kind},
            "flow_sources": {"configured": configured, "installed_material": profile_flow, "print_validated": validated_flow}}


class _RepairRejected(ValueError):
    pass


def _candidate_project(state, plate, changes, repair=None):
    if changes:
        state = state.with_settings(changes, plate)
    if repair:
        try:
            state = construction_repair.apply(state, plate, repair)
        except ValueError as exc:
            raise _RepairRejected(str(exc)) from exc
    return state


def _checked_project(winner, plate):
    state = _candidate_project(winner["project"], plate, winner["changes"], winner.get("construction_repair"))
    if state.sha256 != winner["result"].sha256:
        raise RuntimeError("export bytes differ from the measured candidate")
    return state


def _check_placement(comparator, flow_ctx, goal, state, gcode, rotation=None, target=None, *,
                    result=None, probe=None, check_flow=False, check_actual=False, record_timing=False):
    needs_repair_evidence = probe is not None and goal == "fast"
    flow_metrics = {}
    if check_flow:
        if flow_ctx is None:
            raise ValueError("machine extrusion envelope unavailable")
        *_, flow_metrics["peak_commanded_flow"] = deposition.checked_road_metrics(result, gcode, flow_ctx["env"])
        if check_actual:
            flow_metrics["peak_actual_flow"] = _checked_actual_flow(result, flow_ctx["flow"], gcode)
    measured = comparator(state, gcode, rotation, target,
                          minimum_quality=None if needs_repair_evidence else _placement_floors(goal)[1])
    measured.update(flow_metrics)
    if probe is not None:
        probe.update(measured, **({"replay_s": gcode.total_s, "time_s": result.total_s, "grams": result.grams}
                                  if record_timing else {}))
    if reason := _placement_rejection(measured, goal):
        raise ValueError(reason)
    return measured

def _assess_record(result, state, record, measure_candidate, context, strong_capacity, fast_context, *, piece=False, check_flow=True, include_capacity=True,
                   layout=False, include_local=True, bead_trial=None, probe=None, **extra):
    piece_measure, piece_compare, piece_quality_compare, local_flow, repair_flow, goal, use_capacity, check_local_parent = context
    local = include_local and bool(record.get("local_goal"))
    local_target = record.get("local_construction_target") if include_local else None
    if (record.get("local_goal") or local_target is not None) and result.gcode_path:
        extra["measure_roads"] = True
    if bead_trial is None and record.get("bead_record"):
        bead_trial = {k: record["bead_record"][k] for k in ("stock_width", "requested_width", "stock_median", "flow_limit")}

    comparer = None
    if piece:
        comparer = piece_compare
    elif local or record.get("raster_piece"):
        local_parent = record["construction_parent"] if local_target is not None else None
        local_mode = local_parent is not None
        placement_goal = goal if local else "fast"

        def comparer(state, gcode, rotation, target):
            measured = _check_placement(
                piece_measure, local_flow if (local or local_mode) else repair_flow,
                placement_goal, state, gcode, rotation, target, result=result, probe=probe,
                check_flow=check_flow if local else bool(record.get("construction_repair") or local_mode),
                check_actual=local or local_mode, record_timing=not local)
            if local_mode:
                (probe if probe is not None else measured)["local_parent_evidence"] = check_local_parent(
                    state, gcode, local_parent, placement_goal)
            return measured
    elif include_local and record.get("placement_shell"):
        comparer = piece_quality_compare

    capacity_compare = None
    if include_capacity and use_capacity:
        if piece_measure is not None:
            def capacity_compare(state, gcode, rotation, target):
                measured = _check_placement(piece_measure, None, record.get("goal") or goal, state, gcode, rotation, target)
                return {key: measured[key] for key in ("deposited_capacity_pct", "deposited_capacity") if key in measured}
        elif piece_compare is not None:
            capacity_compare = partial(piece_compare, capacity_only=True)

    return measure_candidate(
        result, state, quality_comparable=not record["reoriented"], layout=layout,
        fast_context=fast_context if record.get("fast_only") else None,
        bead_trial=bead_trial or None, rotation=record.get("rotation"),
        strong_capacity=strong_capacity if include_capacity else None,
        piece_compare=comparer,
        capacity_compare=capacity_compare,
        target=record.get("target") if piece else None, **extra,
    ), bead_trial or {}

_balanced_worker_context = None


def _balanced_worker(path, result, data, record, bead, piece):
    global _balanced_worker_context
    if _balanced_worker_context is None or _balanced_worker_context[0] != path:
        with path.open("rb") as stream:
            spec, baseline, stock = pickle.load(stream)
        project = Project(spec["path"], data=spec["data"])
        plate, depth = spec["plate"], spec["depth"]
        memo = {(project, baseline, plate, depth): stock}
        def comparator(**options):
            return piece_capacity.comparison(project, spec["input_sha"], plate, baseline, depth,
                                             baseline_memo=memo, geometry_check=_check_candidate_mesh, **options)[0]

        quality_compare = comparator(quality_only=True) if spec["placement_quality"] else None
        piece_measure = (comparator(verify_mesh=True, measure_only=True, defer_baseline=True, defer_baseline_geometry=True)
                         if spec["placement_capacity"] else None)
        strong = None
        if spec["strong"]:
            strong, _ = _strong_capacity(project, spec["input_sha"], plate, spec["baseline_result"],
                                         lambda _: baseline, report_bending=True)
        _balanced_worker_context = path, spec, project, quality_compare, piece_measure, strong, baseline
    _, spec, project, quality_compare, piece_measure, strong, baseline = _balanced_worker_context
    stats = spec["stats"]
    state = Project(project.path, data=data)
    stats["runtime"] = {}
    token = run_stats.set(stats)
    messages = io.StringIO()
    try:
        def measure(result, state, *, layout=False, **checks):
            return _evaluate_candidate(result, state, baseline_project=project, **spec["measurement"], **checks)

        context = (piece_measure, None, quality_compare, spec["local_flow"], None, "balanced",
                   spec["placement_capacity"], None)
        with redirect_stdout(messages):
            metrics, _ = _assess_record(result, state, record, measure, context, strong, None, piece=piece,
                                        bead_trial=bead,
                                        baseline_analysis=baseline)
        return metrics, bead, messages.getvalue(), stats["runtime"]
    finally:
        stats.pop("road_ownership", None)
        run_stats.reset(token)


def _cmd_optimize(args: argparse.Namespace, *, pool=None, processes=None, assessment_pool=None, assessment_context=None) -> int:
    if args.baseline_output and args.baseline_output.suffix.lower() != ".3mf":
        raise ValueError("--baseline-output requires an editable .3mf")
    default_budget = 65 if args.goal == "all" else SINGLE_GOAL_BUDGET
    show_hints, started = sys.stderr.isatty(), time.monotonic()
    if args.budget is None:
        args.budget = default_budget
    check_positive_finite("--surface-error-mm", args.surface_error_mm)
    goals = tuple(GOAL_PRESETS) if args.goal == "all" else (args.goal,)
    joint = len(goals) > 1

    def output_path(path, goal):
        return path.with_name(f"{path.stem}.{goal}{path.suffix or '.3mf'}") if joint else path

    outputs = {g: output_path(args.output, g) if args.output is not None else export.default_output_path(args.input, g)
               for g in goals}
    if any(p.suffix.lower() not in {".3mf", ".gcode"} for p in outputs.values()):
        raise ValueError("ordinary optimization output requires .3mf or .gcode")
    comparisons = {g: output_path(args.baseline_output, g) for g in goals} if args.baseline_output else {}
    wall_outputs = {g: p.with_suffix(".inner-walls.gcode.3mf") for g, p in outputs.items()
                    if g == "fast" and p.suffix.lower() == ".3mf" and args.optimize_inner_walls is not False}
    experimental_paths = getattr(args, "experimental_toolpaths", False)
    path_outputs = {g: p.with_suffix(".gcode.3mf") for g, p in outputs.items()
                    if experimental_paths and p.suffix.lower() == ".3mf"}
    destinations = [p for dst in (*outputs.values(), *comparisons.values()) for p in (dst, export.output_provenance(dst))]
    export.validate_output_paths(args.input, [*destinations, *wall_outputs.values(), *path_outputs.values()])
    if args.budget < len(goals) + 1:
        raise ValueError(f"--budget must be at least {len(goals) + 1} for the baseline and export checks")

    input_target = args.input.resolve()
    project, input_sha, info = project_input.prepare_input(args)
    plate = args.plate
    eligible = project.editable_objects(plate)
    if skipped := {obj["id"] for obj in project.objects_on_plate(plate)} - eligible:
        print(f"  Preserving painted, modified or shared objects: {', '.join(sorted(skipped))}")

    args.machine, cal_entries = _cal.optimizer_setup(
        _cal.load_all(), project, info, args.machine, require_exact_inference=True)
    cal_caps, (cal_time, cal_mass), validated_flow = (
        _cal.defect_caps(cal_entries), _cal.prediction_scales(cal_entries), _cal.validated_flow(cal_entries))
    if cal_time["tier"] == "PHYSICAL_CALIBRATED":
        print(f"  calibration: {cal_time['samples']} logged print(s), time scale {cal_time['scale']}")
    if cal_caps:
        print(f"  calibration caps: {_cal.format_caps(cal_caps)}")

    budget = args.budget
    retry_slots = int(budget >= len(goals) + 5)
    fallback_slot = int(budget >= len(goals) + 3)
    search_end = budget - len(goals) - retry_slots - fallback_slot
    print(f"Optimizing {info['file']} for {args.goal} (budget: {budget} evaluations and verification slices)")
    plate_objects = project.objects_on_plate(plate)
    multi_object = len(plate_objects) > 1
    fast_eligible = ("fast" in goals and search_end >= 7
                     and len(eligible) == 1 and len(plate_objects) == 1)
    orientation_goals = {"strong", "fast", "balanced", "light"}.intersection(goals)
    needs_capacity = bool({"strong", "light"}.intersection(goals) or ((args.allow_reorient or args.goal == "strong") and orientation_goals))
    multi_balanced = "balanced" in goals and multi_object and bool(fallback_slot) and bool(eligible)
    baseline_replay = cache(motion.analyze)
    measure_baseline_capacity = (needs_capacity or fast_eligible or multi_balanced
                                 or (not multi_object and "balanced" in goals))
    orca = args.slicer == "orca"
    baseline_samples = 1 if orca else min(2, search_end if joint else budget - 1)
    base_result, baseline_summary, base_settings, base_bbox = _load_baseline(
        project, plate, budget, repeats=baseline_samples, replay=baseline_replay, orca=orca)
    density_digits = slicer.sparse_density_digits(base_result.version)
    fresh_slices = base_result.runs
    budget_used = max(fresh_slices, min(base_result.samples, baseline_samples))
    if issues := _slice_issues(base_result, base_result.warning):
        raise RuntimeError("baseline rejected: " + ", ".join(issues))
    baseline_geometry_failure = None
    baseline_geometry_feature = {}
    geometry_recovery_trials = 0
    if base_result.gcode_path:
        try:
            geometry_evidence = _check_candidate_mesh(project, plate, baseline_replay(base_result.gcode_path), baseline=True)
        except geometry_checks.GeometryFailure as exc:
            baseline_geometry_failure = str(exc)
            baseline_geometry_feature = exc.feature or {}
            geometry_evidence = {"baseline_opening_deviations": baseline_geometry_feature.get("baseline_opening_deviations", [])}
            print(f"  Baseline geometry rejected: {exc}. Trying relevant geometry-changing candidates within the remaining budget.", flush=True)
        for deviation in geometry_evidence.get("baseline_opening_deviations", ()):
            print(f"  Baseline opening deviation on object {deviation['object_id']} at Z {deviation['z_mm']:.3f} mm: "
                  f"opening {deviation['feature_bounds_mm']}, {deviation['classification']}, depth {deviation['depth_mm']:.3f} mm.", flush=True)
    gcode_analysis = {**baseline_summary["diagnostics"], "volumes": baseline_summary.get("volumes", {}),
                      "support_mm3": baseline_summary.get("support_mm3", 0), "quality": baseline_summary["quality"]}
    baseline_analysis = baseline_replay(base_result.gcode_path) if base_result.gcode_path else None
    quality_base = baseline_summary["quality"]
    piece_measure = repair_flow = local_flow = local_baseline = None
    piece_compare = piece_quality_compare = None
    raster_trials_measured, phase_trials = [], []
    strong_capacity, capacity_baseline = (None, {})
    baseline_memo = {}
    if measure_baseline_capacity or (multi_object and eligible and budget_used < search_end):
        shell_depth = _shell_sampling_depth(base_settings)
        def baseline_piece_compare(**kwargs):
            if base_result.gcode_path is None:
                raise ValueError("missing baseline G-code")
            return piece_capacity.comparison(
                project, input_sha, plate, baseline_replay(base_result.gcode_path),
                shell_depth, baseline_memo=baseline_memo, geometry_check=_check_candidate_mesh, **kwargs)
        try:
            if "strong" in goals and multi_object:
                piece_compare, piece_base = baseline_piece_compare(measure_only=joint, verify_mesh=joint)
                capacity_baseline = piece_base["deposited_capacity"]
            elif needs_capacity or fast_eligible or (not multi_object and "balanced" in goals):
                strong_capacity, capacity_baseline = _strong_capacity(
                    project, input_sha, plate, base_result, baseline_replay, report_bending="balanced" in goals)
        except ValueError as exc:
            capacity_baseline = {"unavailable": str(exc)}
        if multi_object and eligible and budget_used < search_end:
            try:
                piece_quality_compare, _ = baseline_piece_compare(quality_only=True)
            except ValueError as exc:
                print(f"  Per-placement quality evidence unavailable: {exc}")
        if goals in (("balanced",), ("light",)) and multi_object and base_result.gcode_path:
            try:
                piece_measure, local_baseline = baseline_piece_compare(verify_mesh=True, measure_only=True, defer_baseline_geometry=True)
                if local_baseline["deposited_capacity_pct"] is None:
                    raise ValueError("per-placement baseline capacity unknown")
                if (local_flow := _fast_construction_context(project, info, plate, gcode_analysis["config"],
                                                             piece_measure, validated_flow, cal_caps, multi=True)) is None:
                    raise ValueError("machine extrusion envelope unavailable")
                capacity_baseline = local_baseline["deposited_capacity"]
            except ValueError as exc:
                piece_measure = local_baseline = None
                print(f"  Local construction trials unavailable: {exc}")

    structural_metric = ("deposited_capacity_pct"
                         if capacity_baseline and "unavailable" not in capacity_baseline
                         else "stiffness_pct")
    balanced_bending = bool(capacity_baseline.get("baseline_bending_compliance"))
    print(f"  Structural metric: {structural_metric.replace('_pct', '')} "
          f"({'measured deposited sections' if structural_metric == 'deposited_capacity_pct' else 'settings proxy'})")
    if piece_compare:
        orientation_goals = {"strong"}
    strong_unavailable = None
    if "strong" in goals and not (strong_capacity or piece_compare):
        names = ", ".join(f"{o.get('name') or o['id']} (ID {o['id']})" for o in plate_objects)
        strong_unavailable = f"Strong capacity unavailable on plate {plate} ({names}): {capacity_baseline.get('unavailable', 'unknown capacity')}"
        if not joint:
            raise ValueError(strong_unavailable)
    elif not (strong_capacity or piece_compare or piece_measure) and needs_capacity:
        print(f"  Deposited capacity unavailable: {capacity_baseline['unavailable']}")
    fast_context = (_fast_construction_context(project, info, plate, gcode_analysis.get("config", {}),
                                               strong_capacity, validated_flow, cal_caps) if fast_eligible else None)
    if fast_context:
        @cache
        def stock_over_limit():
            return deposition.over_limit_roads(baseline_analysis, fast_context["flow"], stock=True)
        fast_context["stock_over_limit"] = stock_over_limit
    fast_unavailable = None
    if "fast" in goals and fast_context is None:
        fast_unavailable = (
            "requires one editable placement on the selected plate" if len(eligible) != 1 or len(plate_objects) != 1
            else "insufficient search budget" if search_end < 7
            else "requires one filament" if len(info["filaments"]) != 1
            else capacity_baseline.get("unavailable", "deposited baseline unavailable") if not strong_capacity
            else "machine or extrusion envelope unavailable"
        )
    if not needs_capacity and structural_metric != "deposited_capacity_pct":
        strong_capacity = None
    base_project = project
    light_unavailable = goals == ("light",) and strong_capacity is None and piece_measure is None
    if light_unavailable:
        search_end = budget_used
    seen_recipes = set()
    seen = {base_project.sha256}
    triangles, shapes = _plate_shapes(project, eligible)
    bounds = _object_bounds(triangles)
    region_search_slots = search_end - budget_used
    allow_regions = args.surface_error_mm is not None or region_search_slots >= 6
    orientation_bed = (project_rotation.rotation_bed(base_project, plate)
                       if (args.allow_reorient or args.goal == "strong") and orientation_goals and (strong_capacity or piece_compare) and needs_capacity else None)
    allow_reorient = orientation_bed is not None
    sections = {oid: geometry.section_bands(mesh) for oid, mesh in triangles.items()} if allow_regions else {}
    baseline_ranges = _structural_ranges(base_project)
    if (args.allow_reorient or args.goal == "strong") and not allow_reorient:
        print("  Orientation trials unavailable: " + capacity_baseline.get("unavailable",
              "requires a structural goal and comparable load evidence"))
    _, _, protected_regions = layer_regions.existing_regions(base_project)
    air_base = quality_base.get("air") or {}
    baseline_metrics = {
        "time_s": base_result.total_s, "grams": base_result.grams,
        **{k: baseline_summary.get(k) for k in ("support_g", "support_mm3", "flush_g")},
        "quality_index": 100.0, "quality_worst": 100.0, "stiffness_pct": 100.0,
        **({"balanced_structure_pct": 100.0} if balanced_bending else {}),
        "flow_cap": _first(gcode_analysis.get("config", {}), "filament_max_volumetric_speed"),
        "near_cap_s": gcode_analysis.get("flow", {}).get("near_cap_s"),
        "bridges_mm": air_base.get("bridges_mm"), "longest_bridge_mm": air_base.get("longest_bridge_mm"),
        "overhang_mm2": air_base.get("area_mm2"),
        **({"deposited_capacity_pct": 100.0 if strong_capacity or piece_compare or piece_measure else None}
            if needs_capacity or structural_metric == "deposited_capacity_pct" else {}),
    }
    baseline = {**baseline_metrics, "source": "baseline", "assignment": {}, "result": base_result,
                "project": base_project, "changes": [], "regions": False, "reoriented": False,
                "stiffness_by_object": dict.fromkeys(sorted(base_settings), 100.0)}
    if local_baseline:
        baseline.update(local_baseline, **({"local_goal": "light"} if goals == ("light",) else {}))
    resolution = {"time_s": base_result.tolerance_s, "grams": max(slicer.MASS_TOLERANCE_G, base_result.noise_g or 0), "quality_index": 0.5,
                  "stiffness_pct": 0.5, "deposited_capacity_pct": 0.5}
    resolution["balanced_structure_pct"] = resolution["stiffness_pct"]
    latest_replay = []
    candidates, bead_trials, bead_signatures, region_settings, quality_shell_probes = [], [], set(), {}, []
    counters = {"evaluations": 0, "cache_hits": int(base_result.cached), "rejected": 0, "guard_rejections": 0}
    layout_check = layout_parent = None

    def policy(goal, reoriented=False, limits=None, *, raster_piece=False):
        return goal_policy(goal, orientation_capacity=bool(allow_reorient and strong_capacity),
                           reoriented=reoriented, raster_piece=raster_piece, limits=limits,
                           structural_metric=structural_metric, balanced_bending=balanced_bending)

    def candidate_floors(trial, goal, limits=None):
        return _candidate_policy(goal, trial, orientation_capacity=bool(allow_reorient and strong_capacity), limits=limits,
                                 structural_metric=structural_metric).floors

    def eligible_for_goal(trial, goal, limits=None):
        return (((trial.get("quality_proxy") or {}).get("comparable") is not False
                 or not policy(goal).weights.get("quality_index"))
                and (not trial.get("union_parents") or _union_beats_parents(
                    trial, trial["union_parents"], goal, policy(goal).weights, resolution))
                and not trial.get("piece_quality_rejections")
                and feasible(trial, candidate_floors(trial, goal, limits)))

    def select(trials, goal, starting=baseline, *, limits=None):
        if goal == "strong" and piece_compare:
            recovering = bool(baseline_geometry_failure and starting is baseline)
            pieces = [c for c in trials if eligible_for_goal(c, goal, limits)]
            return piece_capacity.rank_pieces(pieces, require_stock_gain=not recovering) or starting
        eligible_trials = [t for t in trials if eligible_for_goal(t, goal, limits)]
        if baseline_geometry_failure and starting is baseline and eligible_trials:
            weights = {PRIMARY_METRIC[goal]: 1} if goal in PRIMARY_METRIC else policy(goal).weights
            if (best := search_mod.pick(eligible_trials, weights, reference=baseline_metrics)) is not None:
                return eligible_trials[best]
        reference = starting if baseline_geometry_failure else baseline_metrics
        return select_winner(eligible_trials, reference, starting, policy(goal).weights, None,
                             primary=PRIMARY_METRIC.get(goal), resolution=resolution)

    def check_recovery_mesh(state, analysis):
        evidence = _check_candidate_mesh(state, plate, analysis)
        if not evidence.get("all_placements_sampled"):
            raise geometry_checks.GeometryEvidenceError(
                evidence.get("reason") or "geometry recovery requires closed mesh sections for every placement")

    def protected_placements_unchanged(parent, measured, target):
        protected = set((parent.get("deposited_capacity") or {}).get("by_object", {})) - construction_repair.editable_placements(base_project, plate)
        return construction_repair.unchanged_placements(parent, measured, target, protected)

    measurement = dict(quality_base=quality_base, base_settings=base_settings, bounds=bounds,
                       base_volumes=baseline_summary.get("volumes", {}), sections=sections,
                       baseline_ranges=baseline_ranges, baseline_deposition=baseline_summary.get("deposition_digest"),
                       baseline_toolpath=(base_result.gcode_sha256, baseline_summary))

    def measure_candidate(result, state, *, layout=False, **checks):
        if layout:
            if result.timing_verdict(layout_parent["result"].total_s, result.total_s) != "faster":
                print("  Rejected: layout did not improve the native finalist beyond timing tolerance")
                return None
            checks["piece_compare"] = lambda project, replay, rotation, target: layout_check(result, project, replay)
        return _evaluate_candidate(result, state, baseline_project=base_project,
                                   baseline_analysis=baseline_analysis, **measurement, **checks)

    parent_comparisons = {}

    def check_local_parent(state, gcode, parent, goal):
        source = parent["result"]
        identity = source.sha256, source.gcode_path
        if identity not in parent_comparisons:
            reference = baseline_analysis if source.gcode_path == base_result.gcode_path else motion.analyze(source.gcode_path)
            parent_comparisons[identity], _ = piece_capacity.comparison(
                _checked_project(parent, plate), source.sha256, plate, reference, _shell_sampling_depth(base_settings),
                verify_mesh=True, measure_only=True)
        measured = parent_comparisons[identity](state, gcode)
        if reason := _placement_rejection(measured, goal):
            raise ValueError(f"construction parent: {reason}")
        return measured

    def assess_record(result, state, record, **checks):
        context = (piece_measure, piece_compare, piece_quality_compare, local_flow, repair_flow, goals[0],
                   structural_metric == "deposited_capacity_pct" and multi_object, check_local_parent)
        return _assess_record(result, state, record, measure_candidate, context, strong_capacity, fast_context, **checks)

    worker_context = None
    if (assessment_context is not None and goals == ("balanced",) and not baseline_geometry_failure
            and baseline_analysis is not None and fallback_slot and budget_used < search_end):
        depth = _shell_sampling_depth(base_settings)
        stock = baseline_memo.get((base_project, baseline_analysis, plate, depth), {})
        # Runtime-only baseline data is written once and read once by each worker.
        stats = run_stats.get()
        spec = dict(path=base_project.path, data=base_project.data, plate=plate, depth=depth, input_sha=input_sha,
                    stats=dict(geometry=stats["geometry"], baseline_geometry=stats.get("baseline_geometry"),
                               baseline_opening_deviations=stats.get("baseline_opening_deviations", ()),
                               geometry_verdict_dir=assessment_context.parent),
                    baseline_result=base_result,
                    placement_quality=bool(piece_quality_compare),
                    placement_capacity=bool(piece_measure and structural_metric == "deposited_capacity_pct"),
                    strong=bool(strong_capacity), local_flow={k: v for k, v in (local_flow or {}).items() if k != "capacity"} or None,
                    measurement=measurement)
        with assessment_context.open("wb") as stream:
            pickle.dump((spec, baseline_analysis, stock), stream, protocol=pickle.HIGHEST_PROTOCOL)
        worker_context = assessment_context

    def finish(digest, bead_record, assess, result, fresh_attempted, summary=None):
        nonlocal budget_used, fresh_slices
        budget_used += 1
        if isinstance(result, Exception):
            if bead_record:
                bead_record["rejection"] = str(result)
            counters["rejected"] += 1
            fresh_slices += int(fresh_attempted)
            print(f"  Slice failed: {result}")
            return None
        fresh_slices += result.runs
        counters["cache_hits"] += int(result.cached)
        if issues := _slice_issues(result, base_result.warning):
            if bead_record:
                bead_record["rejection"] = ", ".join(issues)
            counters["rejected"] += 1
            print("  Rejected: " + ", ".join(issues))
            return None
        return assess(digest, result, summary)

    command_digest = cache(_executable_gcode_digest)

    def prepare(state, assignment=None, *, source="settings", regions=False, shape_info=None, block=False,
                target=None, seed=None, parent=None, joint_wall=False, fast_only=False, rotation=None,
                probe=None, piece_trial=False, piece_edits=None, repair=None, union_parents=None,
                quality_only=False, local_target=None):
        nonlocal geometry_recovery_trials
        if not fallback_slot or budget_used >= search_end:
            return None
        reoriented, assignment = rotation is not None, assignment or {}
        if piece_edits is not None:
            changes = list(piece_edits)
        else:
            if assignment and state not in region_settings:
                _, ranges, protected = layer_regions.existing_regions(state)
                by_index = {int(o.get("id")): {i.get("opt_key") for i in o.findall(".//option")} for o in ranges.findall("object")}
                region_settings[state] = {oid: {"layer_height", *by_index.get(idx, ())}
                                          for oid, idx in state.object_indices().items() if idx in protected}
            changes = _build_changes(state, plate, assignment, region_settings.get(state))
            if block:
                common = set(eligible)
                for key in assignment:
                    destinations = {c.object_id for c in changes if c.key == key}
                    if None not in destinations:
                        common.intersection_update(destinations)
                if not common:
                    return None
                changes = [c for c in changes if c.object_id is None or c.object_id in common]
        if piece_trial:
            changes = [c for c in changes if c.object_id is not None]
        if target is not None:
            changes = [c for c in changes if c.object_id in (None, target)]
        if _inactive_infill_combination(state, changes, eligible):
            changes = [c for c in changes if c.key != "infill_combination" or c.value != "1"]
            if not changes:
                return None
        if (assignment or piece_edits is not None) and not changes:
            return None
        assignment = _assignment_from_changes(changes)
        risk = shapes if shape_info is None else shape_info
        motion_only = (goals == ("fast",) and state is base_project
                       and not (regions or reoriented or repair or piece_trial or fast_only)
                       and bool(changes)
                       and all(c.key.endswith(("_speed", "_acceleration")) and c.key != "filament_max_volumetric_speed"
                               for c in changes))
        requested = {(c.object_id, c.key) for c in changes}
        layout = source == "plate layout"
        for oid, (_, tall) in risk.items():
            if layout or not tall or (target is not None and oid != target):
                continue
            brim = state.get_effective("brim_type", oid)
            width = float(state.get_effective("brim_width", oid) or "0")
            pinned = state.object_overrides(oid)
            for key, value in (
                ("brim_type", "outer_only" if brim in (None, "none", "no_brim", "auto_brim") else brim),
                ("brim_width", f"{max(6, width):g}"),
                ("enable_height_slowdown", "1"),
            ):
                if key not in pinned and (oid, key) not in requested and state.get_effective(key, oid) != value:
                    changes.append(Change(key, value, oid))
        if seed is not None and not _preserves_seed_edits(seed["changes"], changes, eligible):
            return None
        def guard_reject(reason):
            counters["guard_rejections"] += 1
            run_stats.get()["rejections"][reason] += 1
            return None

        local_walls = local_target is not None and any(c.object_id == local_target and c.key == "inner_wall_line_width" for c in changes)
        if reason := _guard_changes(state, changes, risk, eligible, cal_caps, validated_flow, block=block,
                                    joint_wall=joint_wall or local_walls,
                                    joint_wall_target=local_target if local_walls else None,
                                    motion_only=motion_only, **({"fast_context": fast_context} if fast_only else {})):
            return guard_reject(reason)
        local_piece = bool(local_baseline and state is base_project and not (regions or reoriented)
                           and (source in ("local construction", "infill direction") or goals == ("light",)))
        raster_piece = bool(piece_measure and not local_baseline
                            and (source.startswith(("infill raster", "infill direction")) or repair)
                            and state is base_project and not (regions or reoriented))
        recipe = None
        if changes and not repair:
            recipe = (state.sha256, plate, tuple((c.object_id, c.key, tuple(c.value) if isinstance(c.value, list) else c.value)
                                                 for c in changes))
            if recipe in seen_recipes:
                return None
        with timed("project_repack_s"):
            try:
                effective = _candidate_project(state, plate, changes, repair)
            except _RepairRejected as exc:
                return guard_reject(str(exc))
        mixed = _mixed_shell_change(base_project, effective, plate, reoriented=reoriented)
        placement_shell = bool(mixed and not piece_trial and piece_quality_compare)
        attributed = piece_compare if piece_trial else placement_shell or local_piece or raster_piece
        if mixed and not (attributed or layout):
            return guard_reject("shell-changing edits require attributable toolpaths on a multi-object plate")
        if baseline_geometry_failure and not _recovery_affects_placement(
                base_project, effective, plate, baseline_geometry_feature, rotated=target if reoriented else None):
            return None
        if recipe is not None:
            seen_recipes.add(recipe)
        data, digest = effective.data, effective.sha256
        if digest in seen:
            return None
        seen.add(digest)
        if baseline_geometry_failure:
            geometry_recovery_trials += 1
        counters["evaluations"] += 1
        bead_record = {}
        if joint_wall:
            bead_record = {"assignment": assignment, "requested_width": float(effective.get_effective("inner_wall_line_width", target)),
                           "stock_width": float(state.get_effective("inner_wall_line_width", target)),
                           "flow_limit": min(baseline_metrics["flow_cap"], cal_caps.get("filament_max_volumetric_speed", math.inf)),
                           "stock_median": baseline_summary["wall_beads"]["median_width_mm"]}
            bead_trials.append(bead_record)

        record_spec = {
            "reoriented": reoriented, "fast_only": fast_only, "rotation": rotation, "target": target,
            "placement_shell": placement_shell, "raster_piece": raster_piece, "construction_repair": repair,
            "construction_parent": parent, "local_construction_target": local_target,
            "local_goal": goals[0] if local_piece else None,
        }

        def assess(digest, result, summary):
            analysis = summary.get("_analysis") if summary is not None else None
            if baseline_geometry_failure:
                try:
                    if not result.gcode_path:
                        raise geometry_checks.GeometryEvidenceError("missing toolpath for geometry recovery")
                    analysis = analysis if analysis is not None else motion.analyze(result.gcode_path)
                    check_recovery_mesh(effective, analysis)
                except ValueError as exc:
                    counters["rejected"] += 1
                    print(f"  Rejected: {exc}")
                    return None
            placement_probe, phase_replay_s = {}, None
            raster_feedback = source.startswith("infill raster") and result.gcode_path
            if raster_feedback and summary is None:
                try:
                    analysis = analysis if analysis is not None else motion.analyze(result.gcode_path)
                    summary = _toolpath_summary(result.gcode_path, float(_shell_sampling_depth(base_settings)),
                                                gcode_sha256=result.gcode_sha256, replay=lambda _: analysis)
                except ReplayError:
                    summary = None
            if summary is not None and "_balanced" in summary:
                metrics, measured_bead, messages, times = summary["_balanced"]
                if measured_bead is not None:
                    bead_record.update(measured_bead)
                print(messages, end="")
                for name, elapsed in times.items():
                    count(name, elapsed)
            else:
                metrics, _ = assess_record(
                    result, effective, record_spec, piece=piece_trial, layout=layout,
                    bead_trial=bead_record if joint_wall else None, probe=placement_probe, summary=summary, analysis=analysis, retain_replay=latest_replay,
                    orientation_probe=probe if reoriented else None, shell_probe=probe if quality_only else None,
                    fast_raster_probe=probe if raster_feedback else None)
            if raster_feedback and summary is not None:
                placement_probe["raster_volumes"] = summary["volumes"]
                if probe is not None:
                    probe.update(volumes=summary["volumes"], tolerance_s=result.tolerance_s,
                                 replay_s=_replay_seconds(summary.get("wall_beads") or {}, result.gcode_path))
            if source == "infill raster phase" and result.gcode_path and summary is not None:
                phase_replay = analysis if analysis is not None else motion.analyze(result.gcode_path)
                phase_replay_s = phase_replay.total_s
                phase_trials.append(dict(
                    assignment=assignment, sha256=digest, time_s=result.total_s, grams=result.grams,
                    goal_feasible=metrics is not None and feasible(metrics, policy("fast", raster_piece=raster_piece or fast_only).floors),
                    rejections=placement_probe.get("piece_quality_rejections", []),
                    parent_sha256=parent["result"].sha256, parent_replay_s=parent["raster_replay_s"],
                    parent_sparse_volume_mm3=parent.get("raster_volumes", {}).get("Sparse infill"),
                    quality_worst=placement_probe.get("quality_worst", (metrics or {}).get("quality_worst")),
                    deposited_capacity_pct=placement_probe.get("deposited_capacity_pct", (metrics or {}).get("deposited_capacity_pct")),
                    replay_s=phase_replay_s, raster_volumes=summary["volumes"],
                    volume_match=vol_match(parent["raster_volumes"], summary["volumes"]),
                    sparse_layers=_sparse_phase_layers(phase_replay),
                ))
            if local_target is not None:
                placement_probe["local_construction_target"] = local_target
                if placement_probe.get("deposited_capacity") and not protected_placements_unchanged(parent, placement_probe, local_target):
                    placement_probe["local_construction_rejection"] = "deposition changed on a protected placement"
                    print(f"  Rejected: {placement_probe['local_construction_rejection']}")
                    metrics = None
            if raster_piece:
                raster_trials_measured.append({**placement_probe, "assignment": assignment,
                                               "changes": [vars(c) for c in changes], "sha256": digest,
                                               "goal_feasible": metrics is not None, "construction_repair": repair or {}})
            if metrics is None:
                counters["rejected"] += 1
                return None
            if placement_shell and goals == ("balanced",) and not feasible(metrics, floors := candidate_floors(record_spec, "balanced")):
                counters["rejected"] += 1
                print(f"  Rejected: per-placement shell change has worst quality {metrics['quality_worst']} "
                      f"and {structural_metric} {metrics.get(structural_metric)} "
                      f"(requires {floors['quality_worst'][1]:g}% and {floors[structural_metric][1]:g}%)")
                return None
            if joint_wall:
                signature = (bead_record["deposition_sha256"], bead_record["measured"]["motion_sha256"],
                             bead_record["measured"]["replay_s"], metrics["time_s"], metrics["grams"],
                             metrics["near_cap_s"], tuple(sorted(metrics["quality_floor_terms"].items())))
                if signature in bead_signatures:
                    bead_record["rejection"] = "duplicate measured deposition and motion"
                    return None
                bead_signatures.add(signature)
            parent_result = parent["result"] if parent is not None else (
                base_result if state is base_project and not (regions or reoriented or repair) else None)
            same_as_parent = False
            if (parent_result is not None and result.gcode_path and parent_result.gcode_path
                    and abs(result.total_s - parent_result.total_s) <= max(result.tolerance_s, parent_result.tolerance_s)
                    and abs(result.grams - parent_result.grams) <= 0.01):
                try:
                    same_as_parent = command_digest(result.gcode_path) == command_digest(parent_result.gcode_path)
                except OSError:
                    pass
            if same_as_parent:
                count("equivalent_parent_toolpaths")
                print(f"  Executable G-code matches parent {parent['assignment'] if parent is not None else {}}")
            candidate = {
                **metrics, **record_spec, "effective_recipe_sha256": digest, "bead_record": bead_record,
                "source": source, "project": state, "changes": changes, "assignment": assignment, "result": result,
                "regions": regions or bool(repair and repair.get("overlap")), "block": block,
                "piece_trial": piece_trial, "quality_only": quality_only,
                "same_as_parent": same_as_parent, "union_parents": union_parents,
                **({"raster_volumes": summary["volumes"], "raster_motion": summary["diagnostics"]} if raster_feedback and summary else {}),
                **({"raster_replay_s": phase_replay_s} if phase_replay_s is not None else {}),
            }
            if local_target is None:
                candidate.pop("local_construction_target", None)
            if not local_piece:
                candidate.pop("local_goal", None)
            candidate.pop("construction_parent", None)
            candidates.append(candidate)
            return candidate
        log_target = changes[0].object_id if source == "placement wall speed" else target
        description = f"{source} {assignment}" + (f" on object {log_target}" if log_target is not None else "")
        job = None
        if (worker_context is not None and probe is None and local_target is None
                and not (layout or fast_only or raster_piece or source.startswith("infill raster"))):
            worker_record = {**record_spec, "construction_parent": None}
            job = worker_record, bead_record if joint_wall else None, piece_trial
        return data, partial(finish, digest, bead_record, assess), description, job

    def slice_candidate(data):
        fresh_attempted = False

        def mark_fresh():
            nonlocal fresh_attempted
            fresh_attempted = True

        try:
            with timed("slice_and_cache_s"):
                result = slicer.slice_bytes(data, plate, before_fresh=mark_fresh, orca=orca)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            result = exc
        return result, fresh_attempted

    trial_number = 0

    def announce(description):
        nonlocal trial_number
        trial_number += 1
        print(f"[trial {trial_number}, {budget_used}/{budget} budget used] Testing {description}")

    def evaluate(state, assignment=None, **options):
        if (prepared := prepare(state, assignment, **options)) is not None:
            data, finish_fn, description, _ = prepared
            announce(description)
            # A dependent trial can use the assessment pool for its placements.
            return finish_fn(*slice_candidate(data))

    def slice_worker(data):
        local = {"runtime": {}}
        token, process_token = run_stats.set(local), slice_processes.set(processes)
        try:
            result, fresh_attempted = slice_candidate(data)
            return result, fresh_attempted, local["runtime"]
        finally:
            slice_processes.reset(process_token)
            run_stats.reset(token)

    def submit_assessment(result, data, job):
        if (assessment_pool is None or isinstance(result, Exception) or not result.gcode_path
                or _slice_issues(result, base_result.warning)):
            return None
        try:
            if job is not None:
                return assessment_pool.submit(_balanced_worker, worker_context, result, data, *job)
            depth, path = float(_shell_sampling_depth(base_settings)), result.gcode_path
            retain = bool(strong_capacity or piece_compare or piece_quality_compare or piece_measure)
            return assessment_pool.submit(_batch_summary, path, depth, result.gcode_sha256, retain)
        except (BrokenProcessPool, OSError, ReplayError):
            return None

    def finish_assessment(finish_fn, sliced, job, future=None):
        result, fresh_attempted, runtime = sliced
        summary = None
        if future is not None:
            try:
                payload = future.result()
                if job is not None:
                    summary = {"_balanced": payload}
                else:
                    summary, times = payload
                    for name, elapsed in times.items():
                        count(name, elapsed)
            except (BrokenProcessPool, OSError, ReplayError):
                pass
        for name, elapsed in runtime.items():
            count(name, elapsed)
        return finish_fn(result, fresh_attempted, summary)

    def batches(assignments, stop, source=None, measured=None, **options):
        slices, assessments = {}, {}
        exhausted = False
        pending_limit = args.jobs + (processes.max_slicers if worker_context is not None else 0)
        while slices or assessments or (not exhausted and fallback_slot and budget_used < stop):
            while not exhausted and len(slices) + len(assessments) < pending_limit and budget_used + len(slices) + len(assessments) < stop:
                assignment = next(assignments, None)
                if assignment is None:
                    exhausted = True
                    break
                if source is None:
                    prepared = assignment
                elif isinstance(assignment, dict):
                    prepared = prepare(base_project, assignment, source=source, **options)
                else:
                    prepared = prepare(base_project, piece_edits=assignment, source="placement wall speed")
                if prepared is None:
                    continue
                data, finish_fn, description, job = prepared
                announce(description)
                if pool is None:
                    candidate = finish_fn(*slice_candidate(data))
                    if candidate is not None and measured is not None:
                        measured.append(candidate)
                else:
                    future = pool.submit(slice_worker, data)
                    slices[future] = finish_fn, data, job
            active = set(slices) | set(assessments)
            if not active:
                break
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                if future in slices:
                    finish_fn, data, job = slices.pop(future)
                    sliced = future.result()
                    # When the batch has drained, use the idle pool for placements.
                    if job is None or not (multi_object and exhausted and not slices and not assessments):
                        if submitted := submit_assessment(sliced[0], data, job):
                            assessments[submitted] = finish_fn, sliced, job
                            continue
                    candidate = finish_assessment(finish_fn, sliced, job)
                else:
                    finish_fn, sliced, job = assessments.pop(future)
                    candidate = finish_assessment(finish_fn, sliced, job, future)
                if candidate is not None and measured is not None:
                    measured.append(candidate)

    if goals == ("fast",) and fallback_slot and search_end - budget_used >= 2:
        try:
            layout_check = plate_layout.trial(base_project, plate, base_result, input_sha,
                                              _shell_sampling_depth(base_settings), policy("fast", raster_piece=True).floors)
        except (ValueError, OSError, ET.ParseError) as exc:
            print(f"  Layout trial unavailable: {exc}")
        if layout_check is not None:
            search_end -= 1

    orientation_normals, normals_by_piece, orientation_retry, repairs = [], {}, None, []
    if allow_reorient:
        orientation_end = min(search_end, budget_used + min(5, (search_end - budget_used + 3) // 4))
        bed_size = bed_dimensions(orientation_bed)
        normals_by_piece, orientation_normals = {oid: [(0, 0, 1)] for oid in triangles}, [(0, 0, 1)]
        poses = interleave_trials(
            [(oid, rotation) for rotation in geometry.propose_orientations(mesh, bed=bed_size, limit=12)]
            for oid, mesh in triangles.items() if base_project.object_indices().get(oid) not in protected_regions)
        for oid, rotation in poses:
            normals = normals_by_piece[oid]
            if budget_used >= orientation_end:
                break
            if len(normals) >= 6 or not distinct_normal(rotation[2], normals):
                continue
            if (rotated := project_rotation.create_rotated_3mf(base_project, oid, rotation, plate)) is None:
                continue
            state = Project(args.input, data=rotated)
            if piece_compare:
                try:
                    piece_capacity.require_separation({o: geometry.compute_footprint(m) for o, m in piece_capacity.placements(state, plate).items()})
                except ValueError:
                    continue
            _, rotated_shapes = _plate_shapes(state, eligible)
            if oid not in rotated_shapes:
                continue
            needs_support = rotated_shapes[oid][0] and state.get_effective("enable_support", oid) != "1"
            if needs_support and "enable_support" in state.object_overrides(oid):
                continue
            normals.append(rotation[2])
            seen_before, assignment, pose, probe = len(seen), ({"enable_support": "1"} if needs_support else {}), tuple(map(tuple, rotation)), {"target": oid}
            evaluate(state, assignment, source="orientation", shape_info=rotated_shapes, target=oid,
                     rotation=pose, probe=probe, piece_trial=piece_compare is not None)
            if len(seen) > seen_before:
                orientation_normals.append(rotation[2])
            if "repair" in probe:
                fixed = {**assignment, **probe["repair"]}
                if not probe["repair"].keys() <= {c.key for c in _build_changes(state, plate, fixed) if c.object_id in (None, oid)}:
                    continue
                metrics, gains = probe["metrics"], []
                for goal in orientation_goals:
                    weights, floors = policy(goal, True)
                    ranking = {PRIMARY_METRIC[goal]: 1} if goal in PRIMARY_METRIC else weights
                    required = {**{k: (">=", -math.inf) for k in ranking}, **floors}
                    required.pop("quality_worst", None)
                    if feasible(metrics, required) and any(_metric_delta(metrics, baseline_metrics, k) > resolution.get(k, 0) for k in ranking):
                        gains.append(_goal_gain(metrics, baseline_metrics, ranking))
                if gains and max(gains) > 0:
                    repairs.append((max(gains), state, fixed, rotated_shapes, oid, pose, probe["failure"]))
                else:
                    print("  Orientation retry skipped: no measured objective gain within the remaining floors")
        if repairs and budget_used < search_end:
            _, state, assignment, shapes_for_pose, oid, pose, failure = max(repairs, key=lambda r: r[0])
            retry = evaluate(state, assignment, source="orientation retry", shape_info=shapes_for_pose, target=oid, rotation=pose)
            orientation_retry = dict(rotation=pose, assignment=assignment, initial_failure=failure, passed_evaluation=retry is not None)
        if len(orientation_normals) == 1:
            allow_reorient = False
            print("  Orientation trials unavailable: no different build normal reached slicing")

    if piece_compare:
        knobs = [k for k in A1_MINI_CATALOG if k["key"] in (
            "layer_height", "wall_loops", "sparse_infill_density", "sparse_infill_pattern", "top_shell_layers", "bottom_shell_layers")]
        per_goal = [list(interleave_trials(
            [(oid, k, v) for k, v in goal_trials(goal, knobs, {
                k["key"]: {project.get_effective(k["key"], oid)} for k in knobs})]
            for oid in sorted(eligible))) for goal in goals]
        scoped = {oid: [] for oid in sorted(eligible)}
        combinations_left = 3 if len(scoped) > 1 and search_end - budget_used >= 8 else 0
        stop = search_end - combinations_left if not joint else budget_used + (search_end - budget_used) // 3
        for oid, knob, value in interleave_trials(per_goal):
            if budget_used >= stop:
                break
            if (cand := evaluate(base_project, {knob["key"]: value}, target=oid, piece_trial=True)) is not None:
                scoped[oid].append(cand)
        if not joint and combinations_left:
            for oid, trials_for_oid in scoped.items():
                leader = piece_capacity.rank_pieces(trials_for_oid)
                if leader is None or budget_used >= search_end - 1:
                    continue
                partner = min((c for c in trials_for_oid if not c["assignment"].keys() & leader["assignment"].keys()),
                              key=lambda c: (-c["quality_worst"], c["time_s"]), default=None)
                if partner and (cand := evaluate(base_project, {**leader["assignment"], **partner["assignment"]},
                                                 source="piece refinement", target=oid, piece_trial=True)) is not None:
                    trials_for_oid.append(cand)
        leaders = [piece_capacity.rank_pieces(trials_for_oid) for trials_for_oid in scoped.values()]
        if sum(leader is not None for leader in leaders) >= 2:
            changes = {(e.object_id, e.key): e for leader in leaders if leader for e in leader["changes"]}
            evaluate(base_project, source="combined piece settings", piece_trial=True, piece_edits=list(changes.values()))
        if not joint:
            search_end = budget_used

    # A stabilized tall-part candidate competes even on a small search budget.
    evaluate(project, {})

    filament_changes = _has_filament_changes(base_result, baseline_summary.get("flush_g"))
    available = [k for k in A1_MINI_CATALOG
                 if (filament_changes or k["key"] != "flush_into_infill")
                 and (not k.get("requires_preset") or project.has_key(k["key"]))]
    catalog, notes = _cal.apply_caps(available, cal_caps)
    fast_infill = _fast_infill_report(project, eligible, gcode_analysis.get("bottlenecks", {})) if "fast" in goals else {}
    if seconds := fast_infill.get("plate_sparse_infill_bottleneck_s"):
        print(f"  Fast plate bottleneck: Sparse infill ({seconds:.1f}s of extrusion)")
    if fast_context and (preset := fast_context.get("hardware_preset")):
        print(f"  Fast hardware preset: {preset['name']} ({preset['kind']})")
    leading_keys = set().union(*(GOAL_KNOBS[goal] for goal in goals))
    for oid in sorted(eligible):
        overrides = project.object_overrides(oid)
        if pinned := [f"{k}={overrides[k]}" for k in sorted(leading_keys & overrides.keys())]:
            print(f"  Pinned goal settings on object {oid}: {', '.join(pinned)}")
    fast_catalog = catalog
    if "fast" in goals and eligible and len(info["filaments"]) == 1 and gcode_analysis.get("config"):
        overrides = {k for oid in eligible for k in project.object_overrides(oid)}
        fast_catalog, _ = _cal.apply_caps(search_mod.native_motion_catalog(available, gcode_analysis["config"], overrides), cal_caps)
    catalogs = {g: prune_knobs(fast_catalog if g == "fast" else catalog, {"feature_s": base_result.feature_s},
                               gcode_analysis, g, validated_flow=validated_flow) for g in goals}
    for note in notes:
        print(f"  {note}")

    reference_volumes = baseline_summary.get("volumes", {})

    def vol_match(ref_vols, cand_vols):
        return construction_search.volume_match({"volume_by_feature": ref_vols}, {"volume_by_feature": cand_vols})

    def raster_parent_check(candidate, parent, parent_replay_s):
        if candidate is None:
            return None
        candidate.setdefault("raster_replay_s", _replay_seconds(candidate, candidate["result"].gcode_path))
        verdict = construction_search.compare_replay_time(
            {"replay_s": parent_replay_s, "tolerance_s": parent["result"].tolerance_s},
            {"replay_s": candidate["raster_replay_s"], "tolerance_s": candidate["result"].tolerance_s})
        match = vol_match(parent.get("raster_volumes", reference_volumes), candidate.get("raster_volumes", {}))
        print(f"  Raster parent replay gain {verdict['gain_s']:.2f}s ({verdict['verdict']}, tolerance {verdict['resolution_s']:.2f}s), volume match {match}")
        if verdict["verdict"] != "faster":
            candidates.remove(candidate)
            return None
        candidate.update(construction_parent=parent, construction_parent_replay_s=parent_replay_s)
        return candidate

    def try_density_fix(recipe, target_vol, measured_vol, density, *, source, fast_only,
                        parent, parent_replay_s, require_density_edit=False, piece_edits=None):
        if not (corrected := construction_search.corrected_density(
                density, target_vol, measured_vol, digits=density_digits)):
            return None, None
        assignment = {**recipe, "sparse_infill_density": corrected}
        if piece_edits is not None:
            if any("sparse_infill_density" in base_project.object_overrides(oid) for oid in sorted(eligible)):
                return None, None
            piece_edits = [c for c in piece_edits if c.key != "sparse_infill_density"] + [
                Change("sparse_infill_density", corrected, oid) for oid in sorted(eligible)]
        elif require_density_edit and not any(
            e.key == "sparse_infill_density" for e in _build_changes(base_project, plate, assignment, region_settings.get(base_project))
        ):
            return None, None
        cand = evaluate(base_project, None if piece_edits is not None else assignment, source=source, block=True,
                        fast_only=fast_only, piece_edits=piece_edits, parent=parent if piece_edits is not None else None)
        return assignment, raster_parent_check(cand, parent, parent_replay_s)

    def run_local_construction(leader, slots, *, fast_mode=False):
        state, source = _checked_project(leader, plate), ("infill raster" if fast_mode else "local construction")
        for oid, extra in construction_repair.local_fast_trials(base_project, state, plate, leader, resolution["time_s"], caps=cal_caps):
            if slots <= 0 or budget_used >= search_end:
                break
            replaced = {(c.object_id, c.key) for c in extra}
            changes = [c for c in leader["changes"] if (c.object_id, c.key) not in replaced] + extra
            before_trials, tried_count = len(raster_trials_measured), len(seen)
            child = evaluate(base_project, source=source, piece_edits=changes, parent=leader, local_target=oid)
            slots -= len(seen) - tried_count
            if child is not None:
                if fast_mode:
                    raster_parent_check(child, leader, leader["raster_replay_s"])
                elif select([child], goals[0], starting=leader) is leader:
                    candidates.remove(child)
                else:
                    child.update(construction_parent=leader, construction_parent_replay_s=_replay_seconds(leader, leader["result"].gcode_path))
                continue
            if (not fast_mode or not repair_flow or budget_used >= search_end or slots <= 0
                    or "wall_loops" not in {c.key for c in extra} or len(raster_trials_measured) == before_trials):
                continue
            failed = raster_trials_measured[-1]
            defects = {k for k, p in (failed.get("deposited_capacity") or {}).get("by_object", {}).items() if p["bottom_defect"]}
            if (defects == {oid} and not failed.get("local_construction_rejection")
                    and failed["replay_s"] + resolution["time_s"] < leader["raster_replay_s"]):
                correction = next((fix for fix in construction_repair.proposals(
                    base_project, plate, failed, _placement_floors("fast")[0] / 100,
                    parent=_candidate_project(base_project, plate, changes))
                    if set(fix.get("bottom_layers", {})) == {oid}), None)
                if correction and failed["replay_s"] + construction_repair.repair_cost(failed, correction) + resolution["time_s"] < leader["raster_replay_s"]:
                    child = evaluate(base_project, source=source, piece_edits=changes, parent=leader, local_target=oid, repair=correction)
                    slots -= 1
                    raster_parent_check(child, leader, leader["raster_replay_s"])

    if local_baseline and budget >= 12:
        leader = select(candidates, goals[0])
        try:
            if leader is not baseline:
                leader.update(piece_measure(_checked_project(leader, plate), motion.analyze(leader["result"].gcode_path)))
        except ValueError as exc:
            print(f"  Local construction parent unavailable: {exc}")
        else:
            run_local_construction(leader, 2 if budget >= 30 else 1)

    if ("strong" in goals and strong_capacity and len(eligible) == 1
            and info["printer"] == A1_MINI_DEFAULTS["printer"]
            and info["filaments"] == [A1_MINI_DEFAULTS["filament"]]):
        extra = {"wall_loops": ("6", "8"), "sparse_infill_density": ("40%", "60%")}
        catalogs["strong"] = [
            {**knob, "values": [*knob["values"], *(v for v in extra[knob["key"]] if float(v.rstrip("%")) < cal_caps.get(knob["key"], math.inf))]}
            if knob["key"] in extra else knob for knob in catalogs["strong"]
        ]

    effective_values = {
        k["key"]: ({project.get_effective(k["key"], oid) for oid in eligible} if k["scope"] == "object" else {project.get_effective(k["key"])})
        for k in catalog
    }

    trials = {goal: goal_trials(goal, catalogs[goal], effective_values) for goal in goals}
    solos, attempted = [], {}
    if "quality" in goals and len(eligible) == 1 and len(plate_objects) == 1 and eligible <= base_settings.keys():
        oid = next(iter(eligible))
        settings = {k: Project._setting_text(v) for k, v in base_settings[oid].items()}
        assignment = _finer_quality_settings(settings, quality_base.get("slopes") or {}, catalogs["quality"])
        if assignment and base_result.gcode_path and budget_used < search_end:
            assignment = {k: v for k, v in assignment.items() if settings.get(k) != v}
            probe = {"baseline": str(base_result.gcode_path)}
            candidate = evaluate(base_project, assignment, source="quality finer layer", block=True,
                                 target=oid, probe=probe, quality_only=True)
            evidence = {"assignment": assignment, "reason": probe.get("reason"), "local": probe.get("local")}
            quality_shell_probes.append(evidence)
            if candidate is None and probe.get("local") and budget_used < search_end:
                key = f"{probe['local']['face']}_shell_layers"
                corrected = {**assignment, key: str(int(assignment.get(key, settings[key])) + 1)}
                if {c.key for c in _build_changes(base_project, plate, corrected, region_settings.get(base_project))} >= set(corrected):
                    evidence["repair"] = corrected
                    repaired = evaluate(base_project, corrected, source="quality shell repair", block=True,
                                        target=oid, quality_only=True)
                    evidence["repair_outcome"] = "accepted" if repaired is not None else "rejected"
    walls = [_first({"walls": v}, "walls", math.nan) for v in effective_values.get("wall_loops", ())]
    if "strong" in goals and budget_used < search_end and walls and all(map(math.isfinite, walls)):
        next_wall = min((v for k, v in trials["strong"] if k["key"] == "wall_loops" and float(v) > max(walls)),
                        key=int, default=None)
        if next_wall is not None:
            assignment = {"wall_loops": next_wall}
            solo = evaluate(base_project, assignment, source="strong wall trial")
            for queue in trials.values():
                queue[:] = [(k, v) for k, v in queue if (k["key"], v) != ("wall_loops", next_wall)]
            attempted["wall_loops"] = 1
            if solo is not None:
                solos.append(solo)
                quality, capacity = solo.get("quality_worst"), solo.get("deposited_capacity_pct")
                if (budget_used < search_end and quality is not None and math.isfinite(quality)
                        and quality < policy("strong").floors["quality_worst"][1]
                        and capacity is not None and math.isfinite(capacity)
                        and capacity > baseline["deposited_capacity_pct"] + resolution["deposited_capacity_pct"]):
                    if recipients := {c.object_id for c in solo["changes"] if c.key == "wall_loops"}:
                        bound = max(float(base_project.get_effective("top_shell_layers", oid) or 0) for oid in recipients)
                        layers = min((v for k in catalogs["strong"] if k["key"] == "top_shell_layers"
                                      for v in k["values"] if float(v) > bound), key=float, default=None)
                        if layers is not None and recipients <= {
                            c.object_id for c in _build_changes(base_project, plate, {"top_shell_layers": layers}, region_settings.get(base_project))
                        }:
                            evaluate(base_project, {**assignment, "top_shell_layers": layers},
                                     source="strong wall and top shell", block=True)

    if "strong" in goals and strong_capacity:
        for key in ("sparse_infill_pattern", "infill_direction"):
            for knob, value in list(trials["strong"]):
                if knob["key"] != key or budget_used >= search_end:
                    continue
                candidate = evaluate(base_project, {key: value}, source="strong infill path")
                for queue in trials.values():
                    queue[:] = [(k, v) for k, v in queue if (k["key"], v) != (key, value)]
                if candidate is not None:
                    solos.append(candidate)
                    break

    if show_hints:
        if not eligible:
            print("  Regional trials unavailable. This plate has no editable objects.", file=sys.stderr)
        elif not light_unavailable and not joint and budget < 5 and (not fallback_slot or region_search_slots <= 0):
            print("  No room for candidate trials after baseline and export reserves. "
                  "Use --budget 5 for a cold run or --budget 4 with a cached baseline.", file=sys.stderr)
        elif not allow_regions and not light_unavailable:
            slots = max(0, region_search_slots)
            hint = (f"Regional trials skipped. {slots} search {'slice' if slots == 1 else 'slices'} left after reserves. "
                    "Automatic trials need six. Raise --budget to leave room."
                    + (" To set a cusp error limit, use --surface-error-mm." if slots and goals != ("strong",) else ""))
            print(f"  {hint}", file=sys.stderr)
    def balanced_heights():
        if "balanced" not in goals or not piece_quality_compare:
            return
        heights = next((k["values"] for k in catalogs["balanced"] if k["key"] == "layer_height"), ())
        admissible = [v for v in sorted(heights, key=float)
                      if (changes := _build_changes(base_project, plate, {"layer_height": v}))
                      and all(float(v) > _first(base_settings.get(c.object_id, {}), "layer_height") for c in changes)
                      and not _guard_changes(base_project, changes, shapes, eligible, cal_caps, validated_flow)]
        if admissible:
            preferred = next((v for v in PREFERRED["balanced"]["layer_height"] if v in admissible), admissible[0])
            for height in dict.fromkeys((preferred, admissible[-1])):
                trial = prepare(base_project, {"layer_height": height}, source="Balanced layer height")
                if trial is not None:
                    yield trial

    def startup_trials():
        if allow_regions:
            for goal in (("fast", "quality", "strong") if joint else goals):
                state = layer_regions.with_regions(project, plate, goal=goal, sections=sections, caps=cal_caps,
                                                  surface_error_mm=args.surface_error_mm)
                if state is not None:
                    yield prepare(state, {}, source=f"{goal} regions", regions=True)
        if base_result.support_s:
            support_bundle = {"support_type": "tree(auto)", "independent_support_layer_height": "1",
                              **({} if any(risky for risky, _ in shapes.values()) else {"support_on_build_plate_only": "1"})}
            yield prepare(base_project, support_bundle, source="support bundle")
        if filament_changes:
            yield prepare(base_project, {"flush_into_infill": "1"}, source="filament bundle")
        if goals == ("balanced",):
            yield from balanced_heights()

    batches((trial for trial in startup_trials() if trial is not None), search_end)

    raster_candidates, rejected_raster_correction = [], None
    if (goals == ("fast",) and search_end - budget_used >= 4
            and project.has_key("infill_direction") and project.has_key("sparse_infill_pattern")):
        rasters = []
        if list(search_mod.raster_trials(gcode_analysis.get("bottlenecks", {}), base_result.tolerance_s)):
            if resolved := construction_search.raster_settings(
                    base_project, gcode_analysis.get("config") or {}, sorted(eligible), baseline_metrics["flow_cap"]):
                parsed = baseline_analysis
                if slices := construction_search.layer_sections(base_project, plate, parsed):
                    rasters = construction_search.raster_recipes(slices, *resolved)
        if rasters and multi_object:
            try:
                piece_measure, _ = piece_capacity.comparison(
                    base_project, input_sha, plate, parsed, _shell_sampling_depth(base_settings),
                    verify_mesh=True, measure_only=True)
                local_flow = _fast_construction_context(
                    base_project, info, plate, gcode_analysis["config"], piece_measure,
                    validated_flow, cal_caps, multi=True)
                repair_flow = local_flow
            except ValueError as exc:
                print(f"  Fast raster trials unavailable: {exc}")
                rasters = []
        stock_replay_s = parsed.total_s if rasters else 0
        retry_rejected = bool(fast_context and len(eligible) == 1)
        correction_seeds, correction_attempted = [], False
        for recipe in rasters:
            changes = _build_changes(base_project, plate, recipe, region_settings.get(base_project))
            if any(not any(c.key == k for c in changes) and any(base_project.get_effective(k, oid) != v for oid in eligible)
                   for k, v in recipe.items()):
                continue
            probe = {} if retry_rejected else None
            candidate = evaluate(base_project, recipe, source="infill raster", block=True,
                                 fast_only=bool(fast_context), probe=probe)
            if probe and "rejected_capacity_pct" in probe:
                correction_seeds.append((recipe, probe))
            if (candidate := raster_parent_check(candidate, baseline, stock_replay_s)) and feasible(candidate, candidate_floors(candidate, "fast")):
                raster_candidates.append(candidate)
        if (raster_candidates or correction_seeds) and budget_used < search_end:
            stock_sparse = reference_volumes.get("Sparse infill", 0)
            stock_timing = dict(replay_s=stock_replay_s, tolerance_s=base_result.tolerance_s)
            if raster_candidates:
                best = min(raster_candidates, key=lambda r: r["raster_replay_s"])
                match = vol_match(reference_volumes, best.get("raster_volumes", {}))
                densities = {_first({"v": project.get_effective("sparse_infill_density", oid)}, "v", None)
                             for oid in eligible}
                if match and not match["matched"] and len(densities) == 1 and None not in densities:
                    assignment, candidate = try_density_fix(
                        best["assignment"], stock_sparse, best["raster_volumes"].get("Sparse infill", 0),
                        densities.pop(), source="infill raster", fast_only=bool(fast_context),
                        parent=baseline, parent_replay_s=stock_replay_s)
                    correction_attempted = assignment is not None
                    if candidate and feasible(candidate, candidate_floors(candidate, "fast")):
                        raster_candidates.append(candidate)
            if correction_seeds and not correction_attempted and budget_used < search_end:
                oid, = eligible
                density = _first(base_settings[oid], "sparse_infill_density")
                for recipe, probe in sorted(correction_seeds, key=lambda item: item[1]["replay_s"]):
                    match = vol_match(reference_volumes, probe["volumes"])
                    if not match or match["matched"] or construction_search.compare_replay_time(stock_timing, probe)["verdict"] != "faster":
                        continue
                    assignment, candidate = try_density_fix(
                        recipe, stock_sparse, probe["volumes"].get("Sparse infill", 0), density,
                        source="infill raster capacity correction", fast_only=True,
                        parent=baseline, parent_replay_s=stock_replay_s, require_density_edit=True)
                    if assignment is None:
                        continue
                    matched = vol_match(reference_volumes, candidate["raster_volumes"]) if candidate else None
                    accepted = bool(candidate and matched and matched["matched"] and feasible(candidate, candidate_floors(candidate, "fast")))
                    if accepted:
                        raster_candidates.append(candidate)
                    elif candidate:
                        candidates.remove(candidate)
                    rejected_raster_correction = dict(seed=recipe, seed_capacity_pct=probe["rejected_capacity_pct"],
                                                      seed_volume_match=match, assignment=assignment, accepted=accepted)
                    print(f"  Rejected raster correction: {rejected_raster_correction}")
                    break
        if raster_candidates and budget_used < search_end and len(eligible) == 1:
            if matching := [r for r in raster_candidates if (vol_match(reference_volumes, r.get("raster_volumes", {})) or {}).get("matched")]:
                parent = min(matching, key=lambda r: r["raster_replay_s"])
                parent_seconds = parent["raster_replay_s"]
                if stock_replay_s - parent_seconds > base_result.tolerance_s:
                    oid = next(iter(eligible))
                    settings = {k: Project._setting_text(v) for k, v in base_settings[oid].items()}
                    old_h, nozzle = _first(settings, "layer_height"), _first(gcode_analysis["config"], "nozzle_diameter")
                    width = _first(settings, "inner_wall_line_width") or _first(settings, "line_width")
                    options = []
                    next_h = next((h for h in (.16, .20, .24, .26, .28) if old_h + .001 < h <= min(nozzle * .8, cal_caps.get("layer_height", math.inf))), None)
                    if next_h and all(settings.get(k) is not None for k in ("top_shell_layers", "bottom_shell_layers", "top_shell_thickness", "bottom_shell_thickness")):
                        options.append((parent_seconds * (1 - old_h / next_h), {"layer_height": f"{next_h:g}", **construction_search.shell_layers(settings, next_h)}))
                    if width > 0 and (wider := round(min(nozzle * 1.25, width + .05), 2)) > width:
                        inner_wall_s = parent["raster_motion"]["bottlenecks"].get("Inner wall", {}).get("extrusion_s", 0)
                        options.append((inner_wall_s * (1 - width / wider), {"inner_wall_line_width": f"{wider:g}"}))
                    legal = [(gain, bead) for gain, bead in options
                             if (changes := _build_changes(base_project, plate, {**parent["assignment"], **bead}, region_settings.get(base_project))) is not None
                             and not any(k not in {c.key for c in changes} and base_project.get_effective(k, oid) != v for k, v in bead.items())
                             and not _guard_changes(base_project, changes, shapes, eligible, cal_caps, validated_flow, block=True, fast_context=fast_context)]
                    if legal and (best_opt := max(legal, key=lambda item: item[0]))[0] > base_result.tolerance_s:
                        child = evaluate(base_project, {**parent["assignment"], **best_opt[1]}, source="infill raster",
                                         block=True, fast_only=bool(fast_context), parent=parent)
                        raster_parent_check(child, parent, parent_seconds)

    # Fast already has a dedicated sparse raster search.
    direction_record = None
    dense_time = sum(gcode_analysis.get("bottlenecks", {}).get(role, {}).get("extrusion_s", 0)
                     for role in construction_search.DENSE_RASTERS)
    fast_direction = goals == ("fast",)
    if (base_result.gcode_path and search_end - budget_used >= 2
            and (not fast_direction or (len(eligible) == 1 and dense_time > base_result.tolerance_s))):
        direction_analysis = baseline_replay(base_result.gcode_path)
        direction_control = {"feature_motion": direction_analysis.feature_motion,
                             "tolerance_s": base_result.tolerance_s, "volumes": gcode_analysis.get("volumes", {})}
        direction_record = {"proposals": 0, "accepted": 0}
        for recipe in construction_search.direction_options(
                base_project, plate, direction_analysis, direction_control,
                {"nominal_flow": baseline_metrics["flow_cap"]}, eligible, protected_regions, sparse_rasters=not fast_direction):
            if budget_used >= search_end:
                break
            direction_record["proposals"] += 1
            if "objects" in recipe:
                objects, pinned = recipe["objects"], region_settings.get(base_project, {})
                if any("infill_direction" in base_project.object_overrides(oid) or "infill_direction" in pinned.get(oid, ()) for oid in objects):
                    continue
                changes = [Change("infill_direction", v, oid) for oid, v in sorted(objects.items())
                           if base_project.get_effective("infill_direction", oid) != v]
                if not changes:
                    continue
                candidate = evaluate(base_project, source="infill direction", piece_edits=changes)
            else:
                candidate = evaluate(base_project, recipe, source="infill direction", block=True,
                                     fast_only=bool(fast_direction and fast_context))
            if candidate is not None and any(eligible_for_goal(candidate, goal) for goal in goals):
                direction_record["accepted"] += 1

    if repair_flow:
        repair_start, tried_repairs = budget_used, set()
        limit = min(4, budget // 3, (search_end - budget_used) // 2)
        stop, floor = budget_used + limit, _placement_floors("fast")[0] / 100
        while budget_used < stop and len(tried_repairs) < limit:
            chosen = construction_repair.best_repair(
                base_project, plate, (r for r in raster_trials_measured if not r["goal_feasible"]),
                floor, select(candidates, "fast")["time_s"], base_result.tolerance_s, time_key="time_s",
                prior_fn=lambda r: r["construction_repair"],
                signature_fn=lambda r, fix: json.dumps([r["sha256"], fix], sort_keys=True), tried=tried_repairs)
            if chosen is None:
                break
            _, row, fix, signature = chosen
            tried_repairs.add(signature)
            evaluate(base_project, source="construction repair", block=True, repair=fix,
                     piece_edits=[Change(**c) for c in row["changes"]])
        if show_hints and (slices := budget_used - repair_start) > 0:
            print(f"  Construction repair used {slices} candidate {'slice' if slices == 1 else 'slices'}.", file=sys.stderr)

    if goals != ("balanced",):
        batches(balanced_heights(), search_end)

    scoped = []
    cooling_values = []
    config = gcode_analysis.get("config", {})
    if eligible and budget_used < search_end:
        if not protected_regions:
            for value in search_mod.cooling_targets(config):
                if _build_changes(base_project, plate, {"slow_down_layer_time": value}):
                    cooling_values.append(value)
                    for queue in trials.values():
                        queue.append((search_mod.COOLING_KNOB, value))
        targets = construction_repair.editable_placements(base_project, plate, protected=protected_regions)
        targets = {oid for oid in targets if search_mod.WALL_SPEEDS - base_project.object_overrides(oid).keys()}
        times = {oid: seconds for oid, row in (capacity_baseline.get("by_object") or {}).items()
                 if (seconds := row.get("deposition_s_by_feature"))}
        if len(plate_objects) == 1:
            times = {plate_objects[0]["id"]: gcode_analysis.get("feature_s", {})}
        elif targets - times.keys() and base_result.gcode_path:
            try:
                replay = baseline_replay(base_result.gcode_path)
                boxes = {o: geometry.compute_footprint(mesh) for o, mesh in
                         (triangles if len(triangles) == len(plate_objects) else piece_capacity.placements(base_project, plate)).items()}
                labels = piece_capacity.placement_labels(base_project, plate, boxes)
                groups = piece_capacity.split_roads(
                    replay, boxes, geometry_checks.plate_offset(base_project, plate, replay), labels,
                    relevant={"Inner wall", "Outer wall"})
                for oid in targets - times.keys():
                    seconds = {}
                    for i in groups[oid]:
                        role = replay.features[replay.feat[i]]
                        seconds[role] = seconds.get(role, 0) + replay.time[i]
                    times[oid] = seconds
            except (ValueError, ReplayError):
                pass
            finally:
                baseline_replay.cache_clear()
        limit = min(_first(config, "machine_max_speed_x"), _first(config, "machine_max_speed_y"))
        for oid, knob, value, evidence in search_mod.scoped_wall_speeds(
                base_project, targets, times, limit, cal_caps, resolution["time_s"]):
            scoped.append(({**knob, "object_id": oid, "evidence": evidence}, value))
        for queue in trials.values():
            queue.extend(scoped)

    remaining = search_end - budget_used
    reserve = min(remaining // 2, max((remaining + 1) // 3, 2 * len(goals)))
    sweep_end, refine_start = search_end - reserve, search_end - reserve // 2
    fast_schedule = goals == ("fast",)
    if fast_schedule and budget >= 15:
        sweep_end = min(sweep_end, refine_start - 2)
    phase_heights = {_first(base_settings.get(oid, {}), "layer_height") for oid in eligible}
    phase_nozzle = _first(gcode_analysis.get("config", {}), "nozzle_diameter")
    phase_enabled = bool(
        fast_schedule and budget >= 12 and len(phase_heights) == 1
        and construction_search.combination_eligible(next(iter(phase_heights)), phase_nozzle)
        and any(r["assignment"].get("sparse_infill_pattern") == "rectilinear"
                and r["assignment"].get("infill_direction") is not None
                and _combined_raster_changes(base_project, r, eligible, r["assignment"]["infill_direction"]) is not None
                for r in raster_candidates)
    )
    local_fast_enabled = False
    if fast_schedule and piece_measure and local_flow and raster_candidates and budget >= 12:
        local_parent = select(candidates, "fast")
        if local_parent.get("construction_parent") and local_parent.get("deposited_capacity"):
            local_fast_enabled = next(construction_repair.local_fast_trials(
                base_project, _checked_project(local_parent, plate), plate, local_parent,
                resolution["time_s"], caps=cal_caps), None) is not None
    if phase_enabled or local_fast_enabled:
        reserved = ((4 if budget >= 30 else 3) if phase_enabled else 1) + ((3 if budget >= 30 else 1) if local_fast_enabled else 0)
        sweep_end = max(budget_used, min(sweep_end, search_end - reserved))
    more_combinations = budget > default_budget
    combination_slots = min(6, remaining // 4) if more_combinations else 0
    additional_combination_trials = interaction_slices = 0
    block_stock = {**effective_values, **{k: {base_project.get_effective(k, oid) for oid in eligible} for k in BLOCK_INPUTS}}
    blocks = list(deliberate_blocks(catalog, block_stock, single_filament=len(info["filaments"]) == 1, validated_flow=validated_flow))
    if not base_result.support_s:
        blocks = [b for b in blocks if "support_type" not in b]
    block_slots = min(len(blocks), max(4, min(6, remaining // 8))) if remaining >= 20 else 0
    bead_seeds, beads = [], baseline_summary.get("wall_beads") or {}
    if (remaining >= 6 and beads.get("known") and beads.get("median_width_mm")
            and info["printer"] == A1_MINI_DEFAULTS["printer"] and info["filaments"] == [A1_MINI_DEFAULTS["filament"]]
            and len(eligible) == 1 and len(plate_objects) == 1):
        bead_oid = next(iter(eligible))
        stock = {k: Project._setting_text(v) for k, v in base_settings[bead_oid].items()}
        pinned = set(base_project.object_overrides(bead_oid))
        bead_seeds = list(joint_wall_trials(stock, pinned, strong=goals == ("strong",), caps=cal_caps))
    fast_blocks = []
    if fast_context and remaining >= 6:
        oid = next(iter(eligible))
        settings = base_settings[oid]
        if _first(settings, "wall_loops") > 1:
            fast_blocks.append({"wall_loops": "1"})
        if (height := next((h for h in (0.24, 0.26, 0.28) if _first(settings, "layer_height") < h <= _first(settings, "max_layer_height", .28)), None)) is not None:
            if (top := _first(settings, "top_shell_layers")) >= 3:
                fast_blocks.append({"layer_height": str(height), "top_shell_layers": str(int(top) - 1)})
        if base_result.support_s:
            fast_blocks.append({"enable_support": "0"})
        if sum(bool(p["objects"]) for p in info["plates"]) == 1 and fast_context["flow"] > baseline_metrics["flow_cap"] + .01:
            fast_blocks.append({"filament_max_volumetric_speed": f"{math.floor(fast_context['flow'] * 100) / 100:g}"})
        fast_blocks = fast_blocks[:min(4, remaining // 4)]
    bead_slots = min(len(bead_seeds), 4, max(1, remaining // 9)) if bead_seeds else 0
    block_slots = max(block_slots, bead_slots + len(fast_blocks))
    if block_slots:
        sweep_end = min(sweep_end, refine_start - block_slots - 1)

    goal_order, deferred, explored = itertools.cycle(goals), [], False

    def assignments(*, backfill):
        nonlocal explored
        while any(trials.values()):
            goal = next(goal_order)
            if not trials[goal]:
                continue
            explore = fast_schedule and not explored and budget_used >= (1 + search_end) // 2
            knob, value = prioritized_trial(trials[goal], gcode_analysis,
                                            [r for r in solos if r["source"] != "placement wall speed"],
                                            goal, baseline_metrics, attempted,
                                            resolution=resolution, explore=explore,
                                            ranking=policy(goal).weights, limits=policy(goal).floors)
            if "object_id" in knob:
                attempted[knob["key"]] = attempted.get(knob["key"], 0) + 1
                yield [Change(knob["key"], value, knob["object_id"])]
                continue
            if fast_schedule and not _build_changes(base_project, plate, {knob["key"]: value}, region_settings.get(base_project)):
                continue
            if (fast_schedule or goal == "balanced") and not backfill and not explore and defer_speed_probe(
                    knob, value, gcode_analysis, solos, baseline_metrics, resolution["time_s"],
                    prior=goal != "balanced"):
                deferred.append((goal, knob, value))
                continue
            if explore:
                explored = True
            attempted[knob["key"]] = attempted.get(knob["key"], 0) + 1
            yield {knob["key"]: value}

    def sweep(stop: int, *, backfill=False) -> None:
        batches(assignments(backfill=backfill), stop, "settings", solos)

    sweep(sweep_end)
    if fast_schedule and budget_used < refine_start:
        leader = select(candidates, "fast")
        if leader.get("construction_parent"):
            weights, floors = policy("fast")
            motion_solos = [r for r in solos if r["source"] != "placement wall speed" and r["assignment"].keys().isdisjoint(leader["assignment"])
                            and all(k.endswith(("_speed", "_acceleration")) for k in r["assignment"])
                            and feasible(r, floors) and baseline["time_s"] - r["time_s"] > resolution["time_s"]]
            extra = {}
            if motion_solos:
                extra = max(motion_solos, key=lambda r: _goal_gain(r, baseline, weights))["assignment"]
            elif leader_motion := leader.get("raster_motion"):
                tol = resolution["time_s"]
                motion_options = ([(k, v) for _, k, v in deferred] + trials["fast"]
                                  if local_fast_enabled and budget <= 12
                                  else [(k, v) for _, k, v in deferred])
                options = [(recoverable_seconds(k, v, leader_motion), k["key"], v) for k, v in motion_options
                           if "object_id" not in k and k["key"] not in leader["assignment"] and k["key"].endswith(("_speed", "_acceleration"))
                           and (budget <= 12 or recoverable_seconds(k, v, gcode_analysis) <= tol)]
                if options and (best_motion := max(options))[0] > tol:
                    extra = {best_motion[1]: best_motion[2]}
            if extra:
                child = evaluate(base_project, {**leader["assignment"], **extra},
                                 source="infill raster", block=True, seed=leader, parent=leader, fast_only=bool(fast_context))
                raster_parent_check(child, leader, leader["raster_replay_s"])
    if phase_enabled:
        leader = select(candidates, "fast")
        angle = leader["assignment"].get("infill_direction")
        heights = {float(leader["assignment"].get("layer_height", _first(base_settings.get(oid, {}), "layer_height")))
                   for oid in eligible}
        if (leader.get("construction_parent") and leader["assignment"].get("sparse_infill_pattern") == "rectilinear"
                and angle is not None and leader["assignment"].get("infill_combination") != "1"
                and len(heights) == 1 and construction_search.combination_eligible(next(iter(heights)), phase_nozzle)):
            phase_start, phase_edits = len(phase_trials), {}
            for direction in (float(angle) % 180, (float(angle) + 90) % 180):
                if budget_used >= search_end:
                    break
                direction = f"{direction:g}"
                if (changes := _combined_raster_changes(base_project, leader, eligible, direction)) is None:
                    continue
                before_phase = len(phase_trials)
                child = evaluate(base_project, source="infill raster phase", block=True,
                                 piece_edits=changes, parent=leader, fast_only=bool(fast_context))
                if len(phase_trials) > before_phase:
                    phase_edits[phase_trials[-1]["sha256"]] = changes
                raster_parent_check(child, leader, leader["raster_replay_s"])
            phase_rows = [r for r in phase_trials[phase_start:] if r.get("raster_volumes") and r.get("replay_s")]
            densities = {_first({"v": leader["assignment"].get(
                "sparse_infill_density", base_project.get_effective("sparse_infill_density", oid))}, "v", None)
                         for oid in eligible}
            if budget >= 30 and phase_rows and budget_used < search_end and len(densities) == 1 and None not in densities:
                best = min(phase_rows, key=lambda r: r["replay_s"])
                if (changes := phase_edits.get(best["sha256"])) is not None:
                    try_density_fix(
                        best["assignment"], leader.get("raster_volumes", {}).get("Sparse infill", 0),
                        max(r["raster_volumes"].get("Sparse infill", 0) for r in phase_rows),
                        next(iter(densities)), source="infill raster phase",
                        fast_only=bool(fast_context), parent=leader, parent_replay_s=leader["raster_replay_s"],
                        piece_edits=changes)
    if local_fast_enabled and budget_used < search_end:
        leader = select(candidates, "fast")
        if leader.get("construction_parent") and leader.get("deposited_capacity"):
            run_local_construction(leader, 3 if budget >= 30 else 1, fast_mode=True)
    block_end = min(refine_start, budget_used + block_slots)
    for items, source, opts in (
        (fast_blocks, "measured Fast construction", {"block": True, "fast_only": True}),
        (bead_seeds, "wall count and bead width", {"target": bead_oid if bead_seeds else None, "block": True, "joint_wall": True}),
    ):
        for assignment in items:
            if budget_used >= block_end or (opts.get("joint_wall") and len(bead_trials) >= bead_slots):
                break
            evaluate(base_project, assignment, source=source, **opts)

    flat_solos = [r for r in solos if r["source"] != "placement wall speed"]
    combinations = interleave_trials(
        combination_trials(flat_solos, baseline_metrics, g, resolution=resolution, ranking=policy(g).weights, limits=policy(g).floors)
        for g in goals)
    interactions = interleave_trials(
        interaction_trials(flat_solos, baseline_metrics, g, resolution=resolution,
                           ranking=policy(g).weights, limits=policy(g).floors)
        for g in goals)

    def independent_prepared():
        nonlocal interaction_slices
        def prepared_items(items, source, **options):
            for assignment in items:
                if trial := prepare(base_project, assignment, source=source, **options):
                    yield trial

        yield from itertools.islice(prepared_items(blocks, "deliberate block", block=True),
                                    max(0, block_end - budget_used))
        if any(g in ("fast", "balanced") for g in goals):
            yield from prepared_items(itertools.islice(combinations, 1), "combined settings")
        for trial in itertools.islice(prepared_items(interactions, "interaction", block=True), 2):
            interaction_slices += 1
            yield trial
        yield from prepared_items(combinations, "combined settings")

    batches(independent_prepared(), refine_start)

    def eligible_seed(c):
        return c["project"] is base_project and not c["regions"] and not c["reoriented"] and _seed_targets(c["changes"], eligible)

    def try_combination(seed, key, value, source):
        nonlocal additional_combination_trials
        if additional_combination_trials >= combination_slots or budget_used >= search_end:
            return False
        before = len(seen)
        evaluate(base_project, {**seed["assignment"], key: value}, source=source, block=True, seed=seed)
        dispatched = len(seen) > before
        additional_combination_trials += int(dispatched)
        return dispatched

    slope_region = None
    if goals == ("balanced",) and bead_seeds and budget_used < search_end:
        floors = policy("balanced").floors.copy()
        threshold = floors.pop("quality_worst")[1]
        heights = [float(s["assignment"]["layer_height"]) for s in solos
                   if s["assignment"].keys() == {"layer_height"} and float(s["assignment"]["layer_height"]) > float(stock["layer_height"])
                   and s["time_s"] < baseline["time_s"] and eligible_for_goal(s, "balanced", floors)
                   and [k for k, v in s.get("quality_floor_terms", {}).items() if v < threshold] == ["slopes"]]
        leader = select([c for c in candidates if c.get("bead_record") and eligible_seed(c)
                         and c["bead_record"]["requested_width"] > c["bead_record"]["stock_width"]], "balanced")
        if heights and leader is not baseline and (trial := layer_regions.coarser_layer_trial(
                base_project, plate, bead_oid, min(heights), args.surface_error_mm)):
            slope_region, peak = trial
            speed = joint_wall_speed(stock, {**leader["assignment"], "layer_height": peak}, cal_caps)
            if speed and ("inner_wall_speed" not in pinned or speed == stock["inner_wall_speed"]):
                evaluate(slope_region, {**leader["assignment"], "inner_wall_speed": speed},
                         source="slope-protected bead trial", regions=True, block=True,
                         target=bead_oid, joint_wall=True, parent=leader)

    if combination_slots:
        eligible_candidates, retried = [c for c in candidates if eligible_seed(c)], set()
        for goal in goals:
            weights, floors = policy(goal)
            weights = {PRIMARY_METRIC[goal]: 1} if goal in PRIMARY_METRIC else weights
            threshold, relaxed = floors["quality_worst"][1], {k: v for k, v in floors.items() if k != "quality_worst"}
            top_values = next((k["values"] for k in catalogs[goal] if k["key"] == "top_shell_layers"), ())
            near_misses = []
            for seed in eligible_candidates:
                if (seed["result"].sha256 in retried or seed["quality_worst"] >= threshold or "top_shell_layers" in seed["assignment"]
                        or [n for n, v in seed.get("quality_floor_terms", {}).items() if v < threshold] != ["top"]
                        or select([seed], goal, limits=relaxed) is not seed):
                    continue
                bound = max(_first(base_settings[oid], "top_shell_layers") for oid in _seed_targets(seed["changes"], eligible))
                if (value := min((v for v in top_values if float(v) > bound), key=float, default=None)) is not None:
                    near_misses.append((seed, value))
            for seed, value in sorted(near_misses, key=lambda t: (t[0]["quality_worst"], _goal_gain(t[0], baseline_metrics, weights)), reverse=True):
                if try_combination(seed, "top_shell_layers", value, "quality-floor retry"):
                    retried.add(seed["result"].sha256)
                    break

        def infill_trials():
            for goal in goals:
                values = next((k["values"] for k in catalogs[goal] if k["key"] == "sparse_infill_pattern"), ())
                infill_pool = [c for c in candidates if eligible_seed(c) and "sparse_infill_pattern" not in c["assignment"]
                               and {"wall_loops", "sparse_infill_density"} & c["assignment"].keys()]
                while (seed := select(infill_pool, goal)) is not baseline:
                    current = {base_project.get_effective("sparse_infill_pattern", oid) for oid in _seed_targets(seed["changes"], eligible)}
                    yield from ((seed, v) for v in values if v not in current)
                    infill_pool.remove(seed)

        next((True for seed, value in infill_trials() if try_combination(seed, "sparse_infill_pattern", value, "measured infill pattern")), None)

    def refinements(goal, leader):
        if leader.get("piece_trial") and leader.get("target") is None:
            return
        (weights, floors) = policy(goal)
        weights = {PRIMARY_METRIC[goal]: 1} if goal in PRIMARY_METRIC else weights
        project, protected = leader["project"], region_settings.get(leader["project"])
        parent_edits, parent_keys = list(leader["changes"]), {c.key for c in leader["changes"]}
        parent_assignment = _assignment_from_changes(parent_edits)
        additions = sorted((s for s in solos if _compatible_additions(parent_edits, s["changes"])
                            and eligible_for_goal(s, goal)),
                           key=lambda s: -_goal_gain(s, baseline_metrics, weights))

        def changes_for(settings):
            edits = []
            for key, value in settings.items():
                if parent_assignment.get(key) == value:
                    continue
                destinations = {c.object_id for c in parent_edits if c.key == key}
                edits.extend(c for c in _build_changes(project, plate, {key: value}, protected)
                             if not destinations or c.object_id in destinations)
            return edits

        def extend(edits):
            return _extend_scoped_edits(parent_edits, edits or [])

        if parent_edits and additions and _goal_gain(additions[0], baseline_metrics, weights) > 0:
            yield leader, extend(additions.pop(0)["changes"])
        if leader.get("bead_record"):
            for settings in joint_wall_trials(stock, pinned, seed=leader, quality_floor=floors["quality_worst"][1], caps=cal_caps):
                if (edits := changes_for(settings)) is not None:
                    yield leader, extend(edits)
        if (project is base_project and leader.get("target") is None
                and not leader.get("piece_trial") and "slow_down_layer_time" in parent_assignment):
            for knob, value in sorted(scoped, key=lambda kv: -recoverable_seconds(kv[0], kv[1], kv[0]["evidence"])):
                edits = [Change(knob["key"], value, knob["object_id"])]
                if _compatible_additions(parent_edits, edits):
                    yield leader, extend(edits)
        for settings in neighbor_trials(parent_assignment, [*catalogs[goal],
                                              {**search_mod.COOLING_KNOB, "values": cooling_values}]):
            if (edits := changes_for(settings)) is not None:
                yield leader, extend(edits)
        for solo in additions:
            yield leader, extend(solo["changes"])
        if not leader.get("block"):
            for key in parent_keys:
                yield leader, [c for c in parent_edits if c.key != key]

    union_attempts = 0
    for goal in (g for g in ("balanced", "light", "fast", "strong", "quality") if g in goals):
        if union_attempts >= 2 or budget_used >= search_end:
            break
        leader = select(candidates, goal)
        if leader is baseline or leader["project"] is not base_project:
            continue
        weights = policy(goal).weights
        for other in sorted((c for c in candidates if c is not leader and c["project"] is base_project
                             and eligible_for_goal(c, goal) and _complementary_recipes(leader, c)),
                            key=lambda c: -_goal_gain(c, baseline_metrics, weights)):
            before = len(seen)
            union_edits = list({(change.key, change.object_id): change
                                for change in [*leader["changes"], *other["changes"]]}.values())
            evaluate(base_project, source="recipe union", block=True, piece_edits=union_edits,
                     parent=leader, union_parents=(leader, other),
                     fast_only=bool(leader.get("fast_only") or other.get("fast_only")))
            if len(seen) > before:
                union_attempts += 1
                break

    while budget_used < search_end:
        before = len(seen)
        archives = [[(g, seed) for seed in refinement_archive(
            candidates, baseline_metrics, g, select([c for c in candidates if not c.get("same_as_parent")], goal=g),
            eligible=lambda c, g=g: not c.get("same_as_parent") and eligible_for_goal(c, g),
            weights=policy(g).weights,
        )] for g in goals]
        def prepared_refinements():
            for goal, seed in interleave_trials(archives):
                for leader, edits in refinements(goal, seed):
                    state, coupled, bead = leader["project"], leader.get("block", False), bool(leader.get("bead_record"))
                    leader_shapes = _plate_shapes(state, eligible)[1] if leader["reoriented"] else shapes
                    if bead:
                        flat = _assignment_from_changes(edits)
                        rate = joint_wall_speed(stock, {**flat, "layer_height": peak} if state is slope_region else flat, cal_caps)
                        if rate is None or ("inner_wall_speed" in pinned and rate != stock["inner_wall_speed"]):
                            continue
                        edits = [c for c in edits if c.key != "inner_wall_speed"]
                        edits.extend(_build_changes(state, plate, {"inner_wall_speed": rate}, region_settings.get(state)) or ())
                    assignment = _assignment_from_changes(edits)
                    prepared = prepare(state, assignment, source="block refinement" if coupled else "neighbor settings",
                             regions=leader["regions"], shape_info=leader_shapes, block=coupled,
                             target=leader.get("target"), joint_wall=bead, fast_only=bool(leader.get("fast_only")),
                             rotation=leader.get("rotation"), piece_trial=bool(leader.get("piece_trial")),
                             piece_edits=edits, parent=leader)
                    if prepared is not None:
                        yield prepared
                        break
        batches(prepared_refinements(), search_end)
        if len(seen) == before:
            break
    if deferred:
        for g, knob, value in deferred:
            trials[g].append((knob, value))
    sweep(search_end, backfill=True)

    if layout_check is not None:
        search_end += 1
        layout_parent = select(candidates, "fast")
        try:
            packed = None if layout_parent["reoriented"] else plate_layout.compact(_checked_project(layout_parent, plate), plate)
        except (ValueError, OSError, ET.ParseError) as exc:
            print(f"  Layout trial unavailable: {exc}")
        else:
            if packed is not None and (trial := evaluate(packed, {}, source="plate layout")) is not None:
                trial["assignment"] = layout_parent["assignment"]
        if budget_used < search_end:
            sweep(search_end, backfill=True)

    if rejected := run_stats.get()["rejections"]:
        print("Skipped before slicing: " + ", ".join(f"{reason} ({n})" for reason, n in rejected.items()))

    raw_output = args.output is not None and args.output.suffix.lower() == ".gcode"
    verification = _ExportVerification(budget, budget_used, len(goals), retry_slots, orca=orca)
    wall_errors = (ValueError, KeyError, IndexError, OSError, RuntimeError, subprocess.SubprocessError,
                   ArithmeticError, zipfile.BadZipFile, ET.ParseError, EOFError, zlib.error)

    def replay_walls(winner, state, verified, work, record, selected_replay):
        try:
            ceiling, protected = inner_walls.wall_limits(state, base_project, plate, cal_caps,
                                                         gcode_analysis.get("config", {}).get("inner_wall_speed"))
        except ValueError as exc:
            record["edit_unavailable"], ceiling, protected = str(exc), 0., []
        if winner["source"] == "plate layout":
            record["edit_unavailable"] = "retain verified native layout motion"
        return inner_walls.run(
            verified, work, ceiling, protected, quality_base, "fast", _shell_minimums(base_settings),
            winner["reoriented"], record, shell_depth=_shell_sampling_depth(base_settings),
            fast_minimums=fast_context["minimums"] if winner.get("fast_only") else None,
            include_native=True, selected_replay=selected_replay)

    compare_native = thermal.native_comparator(base_result.gcode_path, thermal.matched_cooling(cal_entries)[0])

    def check_fresh_winner(verified, winner, goal, provenance, candidate_project, check_metrics, *, ranked, piece_winner):
        metrics, fresh_beads, quality_failure = {}, {}, None
        if verified.sha256 != candidate_project.sha256 or verified.plate != plate:
            raise ValueError("fresh slice does not identify the selected editable recipe")
        slicer.check_fresh_slice(verified, provenance)
        if not verified.gcode_path:
            raise geometry_checks.GeometryEvidenceError("missing fresh toolpath")
        analysis, summary = None, None
        searched, path = winner["result"], verified.gcode_path
        if (path.suffix == ".gcode" and searched.gcode_path and searched.gcode_path.suffix == ".gz"
                and verified.sha256 == searched.sha256 and verified.plate == searched.plate
                and verified.version == searched.version and searched.gcode_sha256):
            with path.open("rb") as stream:
                fresh_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if fresh_hash == searched.gcode_sha256:
                if latest_replay and latest_replay[0][0] == fresh_hash:
                    analysis = latest_replay[0][1]
                    count("fresh_replays_avoided")
                if check_metrics:
                    depth = float(_shell_sampling_depth(base_settings))
                    summary = _read_cached_summary(_summary_cache_path(searched.gcode_path, depth), fresh_hash)
        if analysis is None:
            analysis = motion.analyze(path)
        if baseline_geometry_failure:
            check_recovery_mesh(candidate_project, analysis)
        else:
            _check_candidate_mesh(candidate_project, plate, analysis)
        if check_metrics:
            local_target = winner.get("local_construction_target")
            floors = candidate_floors(winner, goal)
            if winner is baseline and not (strong_capacity or piece_compare or local_baseline):
                floors.pop("deposited_capacity_pct", None)
            metrics, fresh_beads = assess_record(
                verified, candidate_project, winner, piece=piece_winner, check_flow=winner is not baseline,
                include_capacity=goal in orientation_goals or "deposited_capacity_pct" in floors,
                layout=winner["source"] == "plate layout", analysis=analysis, summary=summary,
                log_prefix=f"Fresh slice ({'OrcaSlicer' if orca else 'Studio'}): ")
            if metrics is not None and winner is baseline:
                metrics["stiffness_pct"] = baseline["stiffness_pct"]
            if metrics is not None and local_target is not None and not protected_placements_unchanged(
                    winner["construction_parent"], metrics, local_target):
                return metrics, fresh_beads, "fresh local construction changed a protected placement"
            if metrics is None:
                quality_failure = "failed the search quality or printability checks"
            elif not feasible(metrics, floors):
                missed = [f"{k}={metrics.get(k)} requires {op}{b:g}"
                          for k, (op, b) in floors.items() if not feasible(metrics, {k: (op, b)})]
                if "quality_worst" in floors and not feasible(metrics, {"quality_worst": floors["quality_worst"]}):
                    evidence = metrics.get("quality_evidence") or {}
                    if terms := evidence.get("floor_terms"):
                        missed.append(_quality_floor_detail(evidence, min(terms, key=terms.get)))
                quality_failure = f"failed the search quality or printability checks ({', '.join(missed)})"
        if quality_failure:
            prefix = "fresh baseline" if winner is baseline and not ranked and not piece_winner else "fresh export"
            return metrics, fresh_beads, f"{prefix} {quality_failure}"
        fresh_candidate = {**winner, **metrics, "result": verified, "time_s": verified.total_s, "grams": verified.grams}
        if winner.get("union_parents") and not _union_beats_parents(
                fresh_candidate, winner["union_parents"], goal, policy(goal).weights, resolution):
            return metrics, fresh_beads, "fresh slice did not improve both recipe parents"
        if parent := winner.get("construction_parent"):
            if winner.get("local_goal"):
                if select([fresh_candidate], goal, starting=parent) is parent:
                    return metrics, fresh_beads, "fresh slice did not improve its construction parent"
            else:
                if construction_search.compare_replay_time(
                    {"replay_s": winner["construction_parent_replay_s"], "tolerance_s": parent["result"].tolerance_s},
                    {"replay_s": _replay_seconds(metrics, verified.gcode_path), "tolerance_s": verified.tolerance_s},
                )["verdict"] != "faster":
                    return metrics, fresh_beads, "fresh slice did not improve its raster parent"
        if not ranked and winner is not baseline and select([fresh_candidate], goal) is baseline:
            return metrics, fresh_beads, "fresh slice lost the optimization gain"
        if check_metrics:
            provenance["flow_near_cap_s"] = metrics.get("near_cap_s")
        return metrics, fresh_beads, None

    def stock_replay_breakdown(seconds, features):
        return export.replay_breakdown(
            (baseline_summary.get("wall_beads") or {}).get("replay_s"),
            gcode_analysis.get("feature_s"), seconds, features)

    def experimental_finalist(goal, state, verified, winner, metrics, wall_package, work, trials):
        from . import path_strategies, reinforcement
        from .runtime import replay_with_paths

        native, _, base, paths = replay_with_paths(verified.gcode_path)
        env = path_strategies.rewrite_envelope(state, plate, native.config, len(info["filaments"]))
        data = verified.gcode_path.read_bytes()
        if any(native.features[f] in deposition.PART for f in native.uncertain_extrusion_features):
            raise ValueError("cannot establish unconditional native part deposition")
        groups = list(deposition.runs(paths, data.splitlines(keepends=True)))
        rotation = winner.get("rotation") or section_scoring.IDENTITY
        known = metrics.get("deposited_capacity") or {}

        def stress(oid, mesh, offset, local_groups):
            if any(g[0].feature == "Sparse infill" for g in local_groups):
                cases = ((known.get("by_object") or {}).get(oid, known)).get("load_cases")
                try:
                    if not cases and rotation == section_scoring.IDENTITY:
                        cases, _, _ = piece_capacity.prepare_body_loads(
                            args.input.with_suffix(".loads.json"), input_sha, oid, mesh)
                    if cases:
                        field = reinforcement.targets(triangles.get(oid, mesh) if winner["reoriented"] else mesh, cases)
                        return field, field.pop("voxels"), rotation, (*offset, 0)
                except (*wall_errors, ImportError):
                    pass
            return None, [], rotation, (*offset, 0)

        folder = work / "experimental"
        folder.mkdir()
        path = folder / f"plate_{plate}.gcode"
        model = replace(verified, folder=folder, gcode_compressed=False)
        incumbent = {**winner, **metrics, "grams": verified.grams, "time_s": native.total_s}
        if wall_package:
            record = wall_package[1]
            seconds = next(trial["time_s"] for trial in record["trials"] if trial["increase_pct"] == record["selected_pct"])
            incumbent = {"time_s": seconds, "grams": winner["result"].grams}
        reference = {**baseline_metrics, "time_s": baseline_summary["wall_beads"]["replay_s"]}
        best = None

        @cache
        def capacity_comparison():
            if len(state.objects_on_plate(plate)) == 1:
                return _strong_capacity(state, input_sha, plate, verified, lambda _: native)
            compare, parent = piece_capacity.comparison(
                state, input_sha, plate, native, _shell_sampling_depth(base_settings), measure_only=True)
            return lambda state, replay: compare(state, replay, capacity_only=True), parent["deposited_capacity"]

        for oid, space, name, propose in path_strategies.placement_proposals(state, plate, base, paths, groups, env, stress):
            trial = {"strategy": name, "object_id": oid}
            trials.append(trial)
            try:
                variant = propose()
                final, result, replay, _, changes = deposition.replay_variant(data, space, variant, path, model)
                deposition.checked_road_metrics(result, replay, env)
                evidence = _check_candidate_mesh(state, plate, replay)
                if not evidence.get("closed_mesh_sections") or not evidence.get("all_placements_sampled"):
                    raise ValueError("missing attributable closed mesh sections for the plate")
                digest = sha256_bytes(final)
                result = replace(result, total_s=replay.total_s, gcode_sha256=digest)
                measured, _ = assess_record(result, state, winner, piece=bool(winner.get("piece_trial")),
                                            layout=winner["source"] == "plate layout", analysis=replay,
                                            log_prefix="Experimental toolpath (replay): ")
                if measured is None:
                    raise ValueError("rewrite failed goal measurements")
                after = measured.get("deposited_capacity") or {}
                before = known
                if not before:
                    compare, before = capacity_comparison()
                    if compare is None or before.get("weakest_capacity_ratio") is None:
                        raise ValueError("rewrite has no measurable parent capacity")
                    after = compare(state, replay)["deposited_capacity"]
                if (ratio := after.get("weakest_capacity_ratio")) is None or not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError("rewrite has no comparable deposited capacity")
                section_scoring.check_load_paths(
                    {"deposited_capacity": before, "sections": before.get("sections", ())},
                    {"deposited_capacity": after, "sections": after.get("sections", ())})
                candidate = {**winner, **measured, "time_s": replay.total_s, "grams": result.grams}
                trial.update(status="replayed", time_s=replay.total_s, grams=result.grams,
                             deposited_capacity_ratio=ratio, **changes)
                if goal == "fast" and not feasible(
                    {"deposited_capacity_pct": 100 * ratio}, {
                        "deposited_capacity_pct": goal_policy("fast", raster_piece=True).floors["deposited_capacity_pct"],
                    },
                ):
                    trial.update(status="rejected", reason="rewrite falls below the Fast deposited-capacity floor")
                    continue
                if not eligible_for_goal(candidate, goal):
                    continue
                primary = PRIMARY_METRIC.get(goal)
                weights = policy(goal).weights
                if primary and not (goal == "strong" and piece_compare) and not search_mod._clears_resolution(
                    candidate, incumbent, {primary: 1}, resolution
                ):
                    continue
                if not primary and _goal_gain(candidate, incumbent, weights) <= 0:
                    continue
                chosen = (piece_capacity.rank_pieces([incumbent, candidate])
                          if goal == "strong" and piece_compare else
                          select_winner([candidate], reference, incumbent, weights, None,
                                        primary=primary, resolution=resolution))
                if chosen is not candidate:
                    continue
                if goal in path_outputs:
                    package = folder / "winner.gcode.3mf"
                    staged = folder / "candidate.gcode.3mf"
                    sliced_package.write(staged, state, result, replay, final, replay.total_s)
                    _, code = verify_package(staged, final, replay.total_s, result)
                    staged.replace(package)
                    trial.update(package=path_outputs[goal].name, package_sha256=sha256_bytes(package.read_bytes()),
                                 package_plate=1, bambu_plate_import=True, bambu_info_exit=code)
                incumbent = candidate
                best = final, replay, result, trial
            except (*wall_errors, ImportError) as exc:
                trial.update(status="rejected", reason=str(exc))
        return best

    def stage_winner(stack, goal, output, baseline_output, winner, verification, *,
                     fallback=False, wall_package=None, piece_winner=False, checked_project=None, try_next=False):
        piece_winner = piece_winner or bool(winner.get("piece_trial"))
        sidecar, changes = export.output_provenance(output), winner["changes"]
        candidate_project = checked_project if checked_project is not None else _checked_project(winner, plate)
        out_data, measured = candidate_project.data, winner["result"]
        output_sha = measured.sha256

        print(f"Selected {goal} {winner['source']} {winner['assignment']}: {measured.total_s:.1f}s, {measured.grams:.2f}g")
        if goal != "fast" and not winner["reoriented"]:
            print(f"  Quality index {winner['quality_index']:.2f}, lowest stiffness index {winner['stiffness_pct']} (baseline 100)")
        if measured.warning:
            print(f"  Slicer warning: {measured.warning}")
        provenance = {
            "project": info["file"], "sha256": input_sha, "output_sha256": output_sha, "plate": plate, "goal": goal,
            "slicer_version": measured.version, "time_s": measured.total_s, "grams": measured.grams,
            "warning": measured.warning, "filament_g": measured.filament_g,
            **{k: winner.get(k) for k in ("support_g", "support_mm3", "flush_g", "flow_cap", "bridges_mm", "overhang_mm2", "longest_bridge_mm")},
            **{f"base_{k}": baseline[k] for k in ("support_g", "support_mm3", "flush_g", "bridges_mm", "overhang_mm2", "longest_bridge_mm")},
            "baseline_slice_variation": {"samples": base_result.samples, "time_s": base_result.noise_s,
                                         "grams": base_result.noise_g},
            "baseline_bottlenecks": gcode_analysis.get("bottlenecks", {}),
            "baseline_opening_deviations": (run_stats.get() or {}).get("baseline_opening_deviations", []),
            "travel_s": gcode_analysis.get("feature_s", {}).get("Travel"),
            "tolerance_s": max(base_result.tolerance_s, measured.tolerance_s, 0.015 * measured.total_s),
            **{k: (None if winner["reoriented"] else winner[k]) for k in ("quality_index", "quality_worst", "stiffness_pct")},
            "stiffness_by_object": winner.get("stiffness_by_object", {}),
            "assignment": winner["assignment"], "search_source": winner["source"],
            "changes": [vars(c) for c in changes], "regions_applied": winner["regions"], "reoriented": winner["reoriented"],
            "orientation_normals": orientation_normals, "rotation": winner.get("rotation"), "orientation_retry": orientation_retry,
            "adaptive_surface_error_mm": args.surface_error_mm, "quality_comparable": not winner["reoriented"],
            "quality_proxy": winner.get("quality_proxy"), "quality_version": quality_base.get("v"),
            "flow_evidence_version": 2, "flow_near_cap_s": winner.get("near_cap_s"),
            "base_time_s": base_result.total_s, "base_grams": base_result.grams, "bbox": _part_bbox(measured),
            "calibration": {"time_scale": cal_time, "filament_scale": cal_mass, "caps": cal_caps,
                            "samples": cal_time["samples"], "machine": args.machine},
        }
        provenance.update(
            **({"local_construction_target": winner["local_construction_target"]} if winner.get("local_construction_target") is not None else {}),
            **({"construction_parent": {"sha256": p["result"].sha256, "assignment": p["assignment"],
                                        "changes": [vars(c) for c in p["changes"]], "replay_s": winner["construction_parent_replay_s"]}}
               if (p := winner.get("construction_parent")) else {}),
            **({"quality_shell_probes": quality_shell_probes} if quality_shell_probes else {}),
            **({"phase_trials": phase_trials} if phase_trials else {}),
            **({"construction_repair": winner.get("construction_repair"), "raster_trials": raster_trials_measured} if raster_trials_measured else {}),
            **({"orientation_normals_by_object": normals_by_piece,
                "orientation_target": winner.get("target") if winner["reoriented"] else None} if piece_winner else {}),
            **({"union_parents": [
                {"sha256": p["result"].sha256, "assignment": p["assignment"], "time_s": p["time_s"],
                 "grams": p["grams"], "tolerance_s": p["result"].tolerance_s,
                 **{k: p.get(k) for k in ("quality_index", "quality_worst", "stiffness_pct", "deposited_capacity_pct")}}
                for p in winner["union_parents"]]} if winner.get("union_parents") else {}),
        )
        if baseline_output:
            experiment = sha256_bytes(f"{base_result.sha256}:{output_sha}:{plate}:{measured.version}".encode()) if base_result.sha256 != output_sha else None
            provenance.update(experiment=experiment, variant="optimized")
            comparison = export.baseline_provenance(
                plate, goal, experiment, base_project.sha256, base_result, args.machine,
                project=info["file"], sha256=input_sha, support_g=baseline["support_g"],
                tolerance_s=max(base_result.tolerance_s, 0.015 * base_result.total_s), bbox=base_bbox,
                flow_evidence_version=2, flow_cap=baseline["flow_cap"], flow_near_cap_s=baseline["near_cap_s"])

        print(f"Verifying a fresh slice of the staged {goal} export...")
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".opt3mf-", dir=output.parent)))
        staged_project, staged_provenance = work / "output.3mf", work / "output.provenance.json"
        staged_project.write_bytes(out_data)
        local_parent = winner.get("construction_parent") if winner.get("local_construction_target") is not None else None
        if local_parent is not None:
            parent_project, parent_path = _checked_project(local_parent, plate), work / "parent.3mf"
            parent_path.write_bytes(parent_project.data)

            def check_parent(res):
                if res.sha256 != local_parent["result"].sha256 or res.version != local_parent["result"].version:
                    return None, {}, "fresh construction parent identity changed"
                if issues := _slice_issues(res, base_result.warning):
                    return None, {}, ", ".join(issues)
                comp = lambda s, g, r, t: _check_placement(
                    piece_measure, local_flow, goals[0] if winner.get("local_goal") else "fast", s, g, r, t,
                    result=res, check_flow=True, check_actual=True, record_timing=not winner.get("local_goal"))
                m = measure_candidate(res, parent_project, piece_compare=comp)
                return (m, {}, None) if m is not None else (None, {}, "fresh construction parent failed placement checks")

            required = 2 + int(not baseline_geometry_failure and verification.baseline_slice is None)
            if verification.remaining_fresh_slices() < required:
                reason = "no fresh slices available for construction parent, winner and fallback"
                if baseline_geometry_failure:
                    reason = "no fresh slices available for construction parent and winner"
            else:
                (parent_work := work / "parent-slice").mkdir()
                try:
                    verified_parent, parent_metrics, _, _, reason = verification.verify(
                        parent_path, plate, check_parent, gcode_dir=parent_work, allow_retry=False)
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    reason = f"fresh construction parent failed: {exc}"
            if reason:
                if try_next or wall_package is not None or baseline_geometry_failure:
                    raise _FreshQualityFailure(reason)
                path, record, files = stage_winner(stack, goal, output, baseline_output, baseline, verification, fallback=True)
                record["fallback_reason"] = reason
                return path, record, files
            parent = {**local_parent, **parent_metrics, "result": verified_parent,
                      "time_s": verified_parent.total_s, "grams": verified_parent.grams}
            parent_replay_s = _replay_seconds(parent_metrics, verified_parent.gcode_path)
            winner = {**winner, "construction_parent": parent,
                      "construction_parent_replay_s": parent_replay_s}
            provenance["construction_parent"].update(
                fresh_time_s=verified_parent.total_s, fresh_grams=verified_parent.grams,
                fresh_replay_s=parent_replay_s)
        check_metrics = bool(quality_base or (goal in orientation_goals and strong_capacity) or piece_winner
                             or winner.get("placement_shell") or winner.get("raster_piece") or winner.get("fast_only")
                             or winner["source"] == "plate layout" or winner.get("local_goal"))
        thermal_change = thermal.native_settings_changed(base_project, candidate_project)
        check = partial(check_fresh_winner, winner=winner, goal=goal, provenance=provenance,
                        candidate_project=candidate_project, check_metrics=check_metrics,
                        ranked=wall_package is not None, piece_winner=piece_winner)
        try:
            verified, metrics, fresh_beads, observations, reason = verification.verify(
                staged_project, plate, check, gcode_dir=work,
                reuse_baseline=fallback,
                allow_retry=not piece_winner and local_parent is None and (winner is baseline or verification.remaining_fresh_slices() > 2),
                retry_quality_floor=(lambda m: m is not None
                    and not feasible(m, {"quality_worst": policy(goal).floors["quality_worst"]})
                    and feasible(m, {k: v for k, v in policy(goal).floors.items() if k not in ("quality_worst", "deposited_capacity_pct")}))
                    if goal == "quality" and winner is baseline and wall_package is None and not piece_winner else None)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            reason = f"fresh export failed: {exc}"
        if reason:
            if try_next or wall_package or (piece_winner and goal == "strong") or winner is baseline or baseline_geometry_failure:
                raise _FreshQualityFailure(reason)
            if verification.baseline_slice is None and verification.remaining_fresh_slices() <= 0:
                raise _FreshQualityFailure(f"{reason}; no fresh slice available for baseline fallback")
            fallback_winner = (winner.get("construction_parent") if winner.get("local_construction_target") is not None else None) or baseline
            print(f"  {goal}: {reason}. Verifying the parent fallback.")
            try:
                path, record, files = stage_winner(stack, goal, output, baseline_output, fallback_winner, verification,
                                                   fallback=fallback_winner is baseline)
            except (OSError, RuntimeError, ValueError) as exc:
                raise _FreshQualityFailure(f"{reason}; fallback failed: {exc}") from exc
            record["fallback_reason"] = reason
            return path, record, files
        if thermal_change:
            provenance["native_thermal_comparison_source"] = "fresh_editable_slice"
            try:
                provenance["native_thermal_comparison"] = compare_native(verified.gcode_path)
            except (OSError, RuntimeError, ValueError, ReplayError):
                provenance["native_thermal_comparison"] = "unresolved"
        provenance["native_slicing"] = {"stock": base_result.native_diagnostics, "winner": verified.native_diagnostics}
        if breakdown := stock_replay_breakdown(metrics.get("replay_s"), metrics.get("feature_s")):
            provenance["replay_breakdown"] = breakdown
        if winner is baseline:
            verification.baseline_slice = verified
        provenance["structural_metric"] = structural_metric
        if goal == "balanced" and balanced_bending:
            provenance["bending_stiffness_pct"] = metrics.get("bending_stiffness_pct")
            provenance["balanced_structural_score_basis"] = (
                "bending stiffness" if metrics.get("bending_stiffness_pct") is not None else "deposited capacity")
        for key in ("quality_index", "quality_worst", "stiffness_pct", "stiffness_by_object",
                    "support_g", "support_mm3", "flush_g", "bridges_mm", "overhang_mm2", "longest_bridge_mm",
                    "balanced_piece_quality", "piece_geometry", "quality_evidence", "local_parent_evidence", "orientation_geometry"):
            if key in metrics and (not winner["reoriented"] or key not in ("quality_index", "quality_worst", "stiffness_pct")):
                provenance[key] = metrics[key]
        if "orientation_geometry" in metrics:
            provenance["quality_proxy"] = metrics["quality_proxy"]
        if winner["source"] == "plate layout":
            provenance["layout_parent_time_s"] = layout_parent["result"].total_s
        if (winner["source"] == "plate layout" or winner.get("raster_piece") or winner.get("fast_only")
                or goal in ("strong", "light") or (allow_reorient and goal in orientation_goals)
                or structural_metric == "deposited_capacity_pct"):
            evidence = metrics.get("deposited_capacity", capacity_baseline)
            provenance.update(deposited_capacity=evidence, deposited_capacity_pct=metrics.get("deposited_capacity_pct"))
            if (ratio := evidence.get("weakest_capacity_ratio")) is not None:
                print(f"  Modeled deposited capacity: {ratio:.3f}× baseline")
            for oid, mp in (evidence.get("by_object") or {}).items():
                print(f"    Placement {oid}: {mp['weakest_capacity_ratio']:.3f}× baseline")
        if goal == "fast":
            structural = {k: b for k, b in candidate_floors(winner, goal).items() if k in ("stiffness_pct", "deposited_capacity_pct")}
            provenance["fast_checks"] = {
                "structural_floors": structural,
                "single_placement_construction": "verified" if winner.get("fast_only") else "unavailable" if fast_unavailable else "available_not_used",
                **({"reason": fast_unavailable} if fast_unavailable else {}),
                **({"hardware_preset": fast_context["hardware_preset"]} if fast_context and "hardware_preset" in fast_context else {}),
                **fast_infill}
            labels = {"stiffness_pct": "proxy stiffness", "deposited_capacity_pct": "measured deposited capacity"}
            print("  Fast structural floors: " + ", ".join(f"{labels[k]} {op}{f:g}%" for k, (op, f) in structural.items()))
            if fast_unavailable:
                print(f"  Single-placement Fast construction checks unavailable: {fast_unavailable}")
        if winner.get("fast_only"):
            provenance["fast_construction"] = {
                "geometry": metrics["fast_geometry"], "shell": metrics["fast_shell"],
                "baseline_shell": {face: quality_base.get(face) for face in ("top", "bottom")},
                "air": metrics["fast_air"], "baseline_air": quality_base.get("air"),
                "capacity": metrics["deposited_capacity"], "flow_limit": fast_context["flow"],
                "flow_sources": fast_context["flow_sources"], "flow_evidence": metrics.get("fast_flow"),
                "shell_minimums": fast_context["minimums"],
                "air_allowance_absolute_or_relative": {"bridges_mm": [.5, .10], "longest_bridge_mm": [.5, .05], "area_mm2": [1., .10]}}
        provenance.update(time_s=verified.total_s, grams=verified.grams, filament_g=verified.filament_g,
                          improvement_pct=0.0 if winner is baseline else round(100 * (base_result.total_s - verified.total_s) / base_result.total_s, 1),
                          fresh_verification={"time_s": verified.total_s, "grams": verified.grams, "observations_s": observations,
                                              "search_time_s": measured.total_s, "search_grams": measured.grams})
        calibrated = _cal.predict(verified.total_s, verified.grams, cal_time, cal_mass)
        if calibrated["tier"] == "PHYSICAL_CALIBRATED":
            provenance["calibrated_time_s"] = calibrated["calibrated_time_s"]
            print(f"  Calibrated time: {calibrated['calibrated_time_s']}s (n={calibrated['samples']})")
        if cal_mass["tier"] == "PHYSICAL_CALIBRATED" and calibrated["calibrated_grams"] is not None:
            provenance["calibrated_grams"] = calibrated["calibrated_grams"]
            print(f"  Calibrated total filament: {calibrated['calibrated_grams']}g (n={cal_mass['samples']})")
        times = [measured.total_s, *observations]
        if max(times) - min(times) <= 2 * provenance["tolerance_s"]:
            provenance["time_range_s"] = [min(times), max(times)]
        if bead_trials:
            provenance["joint_walls"] = {
                "stock": beads, "trials": bead_trials, "verified": fresh_beads or None,
                "configured_flow": baseline["flow_cap"], "print_validated_flow": validated_flow or None,
                "interpretation": "Physical stiffness and bonding are unmeasured.",
                **({"change_from_stock": {
                    "filament_g": verified.grams - base_result.grams,
                    **{f"inner_wall_{k}": fresh_beads["measured"][k] - beads[k] for k in ("paths", "length_mm", "volume_mm3")},
                }} if fresh_beads else {})}
        custom = None
        if experimental_paths:
            trials = provenance["toolpath_variants"] = []
            try:
                custom = experimental_finalist(goal, candidate_project, verified, winner, metrics, wall_package, work, trials)
            except (*wall_errors, ImportError) as exc:
                trials.append({"status": "skipped", "reason": str(exc)})
            if custom:
                final, replay, material, trial = custom
                trial["selected"] = True
                if baseline_output:
                    experiment = sha256_bytes(f"{base_result.sha256}:{output_sha}:{plate}:{material.gcode_sha256}".encode())
                    provenance["experiment"] = comparison["experiment"] = experiment
                provenance["replay_breakdown"] = stock_replay_breakdown(replay.total_s, replay.time_by_feature())
                if not raw_output:
                    provenance["sliced_package"] = {
                        **trial, "status": "accepted", "plate": plate, "project_sha256": output_sha,
                        "final_gcode_sha256": material.gcode_sha256, "filament_g": material.filament_g,
                        "toolpath_rewritten": True,
                    }
            elif not trials:
                trials.append({"status": "skipped", "reason": "no attributable editable deposition"})
        artifact = staged_project
        if raw_output:
            if verified.gcode_path is None:
                raise RuntimeError("fresh verification did not leave a G-code toolpath")
            artifact = work / "output.gcode"
            if custom:
                artifact.write_bytes(final)
                provenance.update(time_s=replay.total_s, grams=material.grams, filament_g=material.filament_g)
            else:
                shutil.copyfile(verified.gcode_path, artifact)
            with artifact.open("rb") as stream:
                provenance.update(output_format="gcode", verified_project_sha256=output_sha,
                                  output_sha256=hashlib.file_digest(stream, "sha256").hexdigest())
        files = [(artifact, output), (staged_provenance, sidecar)]
        if custom and goal in path_outputs:
            files.append((work / "experimental" / "winner.gcode.3mf", path_outputs[goal]))
        elif wall_package:
            staged_pkg, record = wall_package
            record["before"]["quality_floor_terms"] = metrics.get("quality_floor_terms")
            provenance["inner_walls"] = record
            files.append((staged_pkg, wall_outputs[goal]))
        if baseline_output:
            paired_work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".opt3mf-", dir=baseline_output.parent)))
            files.extend(export.stage_baseline(paired_work, baseline_output, base_project.data, comparison))
        return staged_provenance, provenance, files

    fast_package_change = None

    def stage_fast(stack, output, baseline_output, verification):
        nonlocal fast_package_change
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".opt3mf-replay-", dir=output.parent)))
        leaders = sorted((c for c in candidates if eligible_for_goal(c, "fast")),
                         key=lambda c: (c["result"].total_s, c["result"].grams, c["result"].sha256))
        shortlist = {base_result.sha256: baseline}
        for c in leaders:
            shortlist.setdefault(c["result"].sha256, c)
            if len(shortlist) == 4:
                break
        diagnostics, ranked = {"status": "unavailable", "finalists": []}, []

        def stage_package(entry, candidate, state, package, record, result, source, data, seconds, finish_revisits, replay):
            entry.update(status="ranked", replay_time_s=seconds, native_replay_time_s=record["before"]["time_s"],
                         source_gcode_sha256=record["source_gcode_sha256"], gcode_sha256=record["final_gcode_sha256"],
                         selected_pct=record["selected_pct"])
            sliced_package.write(package, state, result, source, data, seconds)
            package.with_name("selected.gcode").write_bytes(data)
            breakdown = stock_replay_breakdown(seconds, replay.time_by_feature() if replay is not None else None)
            ranked.append((entry, candidate, state, package, record, result, finish_revisits, breakdown))

        def retry_native(entry, candidate, state, package, record, reason):
            entry["edit_rejection"] = reason
            result = replace(candidate["result"], folder=package.parent, gcode_compressed=False)
            data = slicer.read_verified_gcode(result.gcode_path, result.gcode_sha256)
            source = motion.analyze(result.gcode_path, track_deposition=True)
            if candidate.get("fast_only"):
                entry["flow_evidence"] = _checked_fast_flow(result, source, fast_context)
            seconds = source.total_s
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("native replay produced an invalid time estimate")
            native_trial = inner_walls.native_trial({**record["before"], "time_s": seconds})
            record["trials"] = [native_trial, *(t for t in record["trials"] if t["increase_pct"] != 0)]
            finish = inner_walls.defer_revisits(record["before"], native_trial, source, source)
            record.update(selected_pct=0, time_s=seconds, edit_rejection=reason, final_gcode_sha256=result.gcode_sha256)
            stage_package(entry, candidate, state, package, record, result, source, data, seconds, finish, source)

        for index, (digest, candidate) in enumerate(shortlist.items()):
            result = package_result = candidate["result"]
            entry = {"project_sha256": digest, "control": candidate is baseline, "assignment": candidate["assignment"],
                     "native_time_s": result.total_s, "grams": result.grams, "status": "unavailable"}
            diagnostics["finalists"].append(entry)
            record = {"status": "skipped", "plate": plate, "slicer_version": result.version, "project_sha256": result.sha256}
            try:
                data, state = slicer.read_verified_gcode(result.gcode_path, result.gcode_sha256), _checked_project(candidate, plate)
                (folder := work / str(index)).mkdir()
                package = folder / "inner-walls.gcode.3mf"
                (folder / f"plate_{plate}.gcode").write_bytes(data)
                measured = replace(result, folder=folder, gcode_compressed=False)
                selected_replay = []
                final, source, selected, _, finish_revisits = replay_walls(
                    candidate, state, measured, folder, record, selected_replay)
                seconds = selected["time_s"]
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("replay produced an invalid time estimate")
                if record["source_gcode_sha256"] != result.gcode_sha256:
                    raise ValueError("replay source differs from the measured slice")
                if record["final_gcode_sha256"] != sha256_bytes(final):
                    raise ValueError("selected replay bytes differ from their recorded SHA-256")
                analysis = selected_replay[0] if selected_replay else None
                if candidate.get("fast_only"):
                    (checked := folder / "package-check").mkdir()
                    exact_result = replace(package_result, folder=checked, gcode_compressed=False)
                    (checked / f"plate_{plate}.gcode").write_bytes(final)
                    try:
                        analysis = analysis if analysis is not None else motion.analyze(exact_result.gcode_path)
                        entry["flow_evidence"] = _checked_fast_flow(exact_result, analysis, fast_context)
                    except wall_errors as exc:
                        if final == data:
                            raise
                        retry_native(entry, candidate, state, package, record, str(exc))
                        continue
                stage_package(entry, candidate, state, package, record, package_result, source, final, seconds, finish_revisits, analysis)
            except wall_errors as exc:
                entry.update(status="unavailable", reason=str(exc))
                if index == 0 and "replay_time_s" not in entry:
                    diagnostics["reason"] = f"control replay unavailable: {exc}"
                    break

        while ranked:
            ranked.sort(key=lambda r: (r[0]["replay_time_s"], r[0]["grams"], r[0]["project_sha256"]))
            entry, candidate, state, package, record, package_result, finish_revisits, breakdown = ranked.pop(0)
            required = 1 if candidate is baseline else (3 if candidate.get("local_construction_target") is not None else 2)
            if verification.remaining_fresh_slices() < required:
                entry.update(status="unverified", reason="insufficient fresh slices with stock fallback reserved")
                continue
            try:
                selected_bytes = package.with_name("selected.gcode").read_bytes()
                if sha256_bytes(selected_bytes) != record.get("final_gcode_sha256"):
                    raise ValueError("selected replay bytes differ from their recorded SHA-256")
                _, import_code = verify_package(package, selected_bytes, entry["replay_time_s"],
                                                package_result if package_result.filament_g else None)
                record.update(status="accepted", package=wall_outputs["fast"].name,
                              package_sha256=sha256_bytes(package.read_bytes()),
                              package_plate=1, bambu_plate_import=True, bambu_info_exit=import_code,
                              **({"grams": package_result.grams, "filament_g": package_result.filament_g} if package_result.filament_g else {}))
            except wall_errors as exc:
                reason = str(exc)
                if record["final_gcode_sha256"] != record["source_gcode_sha256"]:
                    try:
                        retry_native(entry, candidate, state, package, record, reason)
                        continue
                    except wall_errors as native_exc:
                        reason = str(native_exc)
                entry.update(status="package_failed", reason=reason)
                continue
            try:
                staged = stage_winner(stack, "fast", output, baseline_output, candidate, verification,
                                      wall_package=(package, record), checked_project=state)
            except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                entry.update(status="fresh_verification_failed", reason=str(exc))
                continue
            if finish_revisits is not None:
                finish_revisits()
            entry["status"] = "selected"
            diagnostics.update(status="selected", winner_sha256=entry["project_sha256"])
            staged[1]["fast_finalists"] = diagnostics
            if staged[1].get("sliced_package"):
                return staged
            native_slicing = staged[1]["native_slicing"]
            native_slicing["fresh_editable_slice"] = native_slicing["winner"]
            native_slicing["winner"] = package_result.native_diagnostics
            staged[1].pop("replay_breakdown", None)
            if breakdown is not None:
                staged[1]["replay_breakdown"] = breakdown
            fast_package_change = savings(diagnostics["finalists"][0]["native_replay_time_s"], base_result.grams,
                                          entry["replay_time_s"], package_result.grams)
            return staged

        diagnostics.setdefault("reason", "no ranked toolpath passed package and fresh editable verification")
        print(f"  Fast replay selection unavailable: {diagnostics['reason']}")
        if verification.remaining_fresh_slices() <= 0:
            raise _FreshQualityFailure("Fast replay failed and no fresh slice remains for the editable fallback")
        try:
            failed = {e["project_sha256"] for e in diagnostics["finalists"] if e["status"] == "fresh_verification_failed"}
            winner = baseline if verification.remaining_fresh_slices() == 1 else select(
                [c for c in candidates if c["result"].sha256 not in failed], goal="fast")
            staged = stage_winner(stack, "fast", output, baseline_output, winner, verification)
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            raise _FreshQualityFailure(f"Fast replay failed and the editable fallback could not verify: {exc}") from exc
        staged[1]["inner_walls"] = {"status": "skipped", "plate": plate, "slicer_version": base_result.version,
                                    "project_sha256": staged[1]["output_sha256"], "reason": diagnostics["reason"]}
        staged[1]["fast_finalists"] = diagnostics
        return staged

    def stage_goal(stack, goal, output, baseline_output, verification):
        if not baseline_geometry_failure:
            if goal == "strong":
                if strong_unavailable:
                    raise _FreshQualityFailure(strong_unavailable)
                if piece_compare:
                    try:
                        return piece_capacity.verify_pieces(
                            [c for c in candidates if eligible_for_goal(c, "strong")], baseline, verification.remaining_fresh_slices,
                            lambda w: stage_winner(stack, "strong", output, baseline_output, w, verification, piece_winner=True))
                    except (ValueError, RuntimeError, OSError) as exc:
                        raise _FreshQualityFailure(str(exc)) from exc
            if goal == "fast" and goal in wall_outputs:
                return stage_fast(stack, output, baseline_output, verification)
        remaining, rejection = list(candidates), None
        stock_slot = int(not baseline_geometry_failure and verification.baseline_slice is None)
        while verification.remaining_fresh_slices() > stock_slot:
            winner = select(remaining, goal=goal)
            if winner is baseline:
                break
            remaining.remove(winner)
            required = 1 + int(winner.get("local_construction_target") is not None)
            if verification.remaining_fresh_slices() < required + stock_slot:
                continue
            with ExitStack() as attempt:
                try:
                    staged = stage_winner(attempt, goal, output, baseline_output, winner, verification, try_next=True)
                except _FreshQualityFailure as exc:
                    rejection = str(exc)
                    print(f"  Finalist rejected: {rejection}")
                    continue
                stack.enter_context(attempt.pop_all())
                return staged
        if baseline_geometry_failure:
            raise _FreshQualityFailure(rejection or (
                f"baseline geometry rejected: {baseline_geometry_failure}; "
                f"no valid result in {geometry_recovery_trials} geometry-changing trials"))
        staged = stage_winner(stack, goal, output, baseline_output, baseline, verification,
                              fallback=rejection is not None or verification.remaining_fresh_slices() == 0)
        if rejection is not None:
            staged[1]["fallback_reason"] = rejection
        return staged

    with ExitStack() as stack:
        staged, failed_goals = _stage_verified_goals(stack, outputs, comparisons, verification, stage_goal, allow_partial=joint)
        stats = run_stats.get()
        runtime = {**stats["runtime"],
                   "search_slice_overhead_s": max(0., stats["runtime"].get("slice_and_cache_s", 0.) - stats["runtime"].get("search_slicer_subprocess_s", 0.)),
                   "search_time_tolerance_s": resolution["time_s"], "rejection_reasons": dict(stats["rejections"])}
        for staged_provenance, record, files in staged:
            record.update(
                budget_used=verification.slices_used, slices_used=fresh_slices + verification.slices_used - budget_used, jobs=getattr(args, "jobs", 1),
                peak_slice_jobs=max(1, processes.peak) if processes else 1, search="adaptive",
                more_combinations=more_combinations, additional_combination_slots=combination_slots,
                additional_combination_trials=additional_combination_trials, interaction_slices=interaction_slices,
                runtime_breakdown=dict(runtime), optimizer_wall_s=round(time.monotonic() - started, 3),
                goal_floor_rejections=sum(not feasible(c, candidate_floors(c, record["goal"])) for c in candidates),
                **counters,
                **({"rejected_raster_correction": rejected_raster_correction} if rejected_raster_correction else {}),
                **({"infill_direction": direction_record} if direction_record is not None else {}))
            staged_provenance.write_text(json.dumps(record, indent=2) + "\n")
        published = [pair for _, _, files in staged for pair in files]
        published_paths = {dst for _, dst in published}
        companions = [(p, export.output_provenance(outputs[g]))
                      for g, p in (*wall_outputs.items(), *path_outputs.items()) if p in published_paths]
        export.publish_outputs(published, input_path=args.input, input_target=input_target,
                               outputs=(*outputs.values(), *comparisons.values()), companions=companions)
    for path in path_outputs.values():
        if path in published_paths:
            print(f"Verified experimental print package at {path}. Print this package to use the rewrite.")
    if show_hints:
        for path, _ in companions:
            if path in path_outputs.values():
                continue
            print(f"  Print {path} to use the verified toolpath. Use --no-optimize-inner-walls to skip replay next time.", file=sys.stderr)
    for goal, output in outputs.items():
        if goal in failed_goals:
            continue
        print(f"Verified {goal} {'G-code' if raw_output else 'project'} at {output} ({verification.slices_used}/{budget} budget used).")
        if goal == "fast" and fast_package_change:
            print(f"Verified Fast print package at {wall_outputs[goal]}.")
        if goal in comparisons:
            print(f"Saved paired print baseline to {comparisons[goal]}.")
    records = {record["goal"]: record for _, record, _ in staged}
    for record in records.values():
        export.print_replay_breakdown(record.get("replay_breakdown"))
    if joint:
        print(f"\nNative slice estimates\n{'Goal':<10} {'Print time':>14}  {'Material':>10}  {'Result':<24}  Change vs. original")
        print(f"{'Original':<10} {_duration(base_result.total_s):>14}  {base_result.grams:8.2f} g  Baseline")
        for goal in goals:
            if goal in failed_goals:
                print(f"{goal.title():<10} {'—':>14}  {'—':>10}  No verified export")
                continue
            record = records[goal]
            result_text = ("Kept original" if record["search_source"] == "baseline"
                           else f"{record['deposited_capacity_pct'] - 100:+.1f}% modeled capacity"
                           if goal == "strong" and record.get("deposited_capacity_pct") is not None else "Verified")
            change = savings(base_result.total_s, base_result.grams, record["time_s"], record["grams"])
            print(f"{goal.title():<10} {_duration(record['time_s']):>14}  {record['grams']:8.2f} g  {result_text:<24}  {change}")
            if goal == "fast" and fast_package_change:
                print(f"  Fast print package vs. original: {fast_package_change}.")
    else:
        record = records[args.goal]
        change = savings(base_result.total_s, base_result.grams, record["time_s"], record["grams"])
        if fast_package_change:
            print(f"Fast editable vs. original: {change}.\nFast print package vs. original: {fast_package_change}.")
        else:
            print(f"Compared to original: {change}.")
    return 2 if failed_goals else 0
