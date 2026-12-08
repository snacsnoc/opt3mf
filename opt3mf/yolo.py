"""Search Bambu settings for lower replay time and higher modeled capacity."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import multiprocessing
import os
import pickle
import re
import shutil
import signal
import subprocess
import tempfile
import zipfile
import zlib
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict
from functools import cache, partial
from itertools import chain, product
from pathlib import Path
from xml.etree import ElementTree as ET

from . import (
    calibration, construction_repair, construction_search, deposition, export, geometry, inner_walls,
    path_strategies, project_input, project_rotation, quality, regions, reinforcement,
    sliced_package, slicer, thermal,
)
from .gcode import EXTRUDE, RETRACT, TRAVEL, UNRETRACT, WIPE, MachineLimitError, WallTrace, _first, _tool_setting, analyze, deposition_digest, envelope
from .geometry_checks import GeometryFailure, HoleIntrusion, check_geometry, mesh_identity, plate_offset, verification_signature
from .project import OBJECT_KEYS, Change, Project, find_bambu_profiles, flatten_preset
from .runtime import cpu_pool
from .runtime import (
    bed_dimensions, check_positive_finite, count as count_event, distinct_normal, duration, key,
    measure_toolpath, placement_offset, read_json_cache, run_stats, savings,
    sha256_bytes as digest, timed, verify_package, write_json_atomic, write_json_cache,
)
from .search import WALL_SPEEDS as _LOCAL_WALL_SPEEDS, cooling_targets, scoped_wall_speeds
from .section_scoring import IDENTITY, PART, check_load_paths, prepare_load_cases, rank, section_proxies

ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError,
          ET.ParseError, zipfile.BadZipFile, EOFError, zlib.error)


@cache
def _source_fingerprint():
    directory = Path(__file__).parent
    return digest(b"".join(p.read_bytes() for p in sorted(directory.iterdir())
                           if p.suffix in {".py", ".cpp", ".c", ".so", ".pyd"}))


def _catalog_value(setting, limit, diagnostics, tolerance, *, defect_cap=math.inf, reverse=False):
    from .search import A1_MINI_CATALOG, recoverable_seconds

    knob = next(k for k in A1_MINI_CATALOG if k["key"] == setting)
    values = reversed(knob["values"]) if reverse else knob["values"]
    return next((v for v in values if float(v) <= limit and float(v) < defect_cap
                 and recoverable_seconds(knob, v, diagnostics) > tolerance), None)


def bridge_speed_probe(baseline, speed_limit, tolerance, *, defect_cap=math.inf):
    feature = baseline.feature_motion.get("Bridge", {})
    diagnostics = {"config": baseline.config, "feature_s": {"Bridge": feature.get("extrusion_s", 0)},
                   "bottlenecks": baseline.feature_motion}
    value = _catalog_value("bridge_speed", speed_limit, diagnostics, tolerance, defect_cap=defect_cap)
    return {"settings": {"bridge_speed": value}} if value is not None else None


def motion_probes(baseline, speed_limit, pinned, defect_caps, tolerance, bridge):
    from .search import A1_MINI_CATALOG, native_motion_catalog, recoverable_seconds

    diagnostics = {"config": baseline.config, "bottlenecks": baseline.feature_motion}
    probes, infill, infill_gain = [], {}, 0.
    for knob in native_motion_catalog(A1_MINI_CATALOG, baseline.config, pinned, speed_limit):
        key = knob["key"]
        if key == "bridge_speed" and bridge:
            probes.append((recoverable_seconds(knob, bridge["settings"][key], diagnostics), "bridge speed", bridge))
        if "speed_ceiling" not in knob:
            continue
        options = [(recoverable_seconds(knob, v, diagnostics), v) for v in knob["values"]
                   if float(v) < defect_caps.get(key, math.inf)]
        gain, value = max(options, key=lambda item: item[0], default=(0, None))
        if gain <= tolerance:
            continue
        if key == "inner_wall_speed":
            probes.append((gain, "inner wall speed", {"settings": {key: value}}))
        else:
            infill[key] = value
            infill_gain += gain
    if infill:
        probes.append((infill_gain, "interior speed", {"settings": infill}))
    return sorted(probes, key=lambda item: -item[0])


def _covered_opening_trials(control_geometry, families, orientation_coverage, config, *, initial_poses):
    failure = control_geometry.get("failure") or {}
    if failure.get("kind") != "opening_covered" or (failure.get("deepest") or {}).get("role") != "Outer wall":
        return None
    distinct = {recipe["pose"] for _, recipe in orientation_coverage}
    trials = [*orientation_coverage, *(("orientation", r) for r in families.get("orientation", ()) if r["pose"] not in distinct)]
    clearance = [("hole clearance", r) for r in families.get("hole clearance", ())]
    trials[initial_poses:initial_poses] = clearance[:1]
    trials.extend(clearance[1:])
    if gen := next((r for r in families.get("perimeters", ()) if r["settings"]["wall_generator"] != config.get("wall_generator")), None):
        trials.append(("perimeters", gen))
    heights = set()
    for r in families.get("layer height", ()):
        if (h := float(r["settings"]["layer_height"])) != _first(config, "layer_height") and h not in heights and len(heights) < 2:
            heights.add(h)
            trials.append(("layer height", r))
    trials.extend(("regional layers", r) for r in families.get("regional layers", ()) if r.get("region") == "adaptive")
    return trials


def _opening_recovery_yaw(control_geometry, orientations, rotations, *, eligible):
    if not eligible or (control_geometry.get("failure") or {}).get("kind") != "opening_crosscut":
        return None
    return next((r for r in orientations if math.dist(rotations[r["pose"]][1][2], IDENTITY[2]) < 1e-9
                 and math.dist(rotations[r["pose"]][1][0], IDENTITY[0]) > 1e-9), None)


def _opening_recovery_trial(yaw, history, tried, config, env, tolerance, defect_caps):
    if yaw is None:
        return None
    if key(yaw) not in tried:
        return "orientation", yaw, None
    parent = next((row for row in history if row["recipe"] == yaw), None)
    if parent is None or parent.get("geometry_feasible") is not True:
        return None

    from .search import raster_trials

    motion, tol = parent["feature_motion"], max(tolerance, parent.get("tolerance_s", 0))
    diagnostics = {"config": config, "bottlenecks": motion}
    pair = {k: v for k, limit in (("bridge_speed", env["speed"]), ("outer_wall_acceleration", env["acceleration"]))
            if (v := _catalog_value(k, limit, diagnostics, tol, defect_cap=defect_caps.get(k, math.inf), reverse=True)) is not None}
    raster = next(raster_trials(motion, tol), None)
    width, stock_width, speed = 1.5 * _first(config, "nozzle_diameter"), _first(config, "inner_wall_line_width"), _first(config, "inner_wall_speed")
    wall = ({"inner_wall_line_width": f"{width:g}", "inner_wall_speed": str(round(min(speed * stock_width / width, env["speed"])))}
            if 0 < stock_width < width and speed > 0 and env["speed"] > 0 else None)
    for family, settings in (("recovered pose motion", pair), ("recovered pose raster", raster),
                             ("recovered pose walls", wall), ("recovered pose walls and motion", {**wall, **pair} if wall and pair else None)):
        if settings and (recipe := combine(yaw, {"settings": settings})) is not None and key(recipe) not in tried:
            return family, recipe, parent
    return None


def seeds(control, env, rotations, can_change_global, *, protected_regions=False):
    cfg = control["config"]
    nozzle = _first(cfg, "nozzle_diameter")

    def setting(family, **opts):
        return family, {"settings": {k: f"{v:g}" if isinstance(v, (float, int)) else v for k, v in opts.items()}}

    from .search import A1_MINI_CATALOG, FEATURE_MOTION_KEYS, native_motion_catalog, wall_pairs, raster_trials

    for recipe in raster_trials(control.get("motion", {}), control.get("resolution_s", 0)):
        yield setting("infill raster", **recipe)

    pairs = tuple(wall_pairs(nozzle))
    yield from (setting("wall geometry", wall_loops=count) for count in (2, 3, 4, 5))
    for count, width in pairs:
        yield setting("wall geometry", wall_loops=count, inner_wall_line_width=width)
    for walls, width in pairs[:3]:
        if 0 < env["min_layer"] <= (h := min(env["max_layer"], nozzle * (0.7 if walls == 2 else 0.5))) and env["speed"] > 0:
            yield setting("multi-start construction", wall_loops=walls, inner_wall_line_width=width,
                          layer_height=round(h, 3), sparse_infill_pattern="gyroid" if walls == 2 else "cubic",
                          sparse_infill_density="12%" if walls == 2 else "28%", infill_direction=0,
                          wall_generator="classic", top_shell_layers=3, bottom_shell_layers=2,
                          inner_wall_speed=round(env["speed"] * 0.75), enable_support=0)
    yield from (("orientation", {"pose": i}) for i in range(len(rotations)))
    yield from (("regional layers", {"region": mode}) for mode in ("adaptive", "reinforce"))
    # Try patterns and angles at stock density to isolate their effect.
    yield from (setting("infill", infill_direction=d, sparse_infill_pattern=p) for d, p in ((0, "rectilinear"), (90, "cubic"), (45, "gyroid")))
    if control.get("motion", {}).get("Sparse infill", {}).get("extrusion_s", 0) > 0:
        yield setting("adaptive cubic", sparse_infill_pattern="adaptivecubic")
    yield from (setting("infill density", sparse_infill_density=f"{d}%") for d in (10, 25, 35))
    yield from (setting("layer height", layer_height=round(h, 3)) for h in (nozzle * 0.7, nozzle * 0.4, nozzle * 0.6)
                if env["min_layer"] <= h <= env["max_layer"] + 1e-9)
    yield from (setting("skin", top_shell_layers=n, bottom_shell_layers=n, top_shell_thickness="0", bottom_shell_thickness="0") for n in (1, 2, 4))
    yield setting("supports", enable_support="1")
    yield from (setting("supports", enable_support=e, support_type=k, support_on_build_plate_only="1")
                for e, k in ((0, "normal(auto)"), (1, "tree(auto)")))
    yield setting("adhesion", brim_type="no_brim", brim_width="0")
    yield from (setting("seam position", seam_position=position) for position in ("aligned", "nearest", "back"))
    yield from (setting("perimeters", wall_generator=g, wall_sequence=o)
                for o, g in product(("inner wall/outer wall", "outer wall/inner wall"), ("arachne", "classic")))
    if env["speed"] > 0:
        yield from (setting("motion", inner_wall_speed=env["speed"] * v, sparse_infill_speed=env["speed"] * v,
                            bridge_speed=min(50, env["speed"]), overhang_4_4_speed=min(15, env["speed"])) for v in (0.5, 0.85))
    extra = {"outer_wall_speed", "outer_wall_acceleration", "top_surface_speed", "top_surface_acceleration",
             "internal_solid_infill_speed", "internal_solid_infill_line_width", "sparse_infill_line_width",
             "infill_combination", "overhang_2_4_speed", "overhang_3_4_speed", "enable_height_slowdown",
             "support_style", "support_base_pattern_spacing", "support_interface_top_layers",
             "support_interface_spacing", "support_speed", "support_interface_speed"}
    extra |= FEATURE_MOTION_KEYS
    if control.get("solid_infill_mm3") != 0:
        extra.add("internal_solid_infill_pattern")
    relative = {k["key"]: k["values"] for k in native_motion_catalog(A1_MINI_CATALOG, cfg, set(), env["speed"])}
    for knob in A1_MINI_CATALOG:
        k = knob["key"]
        if k not in extra or k not in cfg or (knob["scope"] == "print-wide" and not can_change_global):
            continue
        for value in reversed(list(dict.fromkeys([*relative.get(k, ()), *knob["values"]]))):
            if (k.endswith("_speed") and float(value) > env["speed"]) or (k.endswith("_acceleration") and float(value) > env["acceleration"]):
                continue
            opts = {k: value, **({"enable_support": "1"} if k.startswith("support_") else {}),
                    **({"support_type": "normal(auto)"} if k == "support_style" and value == "snug" else {})}
            yield setting(knob.get("feature", k), **opts)
    if not can_change_global:
        return
    if not protected_regions:
        for seconds in sorted(cooling_targets(cfg), key=int):
            yield setting("layer cooling", slow_down_layer_time=seconds)
        if not env.get("multi_filament"):
            # Skipping a retract can also skip its Z-hop
            if (_first(cfg, "z_hop", math.inf) == 0 and _first(cfg, "filament_z_hop", 0) == 0
                    and 0 <= _first(cfg, "retraction_minimum_travel", math.inf) < 3):
                yield setting("short-travel retraction", retraction_minimum_travel=3)
            if _first(cfg, "wipe") == 1 and _first(cfg, "wipe_distance") > 1:
                yield setting("shorter wipe", wipe_distance=1)
    if env["acceleration"] > 0:
        yield setting("acceleration", inner_wall_acceleration=env["acceleration"],
                      sparse_infill_acceleration=env["acceleration"],
                      internal_solid_infill_acceleration=env["acceleration"],
                      **{f"machine_max_acceleration_{a}": env["acceleration"] for a in ("x", "y")
                         if 0 < _first(cfg, f"machine_max_acceleration_{a}") < env["acceleration"]})
    if env["experimental_flow"] > env["nominal_flow"] > 0:
        yield from (setting("flow", filament_max_volumetric_speed=round(env["nominal_flow"] + f * (env["experimental_flow"] - env["nominal_flow"]), 2))
                    for f in (0.5, 1))
    yield from (setting("temperature and cooling", nozzle_temperature=t, fan_min_speed=fan, fan_max_speed=max(fan, _first(cfg, "fan_max_speed")))
                for delta, fan in ((10, 45), (-5, 90)) if env["temp_low"] <= (t := _first(cfg, "nozzle_temperature") + delta) <= env["temp_high"])


def combine(a, b, *, replace=False):
    a_set, b_set = a.get("settings", {}), b.get("settings", {})
    if (not replace and (any(k in a and k in b and a[k] != b[k] for k in ("pose", "region", "allocation", "repair"))
                         or any(a_set[k] != b_set[k] for k in a_set.keys() & b_set.keys()))
            or ("repair" in a and "repair" in b and a["repair"] != b["repair"])):
        return None
    out = {**a, **b}
    if a_set or b_set:
        out["settings"] = {**a_set, **b_set}
        if out["settings"].get("support_style") == "snug" and out["settings"].get("support_type", "").startswith("tree"):
            return None
    if "object_settings" in a or "object_settings" in b:
        objects = {oid: dict(opts) for oid, opts in a.get("object_settings", {}).items()}
        for oid, opts in b.get("object_settings", {}).items():
            prior = objects.setdefault(oid, {})
            if not replace and any(prior[k] != opts[k] for k in prior.keys() & opts.keys()):
                return None
            prior.update(opts)
        out["object_settings"] = objects
    return out if out != a else None


def measured_gain_pair(parents, control, tried):
    """Combine measured gains whose parent settings are present in the recipe."""

    def edits(recipe):
        return {(None, name): value for name, value in recipe.get("settings", {}).items()} | {
            (oid, name): value for oid, settings in recipe.get("object_settings", {}).items()
            for name, value in settings.items()
        }

    rows = [row for row in parents if row["recipe"] and row["recipe"].keys() <= {"settings", "object_settings"}
            and row.get("geometry_feasible") is not False
            and row.get("machine_feasible") is not False]
    references = [(control, {}), *((row, edits(row["recipe"])) for row in rows)]
    by_sha = {row["sha256"]: (row, settings) for row, settings in references}
    gains = []
    for row, settings in references[1:]:
        parent_sha = row.get("construction_search", {}).get("parent_sha256") or row.get("search_parent_sha256")
        # Prefer the recorded parent, otherwise compare the closest measured subset.
        if parent_sha:
            parent, parent_settings = by_sha.get(parent_sha, (None, {}))
        else:
            parent, parent_settings = max(
                ((ref, before) for ref, before in references if before.items() < settings.items()),
                key=lambda ref: len(ref[1]), default=(None, {}))
        if (parent is None or parent.get("geometry_feasible") is False
                or parent.get("machine_feasible") is False
                or not parent_settings.items() < settings.items()):
            continue
        added = settings.keys() - parent_settings.keys()
        if _productive_trial(row, parent):
            gain = (row["score"] - parent["score"]) / abs(parent["score"] or 1)
            recipe = {}
            for oid, name in sorted(added, key=lambda k: (k[0] is not None, k[0] or "", k[1])):
                target = (recipe.setdefault("settings", {}) if oid is None
                          else recipe.setdefault("object_settings", {}).setdefault(oid, {}))
                target[name] = settings[oid, name]
            gains.append((gain, parent_settings, recipe))
    gains.sort(key=lambda item: -item[0])
    for leader, leader_settings in references[1:]:
        if not _productive_trial(leader, control):
            continue
        compatible = [recipe for _, before, recipe in gains if before.items() <= leader_settings.items()]
        joint = leader["recipe"]
        for recipe in compatible:
            if combined := combine(joint, recipe):
                joint = combined
        if joint != leader["recipe"] and key(joint) not in tried:
            return joint, leader
        for recipe in compatible:
            if (joint := combine(leader["recipe"], recipe)) and key(joint) not in tried:
                return joint, leader


def geometry_failure_site(message, kind, evidence=None):
    if evidence:
        loc = ", ".join(str(round(v)) for v in evidence.get("feature_bounds_mm", ()))
        return f"{evidence['kind']} ({loc})" + (f" near Z {round(z)} mm" if (z := evidence.get("z_mm")) is not None else "")
    z = re.match(r"layer \d+ at Z ([-.\d]+)(?: mm)?: ", message)
    feature = re.sub(r"-?\d+(?:\.\d+)?", lambda m: str(round(float(m[0]))), message[z.end():] if z else message)
    return f"{kind}: {feature}" + (f" near Z {round(float(z[1]))} mm" if z else "")


def _absent_motion_feature(recipe, reference, config):
    if reference is None or recipe.keys() != {"settings"}:
        return False
    parent = reference.get("recipe", {})
    if parent.keys() - {"settings"}:
        return False
    effective = {**config, **parent.get("settings", {})}
    changed = {k for k, v in recipe["settings"].items()
               if Project._setting_text(effective.get(k)) != Project._setting_text(v)}
    # Other catalog settings can control several Studio roles, including perimeter paths.
    if len(changed) != 1 or not changed <= {"sparse_infill_speed", "sparse_infill_acceleration"}:
        return False
    motion, times = reference.get("feature_motion"), reference.get("feature_s")
    return bool(motion and times and "Sparse infill" not in motion and "Sparse infill" not in times)


def _proposal_prior(recipe, reference, config):
    from .search import A1_MINI_CATALOG, _flow_speed_ceiling, material_prior, native_motion_catalog, recoverable_seconds

    if reference is None or recipe.keys() != {"settings"}:
        return None
    original = reference.get("recipe", {})
    if original.keys() - {"settings"}:
        return None
    parent_settings = original.get("settings", {})
    child_settings = recipe["settings"]
    changed = parent_settings.keys() | child_settings.keys()
    effective = {k: str(v) if isinstance(v, (int, float)) else v
                 for k, v in {**config, **parent_settings}.items()}
    analysis = {"config": effective, "feature_s": reference.get("feature_s", {}),
                "bottlenecks": reference.get("feature_motion", {}),
                "volumes": reference.get("volume_by_feature", {}),
                "support_mm3": reference.get("support_mm3", reference.get("volume_by_feature", {}).get("Support")),
                "flow": {"cap": reference.get("configured_flow", _first(effective, "filament_max_volumetric_speed"))}}
    seconds = reference.get("replay_s", 0)
    if seconds <= 0:
        return None
    priors = []
    for knob in A1_MINI_CATALOG:
        name = knob["key"]
        if name not in changed or name not in effective:
            continue
        feature = knob.get("feature")
        if feature and feature not in analysis["feature_s"] and feature not in analysis["bottlenecks"]:
            continue
        target = child_settings.get(name, config.get(name))
        if target is None:
            continue
        value = str(target)
        if value == str(effective[name]):
            continue
        if (name == "filament_max_volumetric_speed" and not analysis["bottlenecks"]
                or name.endswith("_acceleration") and knob.get("feature") not in analysis["bottlenecks"]):
            continue
        if name.endswith(("_speed", "_acceleration")):
            try:
                if float(value) < float(effective[name]):
                    continue
            except (ValueError, TypeError):
                continue
        # Bound this proposal even when the parent already exceeds the stock catalog speeds.
        bounded = native_motion_catalog([{**knob, "values": [value]}], effective, set())
        if not bounded:
            continue
        if name in ("top_surface_speed", "outer_wall_speed"):
            bounded[0]["speed_ceiling"] = _flow_speed_ceiling(effective, name, math.inf)
        volume_share = (sum(analysis["volumes"].values()) / reference["plate_volume_mm3"]
                        if reference.get("plate_volume_mm3") else 1)
        priors.append(min(.25, recoverable_seconds(bounded[0], value, analysis, cruise_only=False) / seconds)
                      + material_prior(knob, analysis) * volume_share)
    return max(priors) if priors else None


def next_trial(families, history, *, exclude=None, family_weights=None, relevance=None, family_gains=None,
               pending=()):
    tried = {key(r["recipe"]) for r in chain(history, pending)}
    counts, peak = Counter(r["family"] for r in pending), defaultdict(float)
    for r in history:
        if r.get("gcode_sha256") or "score" in r:
            counts[r["family"]] += 1
        if "score" in r:
            peak[r["family"]] = max(peak[r["family"]], r["score"])
    if family_gains is not None:
        peak = defaultdict(float, family_gains)
    measured_settings = {k for row in history if "score" in row and row.get("gcode_sha256")
                         for k in row["recipe"].get("settings", {})}
    exploration = 2 * math.log(2 + counts.total())
    options = []
    for family, recipes in families.items():
        pool = recipes() if callable(recipes) else recipes
        if (recipe := next((r for r in pool if key(r) not in tried and (exclude is None or not exclude(r))), None)) is not None:
            v = counts[family]
            settings = recipe.get("settings", {})
            # Break equal exploration scores with an unmeasured, isolated setting.
            isolated = (not v and recipe.keys() == {"settings"} and len(settings) == 1
                        and measured_settings.isdisjoint(settings))
            prior = relevance(family, recipe) if relevance else None
            score = peak[family] * (family_weights or {}).get(family, 1) + math.sqrt(exploration / (1 + v))
            options.append((v == 0, score, isolated, prior, family, recipe))
    if not options:
        return None
    estimates = [prior for _, _, _, prior, _, _ in options if prior is not None and prior > 0]
    neutral = sum(estimates) / len(estimates) if estimates else 0
    return max(options, key=lambda o: (o[0], o[1] + (neutral if o[3] is None else o[3]), o[2]))[-2:]


def _unsupported_flow(row, env, control):
    replay = row.get("peak_replay_flow_by_tool", {})
    uncertain = row.get("uncertain_motion_flow_by_tool", {})
    stock = {tool: peak for tool, peak in control.get("peak_replay_flow_by_tool", {}).items()
             if tool not in control.get("uncertain_motion_flow_by_tool", {})}
    if env.get("multi_filament"):
        # Print logs validate a flow cap only for single-filament prints.
        for tool, peak in row["peak_commanded_flow_by_tool"].items():
            nominal = _tool_setting(env, "filament_max_volumetric_speed", int(tool), 0)
            supported = max(nominal, stock.get(tool, 0))
            if max(replay.get(tool, peak), uncertain.get(tool, 0)) > supported * 1.001:
                return f"tool {tool} flow exceeds stock replay or nominal flow ({supported:g} mm3/s)"
        return None
    supported = max((cap for cap in (env["nominal_flow"], env["calibrated_flow"], *stock.values())
                     if 0 < cap < math.inf), default=0)
    if not supported:
        return "no usable filament flow limit or stock replay bound"
    peak = max(replay.values(), default=row.get("peak_commanded_flow", 0))
    peak = max(peak, max(uncertain.values(), default=0))
    if peak > supported * 1.001:
        return f"flow exceeds stock replay, nominal or calibrated flow ({supported:g} mm3/s)"


def _productive_trial(row, parent):
    if "score" not in row or row.get("geometry_feasible") is False:
        return False
    resolution = construction_search.compare_replay_time(parent, row)["resolution_s"]
    seconds = row["replay_s"] + row.get("wasted_time_per_success_s", 0)
    return row["score"] * math.sqrt(seconds / (seconds + resolution)) > parent["score"]


def _search_feedback(row, reference, feasible, measured_hashes, measured_deposition):
    deposition = (row.get("deposition_sha256"), row.get("replay_s"), row.get("grams"))
    novel = row.get("gcode_sha256") not in measured_hashes and (
        not deposition[0] or deposition not in measured_deposition)
    productive = reference is not None and feasible and novel and _productive_trial(row, reference)
    gain = None
    if reference is not None and "score" in row:
        gain = (row["score"] - reference["score"]) / abs(reference["score"] or 1) if productive else 0
    return novel, productive, gain


def _recipe_changes(state, plate, recipe):
    from .construction_repair import LOCAL_SETTINGS, editable_placements

    changes, local = [], recipe.get("object_settings", {})
    if local:
        editable = editable_placements(state, plate)
        for oid, opts in local.items():
            if oid not in editable or not opts or any(k not in LOCAL_SETTINGS | _LOCAL_WALL_SPEEDS or not state.has_key(k) for k in opts):
                raise ValueError(f"invalid construction override for placement {oid}")
    for k, v in recipe.get("settings", {}).items():
        if k in OBJECT_KEYS:
            from .optimize import _build_changes

            changes.extend(c for c in _build_changes(state, plate, {k: v})
                           if k not in local.get(c.object_id, {}))
        elif state.get_effective(k) != v:
            changes.append(state.print_setting_change(k, v))
    changes.extend(Change(k, v, oid) for oid, opts in sorted(local.items())
                   for k, v in sorted(opts.items()) if state.get_effective(k, oid) != v)
    inactive_support_keys = {"support_type", "support_on_build_plate_only"}
    if any(c.key in inactive_support_keys for c in changes):
        edits = {(c.object_id, c.key): Project._setting_text(c.value) for c in changes}
        inactive = {oid for oid in state.editable_objects(plate)
                    if edits.get((oid, "enable_support"), state.get_effective("enable_support", oid)) == "0"
                    and edits.get((oid, "raft_layers"), state.get_effective("raft_layers", oid)) == "0"}
        changes = [c for c in changes if c.object_id not in inactive or c.key not in inactive_support_keys]
    return changes


def _rotation_lookup(project, plate, rotations, *, max_bytes=128 * 1024**2):
    cached, cached_bytes = OrderedDict(), 0

    def rotated_pose(pose):
        nonlocal cached_bytes
        if pose in cached:
            cached.move_to_end(pose)
            count_event("rotated_project_cache_hits")
            ET.register_namespace("", project_rotation.NS_CORE)
            return cached[pose]
        with timed("project_rotation_s"):
            data = project_rotation.create_rotated_3mf(project, *rotations[pose], plate, diagnose=True)
        if data is not None and (size := len(data)) <= max_bytes:
            while cached_bytes + size > max_bytes:
                cached_bytes -= len(cached.popitem(last=False)[1])
            cached[pose] = data
            cached_bytes += size
        return data

    return rotated_pose


@timed("recipe_preparation_s")
def apply_recipe(project, plate, recipe, rotations, sections, surface_error, *, rotated_pose=None):
    state = project
    if "pose" in recipe:
        pose = recipe["pose"]
        data = rotated_pose(pose) if rotated_pose is not None else project_rotation.create_rotated_3mf(project, *rotations[pose], plate, diagnose=True)
        if not data:
            raise ValueError("pose rejected: unresolved placement or mesh")
        state = Project(project.path, data=data)
    if changes := _recipe_changes(state, plate, recipe):
        state = state.with_settings(changes, plate)
    if mode := recipe.get("region"):
        local_sections = ({oid: geometry.section_bands(mesh) for oid, mesh in geometry.iter_placement_triangles(io.BytesIO(state.data))}
                          if "pose" in recipe and mode == "reinforce" else sections)
        if (region := regions.with_regions(state, plate, goal="strong" if mode == "reinforce" else "fast",
                                           sections=local_sections, surface_error_mm=surface_error, experimental=True)) is None:
            raise ValueError("no eligible region for this geometry")
        state = region
    if repair := recipe.get("repair"):
        from .construction_repair import apply
        state = apply(state, plate, repair)
    if field := recipe.get("allocation"):
        state = reinforcement.add_modifiers(state, plate, field, rotations[recipe["pose"]][1] if "pose" in recipe else IDENTITY)
    return state


def observations(result, a, cases, rotation, single, env, offset, section_cache=None, *, fingerprint=None, components=None):
    from .piece_capacity import measure_body_sections

    volumes, lengths, widths, effective_widths, bounds, above, peak = deposition.checked_road_metrics(result, a, env)
    _, fingerprint, measured_quality = measure_toolpath(a, fingerprint=fingerprint)
    sections, component_capacity = (
        measure_body_sections(a, cases, rotation, offset, components=components, section_cache=section_cache,
                              fingerprint=fingerprint, hit_event="structural_cache_hits")
        if single else ([None] * len(cases), None)
    )
    flow = _first(a.config, "filament_max_volumetric_speed")
    tool_peaks = {}
    replay_peaks = {}
    uncertain_motion = {}
    incomplete_replay = set()
    for identity, commanded in a.commanded_flow_by_feature_tool.items():
        feature, tool = identity
        if a.features[feature] in deposition.BUILD:
            tool = str(tool)
            tool_peaks[tool] = max(commanded, tool_peaks.get(tool, 0))
            replay = a.replay_flow_by_feature_tool.get(identity, 0)
            if identity in a.uncertain_replay_flow:
                uncertain_motion[tool] = max(uncertain_motion.get(tool, 0), a.uncertain_replay_flow[identity])
            if feature in a.uncertain_extrusion_features or not 0 < replay < math.inf:
                incomplete_replay.add(tool)
            else:
                replay_peaks[tool] = max(replay_peaks.get(tool, 0), replay)
    for tool in incomplete_replay:
        replay_peaks.pop(tool, None)
    if incomplete_replay and not env.get("multi_filament"):
        replay_peaks.clear()
    return dict(
        peak_commanded_flow_by_tool=tool_peaks, peak_replay_flow_by_tool=replay_peaks,
        uncertain_motion_flow_by_tool=uncertain_motion,
        quality=measured_quality, support_mm3=a.extrusion_volume("Support"),
        support_top_z_distance=_first(a.config, "support_top_z_distance"),
        replay_s=a.total_s, grams=result.grams, near_cap_s=a.near_cap_s, above_nominal_commanded_s=above,
        peak_commanded_flow=peak, configured_flow=flow, above_nominal_flow_setting=flow > env["nominal_flow"],
        inner_widths_mm3=dict(widths.most_common(6)), effective_widths_mm3=dict(effective_widths.most_common(6)),
        feature_s=a.time_by_feature(), feature_motion=a.feature_motion, volume_by_feature=dict(volumes),
        path_mm_by_feature=dict(lengths), bounds=bounds, warning=result.warning, sections=sections,
        component_capacity=component_capacity, deposition_sha256=fingerprint, time_s=result.total_s,
        filament_g=result.filament_g, tolerance_s=result.tolerance_s, slicer_version=result.version,
    )


def set_yield(row, entries, hashes, plate, gcode_sha=None, *, native=False):
    attempts = [e for e in entries
                if (((e.get("sliced_package") or {}).get("gcode_sha256") == gcode_sha or (native and not e.get("sliced_package")))
                    if gcode_sha is not None else not e.get("sliced_package"))
                and e.get("sha256") in hashes and e.get("machine") and e.get("prediction_setup_verified")
                and e.get("plate") == plate and e.get("outcome") in ("ok", "partial", "failed")]
    row.pop("yield_adjustment", None)
    row.pop("wasted_time_per_success_s", None)
    if not attempts:
        return
    ok = sum(e["outcome"] == "ok" for e in attempts)
    failed = [calibration._as_number(e.get("real_time_s")) for e in attempts if e["outcome"] != "ok"]
    known = [v for v in failed if v is not None and math.isfinite(v) and v > 0]
    missing = len(failed) - len(known)
    wasted = (sum(known) + (missing * row["replay_s"] if missing else 0.0)) / max(1, ok)
    row["wasted_time_per_success_s"] = wasted
    row["yield_adjustment"] = {
        "successes": ok, "attempts": len(attempts), "untimed_failures": missing, "wasted_time_per_success_s": wasted,
        "basis": "observed failures per success" if ok else "zero observed successes, one assumed next success",
        "imputed_seconds_per_untimed_failure": row["replay_s"] if missing else None,
    }


def _shortlist_family(recipe):
    # Group near-variants while preserving pose, regions and scoped construction edits
    axes = ("layer_height", "sparse_infill_density", "sparse_infill_pattern", "wall_loops")
    settings = {k: v for k, v in recipe.get("settings", {}).items() if k in axes}
    scoped = {}
    for oid, overrides in recipe.get("object_settings", {}).items():
        if local := {k: v for k, v in overrides.items() if k in axes and settings.get(k) != v}:
            scoped[oid] = local
    return key({**recipe, "settings": settings, "object_settings": scoped})


def rank_finalists(rows, limit=4, *, progress=False, bridge_control=None):
    """Shortlist distinct deposited constructions from measured search results."""
    order = sorted((r for r in rows if "score" in r), key=lambda r: (-r["score"], r["grams"], r["sha256"]))
    finalists, alternates, representatives = [], {}, {}
    for index, row in enumerate(order, 1):
        if progress:
            print(f"  Checking finalist {index}/{len(order)} — {len(representatives)} geometry-checked", flush=True)
        issue = _bridge_start_regression(bridge_control, row)
        if issue and issue != "unmeasured bridge starts":
            row["search_bridge_rejection"] = issue
            continue
        if not issue:
            identity = (_shortlist_family(row["recipe"]), row["support_top_z_distance"])
            representative = representatives.setdefault(identity, row["sha256"])
            if representative != row["sha256"]:
                alternates.setdefault(representative, row)
                continue
        finalists.append(row)
        if len(representatives) == limit:
            break
    return finalists, alternates


def _construction_key(recipe):
    def structural(settings):
        return {k: v for k, v in settings.items()
                if not k.endswith(("_speed", "_acceleration"))
                and not k.startswith("machine_max_acceleration_")
                and k not in ("enable_height_slowdown", "slow_down_layer_time", "filament_max_volumetric_speed")}

    base = dict(recipe, settings=structural(recipe.get("settings", {})))
    if scoped := recipe.get("object_settings"):
        placements = {oid: kept for oid, settings in scoped.items() if (kept := structural(settings))}
        if placements:
            base["object_settings"] = placements
        else:
            del base["object_settings"]
    return key(base)


def _stock_motion_fallback(rows, control, incumbent, tried):
    stock = _construction_key(control["recipe"])
    return min((r for r in rows if r["sha256"] not in tried and r["score"] > incumbent["score"]
                and r.get("geometry_feasible") and not _bridge_start_regression(control, r)
                and _construction_key(r["recipe"]) == stock),
               key=lambda r: (-r["score"], r["grams"], r["sha256"]), default=None)


def _placement_comparison(project, input_sha, plate, baseline, objects, stock=None):
    from .piece_capacity import comparison

    settings = {obj["id"]: project.settings_snapshot(obj["id"]) for obj in objects}
    depth = quality.shell_sampling_depth(settings)
    memo = {(project, baseline, plate, depth): stock} if stock is not None else None
    compare, _ = comparison(project, input_sha, plate, baseline, depth, measure_only=True,
                            defer_baseline=True, diagnose_bottom=True, baseline_memo=memo)
    return compare


def placement_evidence(compare, unavailable, state, analysis):
    try:
        if compare is None:
            raise ValueError(unavailable)
        evidence = compare(state, analysis)
    except ValueError as exc:
        return dict(deposited_capacity_pct=None, deposited_capacity=None, piece_quality_worst=None,
                    piece_capacity_rejection=str(exc), piece_quality_rejections=[], piece_geometry=None, piece_quality_by_object=None)
    capacity = evidence.get("deposited_capacity")
    unknown = (capacity or {}).get("unknown_placements", [])
    return dict(deposited_capacity_pct=evidence.get("deposited_capacity_pct"), deposited_capacity=capacity,
                piece_geometry=evidence.get("piece_geometry"), piece_quality_by_object=evidence.get("balanced_piece_quality"),
                piece_quality_worst=evidence["quality_worst"], piece_quality_rejections=evidence.get("piece_quality_rejections", []),
                piece_capacity_rejection=f"unknown capacity for placements {', '.join(unknown)}" if unknown else None)


def _by_object(row):
    return (row.get("deposited_capacity") or {}).get("by_object") or None


def objective_rank(control, row):
    if reference := _by_object(control):
        pieces = _by_object(row) or {}
        pairs = []
        for oid, piece in sorted(reference.items()):
            child = pieces.get(oid, {})
            sections = child.get("sections") or ()
            if len(sections) != len(piece["sections"]) or child.get("load_cases") != piece.get("load_cases"):
                sections = [None] * len(piece["sections"])
            pairs.extend(zip(piece["sections"], sections, strict=True))
        ranked = rank({**control, "sections": [a for a, _ in pairs]}, {**row, "sections": [b for _, b in pairs]})
        if ranked["weakest_capacity_ratio"] is not None:
            ranked["structural_evidence"] = "per-placement section proxy"
        return ranked
    return rank(control, row)


def _lost_component_evidence(control, candidate):
    """Flag a candidate with missing capacity measurements that stock had."""
    if (control.get("component_capacity") or {}).get("status") != "measured":
        return None
    status = (candidate.get("component_capacity") or {}).get("status")
    return None if status == "measured" else f"lost established component capacity evidence ({status})"


def _capacity_eligible(control, rows):
    if (control.get("component_capacity") or {}).get("status") != "measured":
        return list(rows)
    return [row for row in rows if not _lost_component_evidence(control, row)]


def _load_evidence(control, winner, cases, origin):
    pieces = _by_object(control)
    if pieces:
        placements = sorted(pieces.items())
        labels = [(f"placement {oid}, {piece['load_source']}", case)
                  for oid, piece in placements for case in piece["load_cases"]]
    else:
        labels = [(origin if "component" not in c else f"component {c['component']}, {origin}", c) for c in cases]
    ratios = winner["capacity_ratios"]
    if len(labels) != len(ratios):
        ratios = [None] * len(labels)
    return [(src, c, r) for (src, c), r in zip(labels, ratios, strict=True)]


def _bridge_start_regression(control, candidate):
    if control is None:
        return None
    counts = []
    for row in (control, candidate):
        anchors = ((row.get("quality") or {}).get("air") or {}).get("bridge_anchors") or {}
        if any(anchors.get(label, {}).get("paths") is None for label in ("unsupported_start", "neither_end")):
            return "unmeasured bridge starts"
        counts.append(sum(anchors[label]["paths"] for label in ("unsupported_start", "neither_end")))
    return f"unsupported bridge starts increased from {counts[0]} to {counts[1]}" if counts[1] > counts[0] else None


def _backing_limits(stock, nozzle, split_ends):
    tolerance = max(0.5, nozzle)
    return tuple(max(span + tolerance, 20.0 if split_ends and i else 0.0)
                 for i, span in enumerate(stock))


def _solid_backing_regression(control, candidate, limits):
    for label, before, after, limit in zip(("solid", "anchored bridge", "start-only bridge"), control, candidate, limits):
        if after > limit:
            return f"unsupported {label} run increased from {before:.2f} to {after:.2f} mm"
    return None


def _printable_rank(row):
    return row["score"], row.get("thermal_tie_gain_C", 0), -round(row["grams"], 5)


def optimize(args):
    args.goal = "yolo"
    budget = 200 if args.budget is None else args.budget
    check_positive_finite("--surface-error-mm", args.surface_error_mm)
    if budget < 2:
        raise ValueError("YOLO needs two slices for the control and publication")
    output = args.output or export.default_output_path(args.input, "yolo")
    if output.suffix.lower() != ".3mf":
        raise ValueError("YOLO output requires .3mf for its editable project and sliced package")
    if args.baseline_output and args.baseline_output.suffix.lower() != ".3mf":
        raise ValueError("--baseline-output requires an editable .3mf")
    raw_output = output.with_suffix(".gcode")
    destinations = [output, output.with_suffix(".gcode.3mf"), export.output_provenance(output),
                    raw_output, export.output_provenance(raw_output),
                    *((args.baseline_output, export.output_provenance(args.baseline_output)) if args.baseline_output else ())]
    export.validate_output_paths(args.input, destinations)
    report = export.output_provenance(output)
    export.check_output_companions(
        [(path, report) for path in (output.with_suffix(".gcode.3mf"), raw_output, export.output_provenance(raw_output))],
        [(export.output_provenance(path), path) for path in (output, args.baseline_output) if path],
    )
    if getattr(args, "allow_reorient", False):
        print("YOLO tries eligible orientations automatically. --allow-reorient is redundant.", flush=True)
    print(f"Preparing {args.input.name} for YOLO (budget: {budget} evaluations and verification slices).", flush=True)
    input_target = args.input.resolve()
    project, input_sha, info = project_input.prepare_input(args)
    plate = args.plate
    meshes = list(geometry.iter_placement_triangles(io.BytesIO(project.data)))
    ids = set(next(p["objects"] for p in info["plates"] if p["plate"] == plate))
    selected = [(oid, mesh) for oid, mesh in meshes if oid in ids]
    single = (len(selected) == 1 and len(ids) == 1
              and not project.has_shared_objects_across_plates(plate) and bool(project.editable_objects(plate)))
    from .piece_capacity import prepare_body_loads

    sections = {oid: geometry.section_bands(mesh) for oid, mesh in selected}
    declaration = args.input.with_suffix(".loads.json")
    if single:
        cases, origin, components = prepare_body_loads(declaration, input_sha, selected[0][0], selected[0][1], allow_components=True)
    else:
        spans = ({axis: max(v[j] for tri in selected[-1][1] for v in tri) - min(v[j] for tri in selected[-1][1] for v in tri)
                  for j, axis in enumerate("xyz")} if selected else {})
        cases, origin, components = *prepare_load_cases(declaration, input_sha, spans), None
    profiles, printer = find_bambu_profiles(), info["printer"]
    if not isinstance(printer, str) or Path(printer).name != printer:
        raise ValueError("invalid native printer preset name")
    stock_name = f"{project.print_settings.get('printer_model', '')} {_first(project.print_settings, 'nozzle_diameter'):g} nozzle"
    names = (printer, stock_name) if Path(stock_name).name == stock_name else (printer,)
    machine = next((flatten_preset(profiles, "machine", name) for name in names
                    if profiles and (profiles / "machine" / f"{name}.json").is_file()), {})
    logs = calibration.load_all()
    args.machine, entries = calibration.optimizer_setup(logs, project, info, args.machine, require_exact_inference=False)
    bed = project_rotation.rotation_bed(project, plate)
    rotations = ([(selected[0][0], r) for r in geometry.propose_orientations(selected[0][1], bed_dimensions(bed), limit=12)]
                 if single and bed and selected[0][0] in project.editable_objects(plate) and not regions.existing_regions(project)[2] else [])
    orca = args.slicer == "orca"
    version = slicer.orca_identity() if orca else slicer.studio_version()
    fingerprint = digest(key([
        project.sha256, plate, version, cases, origin, machine, budget, args.machine, logs,
        args.surface_error_mm, args.optimize_inner_walls, getattr(args, "experimental_toolpaths", False),
        _source_fingerprint(), ("orca", slicer.ORCA_STATISTICS_SCHEMA) if orca else
        slicer._executable_stamp(slicer.cli_path().resolve()),
    ]).encode())
    directory = slicer.CACHE_DIR / "yolo" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock, tempfile.TemporaryDirectory(dir=output.parent) as scratch, ExitStack() as stack:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("  Waiting for the current run using this checkpoint...", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        paired_work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.baseline_output.parent))) if args.baseline_output else None
        jobs = getattr(args, "jobs", 1)
        pool, processes = stack.enter_context(slicer.parallel_slices(min(jobs, budget))) if jobs > 1 else (None, None)
        stop_requested = False

        def request_stop(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        previous = signal.signal(signal.SIGUSR1, request_stop)
        stack.callback(signal.signal, signal.SIGUSR1, previous)
        print(f"To finish search and verify the shortlist: kill -USR1 {os.getpid()}", flush=True)
        token = run_stats.set({"runtime": {}, "geometry": OrderedDict()})
        try:
            return run_search(
                project, input_sha, info, budget, output, directory, Path(scratch), paired_work,
                cases, origin, single, machine, entries, logs, rotations, sections, selected, args,
                input_target=input_target, components=components, pool=pool, processes=processes, stack=stack,
                stop_requested=lambda: stop_requested,
            )
        finally:
            run_stats.reset(token)


@timed("checkpoint_write_s")
def _save_checkpoint(checkpoint, saved):
    write_json_atomic(checkpoint, saved, allow_nan=False)


def _retain_winner(candidate, state, verified, material, package_seconds, exit_code, *,
                   stage, checkpoint, saved, plate, package_name, toolpath_rewritten, orca=False):
    directory = checkpoint.parent
    with stage.open("rb") as stream:
        package_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    record = dict(
        status="accepted", plate=plate, package_plate=plate if orca else 1, package=package_name,
        project_sha256=state.sha256, final_gcode_sha256=candidate["variant_sha256"],
        package_sha256=package_sha256, time_s=package_seconds,
        grams=material.grams, filament_g=material.filament_g,
        toolpath_rewritten=toolpath_rewritten,
        **({} if orca else {"bambu_info_exit": exit_code}),
    )
    artifact, temporary = directory / f"{record['package_sha256']}.gcode.3mf", directory / "verified.tmp"
    if stage.parent == directory / "control":
        shutil.copyfile(stage, temporary)
    else:
        shutil.move(stage, temporary)
    temporary.replace(artifact)
    previous = saved.get("printable")
    saved["printable"] = {"candidate": candidate, "record": record, "verified": {**asdict(verified), "folder": None}}
    try:
        _save_checkpoint(checkpoint, saved)
    except BaseException:
        if previous is None:
            saved.pop("printable")
        else:
            saved["printable"] = previous
        raise
    if previous and (old_hash := previous["record"]["package_sha256"]) != record["package_sha256"]:
        return directory / f"{old_hash}.gcode.3mf"


def _geometry_verdict(project, state, plate, analysis, fingerprint, cache, baseline_openings):
    identity = mesh_identity(state, plate, cache["model_ids"])
    signature = verification_signature(state, plate, analysis, identity, fingerprint)
    if signature not in cache["geometry"]:
        try:
            if cache["mesh"].get("identity") != identity:
                cache["mesh"].clear()
                cache["mesh"]["identity"] = identity
            evidence = check_geometry(state, plate, analysis, mesh_cache=cache["mesh"],
                                      baseline_openings=None if state.sha256 == project.sha256 else baseline_openings)
            if state.sha256 == project.sha256:
                baseline_openings[:] = evidence.get("baseline_opening_deviations", [])
            cache["geometry"][signature] = {**evidence, "signature": digest(key(signature).encode())}
        except ValueError as exc:
            cache["geometry"][signature] = (type(exc), str(exc), getattr(exc, "feature", None))
    else:
        count_event("geometry_verdict_cache_hits")
    if isinstance(verdict := cache["geometry"][signature], tuple):
        error, message, feature = verdict
        raise (error(message, feature) if issubclass(error, GeometryFailure) else error(message))
    return verdict


@timed("candidate_assessment_s")
def _measure_deposition(result, recipe, state, analysis, fingerprint, context, cache):
    pose = recipe.get("pose")
    oid, rotation = context["rotations"][pose][:2] if pose is not None else (None, IDENTITY)
    offset = (0, 0, 0)
    if context["single"]:
        if pose not in cache["offsets"]:
            cache["offsets"][pose] = placement_offset(
                state if pose is not None else cache["project"], context["plate"], analysis,
                oid=oid, rotation=rotation if pose is not None else None, mesh=context["mesh"])
        offset = cache["offsets"][pose]
    measured = observations(result, analysis, context["cases"], rotation, context["single"], context["env"],
                            offset, cache["sections"], fingerprint=fingerprint, components=context["components"])
    if not context["single"]:
        measured.update(placement_evidence(cache["piece_compare"], cache["piece_error"], state, analysis))
    return measured


def _bridge_repair(project, state, row, analysis, context):
    if "repair" in row["recipe"] or not (site := row.get("backing_failure_site")):
        return None
    plate, single, orca = context["plate"], context["single"], context["orca"]
    z, height, *road = site
    oid = context["single_oid"]
    if not single and len(road) == 2 and _by_object(row):
        first, last = road
        oid = next((obj for obj, spans in analysis.placement_road_spans.items()
                    if any(span.start <= first <= last < span.stop for span in spans)), None)
    if oid is None or oid not in construction_repair.editable_placements(state, plate):
        return None
    overrides = state.object_overrides(oid)
    if (orca or not single) and "infill_wall_overlap" not in overrides and 0 <= _first(state.print_settings, "infill_wall_overlap") < 30:
        return {"kind": "anchored bridge backing",
                "overlap": {oid: [max(0.0, z - 3 * height), z + 0.02, "30%"]}}, "30% infill-wall overlap"
    if context["floor_repair"] and "layer_height" in row["recipe"].get("settings", {}):
        floor_layers = sum(0 < layer["z"] < z - 0.002 for layer in analysis.layers)
        if (not {"bottom_shell_layers", "bottom_shell_thickness"}.intersection(project.object_overrides(oid))
                and 0 < floor_layers - _first({**state.print_settings, **overrides}, "bottom_shell_layers") <= 3):
            return {"kind": "bridge floor backing", "bottom_layers": {oid: str(floor_layers)}}, f"{floor_layers} bottom layers"
    return None


def _search_measurement(result, recipe, state, context, cache):
    analysis = analyze(result.gcode_path)
    fingerprint = deposition_digest(analysis)
    try:
        evidence = _geometry_verdict(cache["project"], state, context["plate"], analysis, fingerprint, cache, cache["openings"])
    except ValueError as exc:
        return dict(time_s=result.total_s, replay_s=analysis.total_s, grams=result.grams, tolerance_s=result.tolerance_s,
                    feature_motion=analysis.feature_motion, deposition_sha256=fingerprint, geometry_feasible=False,
                    early_geometry_rejection=str(exc), geometry_failure_type=type(exc).__name__, geometry_failure=getattr(exc, "feature", None))
    measured = _measure_deposition(result, recipe, state, analysis, fingerprint, context, cache)
    measured.update(geometry_feasible=True, geometry_checks=evidence)
    if len(recipe) == 1 and (alloc := recipe.get("allocation")) and "cold" in alloc["densities"]:
        if cache["baseline"] is None:
            cache["baseline"] = analyze(context["baseline_path"])
        if None not in cache["offsets"]:
            cache["offsets"][None] = placement_offset(cache["project"], context["plate"], cache["baseline"])
        measured["redistribution"] = reinforcement.redistribution(cache["baseline"], analysis, alloc, cache["offsets"][None])
    return measured


_search_worker = {}


def _init_search_worker(context):
    project = Project(context["path"], data=context["project"])
    _search_worker.update(context=context, project=project, geometry={}, model_ids={}, mesh={}, offsets={}, sections={},
                          baseline=None, piece_compare=None, piece_error=None, openings=list(context["baseline_openings"]))
    if not context["single"]:
        with context["placement_reference"].open("rb") as stream:
            baseline, stock, error = pickle.load(stream)
        _search_worker["baseline"], _search_worker["piece_error"] = baseline, error
        if error is None:
            _search_worker["piece_compare"] = _placement_comparison(
                project, context["input_sha"], context["plate"], baseline, project.objects_on_plate(context["plate"]), stock)
    _search_worker["baseline_quality"] = next(iter(context["quality_geometry"]), None)


def _assess_search_candidate(result, recipe, data):
    cache = _search_worker
    context, project = cache["context"], cache["project"]
    times = {}
    token = run_stats.set({"runtime": times, "geometry": context["quality_geometry"],
                           "baseline_geometry": cache["baseline_quality"]})
    try:
        measured = _search_measurement(result, recipe, Project(project.path, data=data), context, cache)
        return measured, cache["offsets"].get(recipe.get("pose")), times
    finally:
        run_stats.reset(token)


def run_search(
    project, input_sha, info, budget, output, directory, work, paired_work,
    cases, origin, single, machine, entries, logs, rotations, sections, selected, args,
    *, input_target, stack, components=None, pool=None, processes=None, stop_requested=lambda: False,
):
    plate = args.plate
    rotated_pose = _rotation_lookup(project, plate, rotations)

    def build_recipe(recipe):
        return apply_recipe(project, plate, recipe, rotations, sections, args.surface_error_mm,
                            rotated_pose=rotated_pose)

    package_name = output.with_suffix(".gcode.3mf").name
    selected_mesh = selected[0][1] if single else None
    experimental_paths = getattr(args, "experimental_toolpaths", False)
    checkpoint = directory / "search.json"
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else {"used": 0, "trials": []}
    saved.setdefault("fresh_slices", 0)
    printable = None
    if retained := saved.get("printable"):
        try:
            candidate, record = retained["candidate"], retained["record"]
            state = build_recipe(candidate["recipe"])
            artifact = directory / f"{record['package_sha256']}.gcode.3mf"
            if state.sha256 != record["project_sha256"]:
                raise ValueError("checkpoint winner differs from verified project")
            with artifact.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["package_sha256"]:
                    raise ValueError("checkpoint winner differs from verified package")
            printable = candidate, state, slicer.SliceResult(**retained["verified"])
        except ERRORS as exc:
            print(f"  Discarding invalid retained winner: {exc}", flush=True)
            for field in ("printable", "publication_pending"):
                saved.pop(field, None)
            _save_checkpoint(checkpoint, saved)
    publication_pending = bool(printable and saved.get("publication_pending"))
    orca = args.slicer == "orca"


    def slice_one(state, fresh, *, recovery=False):
        if saved["used"] >= budget:
            raise ValueError("optimization budget exhausted")

        def charge_fresh():
            saved["used"] += 1
            saved["fresh_slices"] += 1
            if recovery:
                saved["control_recovery_slices"] = saved.get("control_recovery_slices", 0) + 1
            _save_checkpoint(checkpoint, saved)

        return slicer.slice_bytes(state.data, plate, use_cache=False, gcode_dir=fresh,
                                  before_fresh=charge_fresh, orca=orca, package=orca)

    def record_yield(row, state, hashes, gcode_sha=None, *, native=False):
        matching = calibration.matching_setup(
            logs, info["printer"], calibration.nozzle_of(state.print_settings),
            info["filaments"], args.machine, calibration.profile_temperatures(state.print_settings),
        )
        set_yield(row, matching, hashes, plate, gcode_sha, native=native)

    control_dir = directory / "control"
    control_dir.mkdir(exist_ok=True)
    result = None
    if "control_result" in saved:
        print("  Replaying the saved control toolpath...", flush=True)
        try:
            result = slicer.SliceResult(**{**saved["control_result"], "folder": control_dir})
            path = result.gcode_path
            control_sha = digest(path.read_bytes()) if path is not None else None
            if (control_sha is None or control_sha != saved["control_gcode_sha256"]
                    or (orca and not (control_dir / slicer.ORCA_PACKAGE).is_file())):
                raise ValueError("control toolpath is missing or differs from its checkpoint")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result = None
            print(f"  Recovering interrupted search: {exc}", flush=True)
    if result is None:
        print(f"  Slicing the control in {'OrcaSlicer' if orca else 'Bambu Studio'}...", flush=True)
        recovering = ("control_result" in saved or "control_gcode_sha256" in saved
                      or bool(saved.get("printable") or saved["trials"]))
        result = slice_one(project, control_dir, recovery=recovering)
        control_sha = digest(result.gcode_path.read_bytes())
        control_record = {**asdict(result), "folder": str(control_dir)}
        previous = saved.get("control_result", {})
        comparison_fields = ("total_s", "grams", "filament_g", "warning", "noise_s")
        same_control = control_sha == saved.get("control_gcode_sha256") and all(
            key(previous.get(field)) == key(control_record.get(field)) for field in comparison_fields
        )
        if not saved.get("printable") and recovering and not same_control:
            saved = {"used": saved["used"], "fresh_slices": saved["fresh_slices"], "trials": [],
                     "control_recovery_slices": saved["control_recovery_slices"]}
        saved["control_result"] = control_record
        saved["control_gcode_sha256"] = control_sha
        saved.pop("control_geometry", None)
        _save_checkpoint(checkpoint, saved)
        print("  Replaying the control toolpath...", flush=True)
    history = saved["trials"]
    density_digits = slicer.sparse_density_digits(result.version)
    # Publication uses the original control slice. Collect its replay evidence once.
    control_trace = WallTrace() if not (orca or printable) else None
    baseline = analyze(result.gcode_path, wall_trace=control_trace)
    env = envelope(baseline.config, machine, calibration.validated_flow(entries))
    env["filament_max_volumetric_speed"] = baseline.config.get("filament_max_volumetric_speed", "")
    env["multi_filament"] = len(info["filaments"]) > 1 or len(result.filament_g) > 1
    control_warning = result.warning
    model_ids, pose_offsets = {}, {}
    baseline_openings = list(saved.get("control_geometry", {}).get("baseline_opening_deviations", []))

    def geometry_verdict(state, analysis, fingerprint):
        return _geometry_verdict(project, state, plate, analysis, fingerprint, local_cache, baseline_openings)

    piece_compare, piece_error = None, None
    placement_stock = {} if pool is not None else None
    if not single:
        objects = project.objects_on_plate(plate)
        print(f"  Measuring the control's geometry and quality for {len(objects)} placements...", flush=True)
        try:
            piece_compare = _placement_comparison(project, input_sha, plate, baseline, objects, placement_stock)
        except ValueError as exc:
            piece_error = str(exc)
            print(f"  Per-placement capacity unavailable: {exc}", flush=True)
    worker_context = dict(path=project.path, project=project.data,
                          input_sha=input_sha, plate=plate, cases=cases, single=single, env=env,
                          rotations=rotations, mesh=selected_mesh, components=components,
                          baseline_path=result.gcode_path, baseline_openings=baseline_openings)
    local_cache = dict(project=project, baseline=baseline, offsets=pose_offsets, sections={}, model_ids=model_ids,
                       mesh={}, geometry={}, openings=baseline_openings, piece_compare=piece_compare, piece_error=piece_error)

    def assess(result, recipe, state, analysis, *, fingerprint=None):
        if issues := slicer.slice_issues(result, control_warning):
            raise ValueError("; ".join(issues))
        measured = _measure_deposition(result, recipe, state, analysis, fingerprint, worker_context, local_cache)
        moves = analysis.moves_time
        measured["motion_s"] = {
            "extrusion": moves.get(EXTRUDE, 0), "travel": moves.get(TRAVEL, 0), "wipe": moves.get(WIPE, 0),
            "retract": moves.get(RETRACT, 0), "prime": moves.get(UNRETRACT, 0),
        }
        return measured

    print("  Measuring control toolpath quality and objective metrics...", flush=True)
    control_measurements = assess(result, {}, project, baseline)
    control = dict(control_measurements)
    record_yield(control, project, {input_sha, project.sha256})
    control.update(objective_rank(control, control), family="original", recipe={}, sha256=project.sha256)
    print(f"YOLO control {control['replay_s']:.2f}s, {result.grams:.2f}g. Budget {budget} evaluations and verification slices.", flush=True)
    if "control_geometry" not in saved:
        try:
            saved["control_geometry"] = geometry_verdict(project, baseline, control["deposition_sha256"])
        except ValueError as exc:
            saved["control_geometry"] = {"rejected": str(exc), "hole_intrusion": isinstance(exc, HoleIntrusion), "failure": getattr(exc, "feature", None)}
        _save_checkpoint(checkpoint, saved)
    control_geometry = saved["control_geometry"]
    for deviation in control_geometry.get("baseline_opening_deviations", ()):
        print(f"  Control opening deviation on object {deviation['object_id']} at Z {deviation['z_mm']:.3f} mm: "
              f"{deviation['classification']}, depth {deviation['depth_mm']:.3f} mm.", flush=True)
    if "rejected" in control_geometry:
        print(f"  Control geometry rejected: {control_geometry['rejected']}", flush=True)
    else:
        control.update(geometry_feasible=True, geometry_checks=control_geometry)
    path_skip, path_env = None, None
    if experimental_paths:
        try:
            path_env = path_strategies.rewrite_envelope(project, plate, baseline.config, len(info["filaments"]))
        except (*ERRORS, KeyError) as exc:
            path_skip = str(exc)
            print(f"  Skipping experimental toolpaths: {path_skip}.", flush=True)
    eligible = project.editable_objects(plate)
    global_ok = (len(info["filaments"]) == 1 and len([p for p in info["plates"] if p["objects"]]) == 1
                 and eligible == set(next(p["objects"] for p in info["plates"] if p["plate"] == plate)))
    locked = sliced_package._plate(project._root(), "plater_id", plate).find("metadata[@key='locked'][@value='true']") is not None
    if experimental_paths and path_skip is None and not eligible:
        path_skip = "no editable placements on the selected plate"
    custom_reserve = min(4, budget // 5) if experimental_paths and path_skip is None else 0
    native_budget = budget - custom_reserve
    defect_caps, native_search, speed_probe = calibration.defect_caps(entries), None, None
    _, _, protected = regions.existing_regions(project) if not locked else (None, None, set())
    if global_ok and not locked:
        speed_probe = bridge_speed_probe(baseline, env["speed"], result.tolerance_s, defect_cap=defect_caps.get("bridge_speed", math.inf))
        native_search = construction_search.ConstructionSearch(
            project, plate, baseline, control, env, protected, density_digits=density_digits)
        if speed_probe is not None:
            indices = project.object_indices()
            if any(indices.get(oid) is None or indices[oid] in protected
                   or project.get_effective("bridge_speed", oid) != baseline.config.get("bridge_speed") for oid in eligible):
                speed_probe = None
    probe_family = "bridge speed"
    families = defaultdict(list)
    local_targets = set()
    if eligible and not locked:
        for family, recipe in seeds({"config": baseline.config, "motion": baseline.feature_motion, "resolution_s": result.tolerance_s,
                                     "solid_infill_mm3": baseline.extrusion_volume("Internal solid infill")},
                                    env, rotations, global_ok, protected_regions=bool(protected)):
            families[family].append(recipe)
        if global_ok and not protected:
            overrides = {k for oid in eligible for k in project.object_overrides(oid)}
            probes = motion_probes(baseline, env["speed"], overrides, defect_caps, result.tolerance_s, speed_probe)
            if probes:
                _, probe_family, speed_probe = probes[0]
            for _, family, recipe in probes:
                if family != "bridge speed" or probe_family != "bridge speed":
                    families[family].append(recipe)
        local_targets = construction_repair.editable_placements(project, plate, protected=protected)
        times = {oid: piece.get("deposition_s_by_feature", {}) for oid, piece in (_by_object(control) or {}).items()}
        if single:
            times = {selected[0][0]: {role: stats["extrusion_s"] for role, stats in baseline.feature_motion.items()}}
        for oid, knob, value, _ in scoped_wall_speeds(
                project, local_targets, times, env["speed"], defect_caps, result.tolerance_s, allow_overrides=True):
            families["placement wall speed"].append({"object_settings": {oid: {knob["key"]: value}}})
    if not locked:
        from .construction_search import direction_options
        direction_control = {"feature_motion": baseline.feature_motion, "tolerance_s": result.tolerance_s, "volumes": {}}
        for recipe in direction_options(project, plate, baseline, direction_control, env, eligible, protected, dense_rasters=not (native_search and native_search.dense)):
            families["infill direction"].append({"object_settings": {oid: {"infill_direction": a} for oid, a in recipe["objects"].items()}}
                                                if "objects" in recipe else {"settings": recipe})
    field, stress_voxels, donor_volumes, field_failure, mesh = None, [], {}, None, None
    def available_donor(center, half):
        region = tuple(center), half
        if region not in donor_volumes:
            donor_volumes[region] = reinforcement.local_volume(baseline, center, half, pose_offsets[None])
        return donor_volumes[region]
    stock = baseline.config.get("printer_model") == "Bambu Lab A1 mini" and _first(baseline.config, "nozzle_diameter") == .4 and len(info["filaments"]) == 1
    if stock and single and not locked:
        mesh = selected_mesh
        try:
            stress_cases = cases
            if origin == "assumed":
                axes = {c.get("component"): c["axis"] for c in cases if c["kind"] == "tension"}
                stress_cases = [c for c in cases if c["kind"] != "bending" or c["axis"] == axes[c.get("component")]]
            field = reinforcement.targets(mesh, stress_cases)
            stress_voxels = field.pop("voxels")
        except ERRORS as exc:
            field_failure = str(exc)
        if field:
            owner = next(iter(eligible))
            density = float(str(project.get_effective("sparse_infill_density", owner) or baseline.config.get("sparse_infill_density", "15")).strip("%"))
            walls = int(float(project.get_effective("wall_loops", owner) or _first(baseline.config, "wall_loops")))
            for gain, donor, local_walls in ((12, True, False), (12, True, True), (24, True, False), (24, False, False), (12, False, True)):
                if local_walls and walls < 1:
                    continue
                densities = {"hot": round(min(100, density + gain), density_digits or None)}
                if donor:
                    densities["cold"] = round(max(0, density - gain), density_digits or None)
                allocation = {**field, "densities": densities,
                              **({"wall_loops": {"hot": walls + 1, **({"cold": max(1, walls - 1)} if donor else {})}} if local_walls else {})}
                if donor and (measured_donor := reinforcement.alternate_donor(allocation, stress_voxels, set(), available_donor)):
                    families["spatial reinforcement"].append(measured_donor)
                families["spatial reinforcement"].append({"allocation": allocation})
        if global_ok and (baseline.extrusion_volume("Bridge") or baseline.extrusion_volume("Support")):
            families["support comparison"].extend([{"settings": {"enable_support": "1", "support_type": "normal(auto)"}},
                                                   {"settings": {"enable_support": "0", "wall_generator": "classic", "is_infill_first": "1"}}])
    compensation = []
    if eligible and not locked:
        limit, nominal = min(_first(baseline.config, "nozzle_diameter") / 4, args.surface_error_mm or .1), _first(baseline.config, "xy_hole_compensation")
        compensation = [{"settings": {"xy_hole_compensation": f"{nominal + delta:.6g}"}} for delta in (.75 * limit, limit) if delta > 0]
        if (control_geometry.get("hole_intrusion") or control_geometry.get("opening_deviation_sections")
                or control_geometry.get("baseline_opening_deviations")):
            families["hole clearance"].extend(compensation)
    from .search import A1_MINI_CATALOG, FEATURE_MOTION_KEYS

    proposal_priors = {}
    object_configs = {oid: {k: Project._setting_text(v) for k, v in
                           {**baseline.config, **project.settings_snapshot(oid)}.items()}
                      for oid in eligible}
    uniform_settings = {knob["key"] for knob in A1_MINI_CATALOG
                        if all(project.get_effective(knob["key"], oid) == baseline.config.get(knob["key"])
                               for oid in eligible)}

    def relevance(family, recipe, parent_sha=None):
        parent_sha = parent_sha or refinement_parents.get((family, key(recipe)))
        identity = (family, key(recipe), parent_sha)
        if identity not in proposal_priors:
            reference = measured_rows.get(parent_sha) if parent_sha else (
                None if family == "frontier refinement" else control)
            settings = recipe.get("settings", {})
            value = None
            if reference is not None and not recipe.keys() - {"settings", "object_settings"}:
                pieces = _by_object(reference)
                if (single and not protected and not reference["recipe"].keys() - {"settings", "object_settings"}
                        and (parent_sha or recipe.get("object_settings") or not settings.keys() <= uniform_settings)):
                    oid = selected[0][0]
                    parent_edits, child_edits = (
                        {c.key: Project._setting_text(c.value) for c in _recipe_changes(project, plate, r)
                         if c.object_id in (None, oid)}
                        for r in (reference["recipe"], recipe)
                    )
                    value = _proposal_prior({"settings": child_edits},
                                            dict(reference, recipe={"settings": parent_edits}), object_configs[oid])
                elif (pieces and (recipe.get("object_settings") or reference["recipe"].get("object_settings")
                                or not settings.keys() <= uniform_settings)
                        and not reference["recipe"].keys() - {"settings", "object_settings"}):
                    values = []
                    volume = sum(sum(p.get("deposited_volume_mm3", {}).values()) for p in pieces.values())
                    parent_changes, proposed_changes = (
                        _recipe_changes(project, plate, r) for r in (reference["recipe"], recipe))
                    for oid, piece in pieces.items():
                        edits = {c.key: Project._setting_text(c.value) for c in proposed_changes if c.object_id in (None, oid)}
                        if oid not in object_configs:
                            continue
                        parent_settings = {c.key: Project._setting_text(c.value) for c in parent_changes if c.object_id in (None, oid)}
                        evidence = dict(piece, recipe={"settings": parent_settings}, replay_s=reference["replay_s"],
                                        feature_s=piece.get("deposition_s_by_feature", {}),
                                        volume_by_feature=piece.get("deposited_volume_mm3", {}),
                                        plate_volume_mm3=volume)
                        prior = _proposal_prior({"settings": edits}, evidence, object_configs[oid])
                        if prior is not None:
                            values.append(prior)
                    value = min(.3, sum(values)) if values else None
                elif not protected and settings.keys() <= uniform_settings:
                    value = _proposal_prior(recipe, reference, baseline.config)
            proposal_priors[identity] = value
        return proposal_priors[identity]

    # Give distinct settings their own exploration, shared across placements.
    for family, recipes in list(families.items()):
        groups = defaultdict(list)
        for recipe in recipes:
            scope = (tuple(sorted(recipe.get("settings", {}))),
                     tuple(sorted({key for opts in recipe.get("object_settings", {}).values() for key in opts})))
            groups[scope].append(recipe)
        if len(groups) > 1:
            del families[family]
            for (settings, placements), group in groups.items():
                label = ", ".join((*settings, *placements))
                families[f"{family} ({label})"] = group
    base_families = list(families.items())
    seen, parents = {r.get("sha256") for r in [control, *history]}, []

    assessment_context = digest(key([
        project.sha256, plate, control_sha, cases, env, _source_fingerprint(),
    ]).encode())

    @timed("search_evaluation_s")
    def evaluate(trial, recipe, state):
        if issues := slicer.slice_issues(trial, control_warning):
            raise ValueError("; ".join(issues))
        pose, gcode_sha, cache = recipe.get("pose"), getattr(trial, "gcode_sha256", None), None
        if gcode_sha and trial.folder and trial.folder.parent == slicer.SLICES_DIR:
            identity = digest(key([assessment_context, state.sha256, gcode_sha, recipe, trial.version,
                                   trial.total_s, trial.grams, trial.warning, trial.filament_g,
                                   trial.tolerance_s, trial.replaced_by_presets]).encode())
            cache = trial.folder / "yolo-evaluation.json"

            def parse_cached(entry):
                measured, offset = entry["measurement"], entry["offset"]
                if not isinstance(measured, dict):
                    raise ValueError("cached measurement must be an object")
                if entry["identity"] != identity or entry["checksum"] != digest(key([measured, offset]).encode()):
                    return None
                if "filament_g" in measured:
                    if not isinstance(measured["filament_g"], dict):
                        raise ValueError("cached filament usage must be an object")
                    measured["filament_g"] = {int(k): v for k, v in measured["filament_g"].items()}
                return measured, offset

            if (cached := read_json_cache(cache, parse_cached, hit_event="evaluation_cache_hits")) is not None:
                return cached
        if assessment_pool is None:
            measured = _search_measurement(trial, recipe, state, worker_context, local_cache)
            offset = pose_offsets.get(pose)
        else:
            measured, offset, times = assessment_pool.submit(_assess_search_candidate, trial, recipe, state.data).result()
            for name, elapsed in times.items():
                count_event(name, elapsed)
        if cache is not None:
            write_json_cache(cache, dict(identity=identity, measurement=measured, offset=offset,
                                         checksum=digest(key([measured, offset]).encode())), allow_nan=False)
        return measured, offset

    part_volume = sum(control["volume_by_feature"].values())

    measured_families, productive_families = Counter(), Counter()
    family_gains = {}
    measured_rows = {project.sha256: control}
    measured_hashes = {control_sha}
    measured_deposition = {(control.get("deposition_sha256"), control["replay_s"], control["grams"])}
    refinement_parents = {}

    def native_publication_issue(row):
        return (_unsupported_flow(row, env, control) or _lost_component_evidence(control, row)
                or _bridge_start_regression(control, row))

    def retains_load_evidence(row):
        try:
            check_load_paths(control, row)
        except ValueError:
            return False
        return True

    productive_parents, parent_motion = set(), {}

    support_tuning = {"support_base_pattern_spacing", "support_interface_spacing",
                      "support_interface_top_layers", "support_speed", "support_interface_speed"}

    def support_base(recipe):
        settings = {k: v for k, v in recipe["settings"].items() if k not in support_tuning
                    and (k not in uniform_settings
                         or Project._setting_text(baseline.config.get(k)) != v)}
        return key({**recipe, "settings": settings})

    support_seen = {key({"settings": {}}): control["support_mm3"]}

    def record_search_feedback(row):
        if not (sha := row.get("gcode_sha256")):
            return
        family = row["family"]
        measured_families[family] += 1
        parent_sha = (row.get("construction_search") or {}).get("parent_sha256") or row.get("search_parent_sha256")
        reference = measured_rows.get(parent_sha) if parent_sha else control
        feasible = ("score" in row and row.get("geometry_feasible") and not native_publication_issue(row)
                    and retains_load_evidence(row))
        deposition = (row.get("deposition_sha256"), row.get("replay_s"), row.get("grams"))
        _, productive, gain = _search_feedback(row, reference, feasible,
                                               measured_hashes, measured_deposition)
        if gain is not None:
            family_gains[family] = max(family_gains.get(family, 0), gain)
        if productive:
            productive_families[family] += 1
            productive_parents.add(row["sha256"])
        measured_hashes.add(sha)
        if feasible:
            measured_deposition.add(deposition)
            measured_rows[row["sha256"]] = row
            recipe = row["recipe"]
            settings = recipe.get("settings", {})
            if settings.get("enable_support") == "1" and (support := row.get("support_mm3")) is not None:
                base = support_base(recipe)
                support_seen[base] = support_seen.get(base) or support


    def frontier_recipes():
        if single and not protected:
            oid = selected[0][0]
            pinned = project.object_overrides(oid)
            for parent in parents:
                sha = parent["sha256"]
                recipe = parent["recipe"]
                if sha not in productive_parents or recipe.keys() - {"settings", "object_settings"}:
                    continue
                if sha not in parent_motion:
                    ranked = {}
                    minimum = max(control["tolerance_s"], parent["tolerance_s"]) / parent["replay_s"]
                    local = recipe.get("object_settings", {}).get(oid, {})
                    for _, recipes in base_families:
                        for variant in recipes:
                            if variant.keys() == {"settings"}:
                                settings = variant["settings"]
                            elif variant.keys() == {"object_settings"} and variant["object_settings"].keys() == {oid}:
                                settings = variant["object_settings"][oid]
                            else:
                                continue
                            if len(settings) != 1:
                                continue
                            name, value = next(iter(settings.items()))
                            if (name not in FEATURE_MOTION_KEYS
                                    or (name in pinned and "object_settings" not in variant)
                                    or float(value) >= defect_caps.get(name, math.inf)):
                                continue
                            if name in local:
                                variant = {"object_settings": {oid: settings}}
                            if child := combine(recipe, variant, replace=True):
                                identity = key(child)
                                if identity in ranked:
                                    continue
                                prior = relevance("frontier refinement", child, sha)
                                if prior is not None and prior > minimum:
                                    ranked[identity] = (prior, child)
                    parent_motion[sha] = [child for _, child in sorted(ranked.values(), key=lambda pair: -pair[0])]
                for child in parent_motion[sha]:
                    refinement_parents["frontier refinement", key(child)] = sha
                    yield child
        for parent in parents:
            for _, recipes in base_families:
                for variant in recipes:
                    if coupled := combine(parent["recipe"], variant, replace=True):
                        refinement_parents.setdefault(("frontier refinement", key(coupled)), parent["sha256"])
                        yield coupled

    def refine(row):
        if row["recipe"].get("repair") or row["family"] == "bridge speed":
            return
        if row["family"] == "infill raster":
            from .search import raster_density
            densities = {_first({"v": project.get_effective("sparse_infill_density", oid)}, "v", None)
                         for oid in eligible}
            if len(densities) == 1 and None not in densities and (corrected := raster_density(
                    densities.pop(), control["volume_by_feature"].get("Sparse infill", 0),
                    row["volume_by_feature"].get("Sparse infill", 0), digits=density_digits)):
                families["raster volume correction"] = [{"settings": {**row["recipe"]["settings"], "sparse_infill_density": corrected}}]
        if "allocation" in row["recipe"] and len(row["recipe"]) == 1:
            spent, alloc = sum(row["volume_by_feature"].values()) / part_volume, row["recipe"]["allocation"]
            row["mass_control"] = {"part_volume_ratio": spent, "matched_within_1pct": abs(spent - 1) <= 0.01, "reference_sha256": project.sha256}
            if "cold" in alloc["densities"] and (local := row.get("redistribution")) and not local["matched"]:
                tried_donors = {tuple(r["recipe"]["allocation"]["cold"]) for r in parents
                                if "cold" in r["recipe"].get("allocation", {}).get("densities", {})}
                if (alt := reinforcement.alternate_donor(alloc, stress_voxels, tried_donors, available_donor)) is not None and alt not in families["redistribution refinement"]:
                    families["redistribution refinement"].append(alt)
            if (adjusted := reinforcement.match_mass(
                    alloc, spent, density, _first(baseline.config, "nozzle_diameter"), parents, digits=density_digits)) is not None:
                if (replacement := {"allocation": adjusted}) not in families["mass-matched refinement"]:
                    families["mass-matched refinement"].append(replacement)
        if native_publication_issue(row):
            return
        parents.append(row)
        parents.sort(key=lambda r: -r["score"])
        families["frontier refinement"] = frontier_recipes

    for family, recipes in base_families:
        recipes.sort(key=lambda recipe: -(relevance(family, recipe) or 0))

    for row in history:
        record_search_feedback(row)
        if "score" in row and row.get("geometry_feasible") is not False:
            refine(row)
    fresh_reserve = max(1, min(4, budget // 3))
    # Cover distinct build directions before process retuning. A yaw around
    # bed Z leaves the original mesh section normals unchanged.
    normals, orientation_coverage = [IDENTITY[2]], []
    for recipe in families.get("orientation", ()):
        normal = rotations[recipe["pose"]][1][2]
        if distinct_normal(normal, normals):
            normals.append(normal)
            orientation_coverage.append(("orientation", recipe))
    initial_orientations = orientation_coverage[:max(1, min(6, budget // 5))]
    # Yaw preserves the section plane but can change the native infill crossing it.
    recovery_yaw = _opening_recovery_yaw(
        control_geometry, families.get("orientation", ()), rotations,
        eligible=single and global_ok and bool(eligible) and not locked)
    repair_families = {name: families[name] for name in (
        "perimeters", "wall geometry", "layer height", "multi-start construction", "infill", "skin"
    ) if name in families}
    if compensation:
        repair_families["hole clearance"] = compensation

    failure_clusters = Counter((r["construction"], r["failure_feature"]) for r in history if "failure_feature" in r)
    pose_clusters = Counter((r["recipe"].get("pose"), r["failure_feature"]) for r in history if "failure_feature" in r)
    redirects = saved.setdefault("geometry_redirects", [])
    def viable_parent(row):
        return native_publication_issue(row) in (None, "unmeasured bridge starts")

    def capacity_eligible(rows):
        return _capacity_eligible(control, rows)

    def eligible_trials():
        return capacity_eligible(history)

    viable = control.get("geometry_feasible") or any(viable_parent(row) for row in parents)

    def targeted_trials(tried):
        if not local_targets or not piece_compare or not _by_object(control):
            return
        measured = [r for r in eligible_trials() if r.get("geometry_feasible") and _by_object(r)]
        if local := construction_repair.local_trial(project, control, measured, local_targets, tried, key):
            yield *local, {}
        repairs = (r for r in measured if r["recipe"].keys() <= {"settings", "object_settings", "repair"}
                   and any(piece.get("bottom_defect") for piece in _by_object(r).values()))
        if chosen := construction_repair.best_repair(
            project, plate, repairs, 0, math.inf, result.tolerance_s, time_key="replay_s",
            prior_fn=lambda r: r["recipe"].get("repair"),
            parent_fn=lambda r: build_recipe({k: v for k, v in r["recipe"].items() if k != "repair"}),
            signature_fn=lambda r, fix: key({**r["recipe"], "repair": fix}), tried=tried,
        ):
            expected, parent, fix, _ = chosen
            yield "construction repair", {**parent["recipe"], "repair": fix}, {
                "construction_repair": {"parent_sha256": parent["sha256"], "expected_replay_s": expected}}

    def by_sha(sha, default=control, *, require_replay=False):
        return next((r for r in [control, *history] if r.get("sha256") == sha and (not require_replay or "replay_s" in r)), default)

    def find_geometry_repair(tried):
        if not viable and (item := next((it for it in initial_orientations if key(it[1]) not in tried), None)):
            return item, None
        for (pose, feature), count in pose_clusters.most_common():
            options = {name: [{**r, **({"pose": pose} if pose is not None else {})} for r in recipes]
                       for name, recipes in repair_families.items()
                       if name != "hole clearance" or feature.startswith(("opening", "HoleIntrusion"))}
            if chosen := ((not viable and next((it for it in orientation_coverage if key(it[1]) not in tried), None))
                          or next_trial(options, eligible_trials(), exclude=lambda r: key(r) in tried,
                                        pending=saved.get("pending_slices", ()))):
                return chosen, dict(pose=pose, feature=feature, family=chosen[0], failure_count=count)
        if control_geometry.get("hole_intrusion") and not any(r["family"] == "hole clearance" for r in eligible_trials()):
            return next_trial({"hole clearance": compensation}, eligible_trials(),
                              pending=saved.get("pending_slices", ())), None
        return None, None

    def choose_proposal(tried):
        if not viable and (recovery := _opening_recovery_trial(
                recovery_yaw, eligible_trials(), tried, baseline.config, env, result.tolerance_s, defect_caps)):
            family, recipe, parent = recovery
            extra = {"serial": True}
            if parent is not None:
                extra["construction_search"] = {"parent_sha256": parent["sha256"], "reason": "refinement of a pose that cleared the opening"}
            return family, recipe, extra
        repair, redirect = find_geometry_repair(tried) if not viable else (None, None)
        if repair is not None:
            return repair[0], repair[1], {"serial": True, "geometry_repair": redirect}
        if speed_probe is not None and key(speed_probe) not in tried:
            return probe_family, speed_probe, {}
        proposals = {family: (recipe, extra) for family, recipe, extra in targeted_trials(tried)}
        if native_search and (proposal := native_search.next(eligible_trials(), tried, key)):
            family, recipe, note = proposal
            proposals[family] = recipe, {"construction_search": note}

        def excluded(recipe):
            if key(recipe) in tried:
                return True
            settings = recipe.get("settings", {})
            if settings.get("enable_support") == "1" and support_tuning.intersection(settings):
                if support_seen.get(support_base(recipe)) == 0:
                    return True
            parent_sha = refinement_parents.get(("frontier refinement", key(recipe)))
            reference = measured_rows.get(parent_sha) if parent_sha else control
            return (not protected and recipe.keys() == {"settings"}
                    and recipe["settings"].keys() <= uniform_settings
                    and _absent_motion_feature(recipe, reference, baseline.config))

        refinement_parents.clear()
        weights = {family: (productive_families[family] + 1) / (count + 1)
                   for family, count in measured_families.items()}

        def select(options):
            return next_trial(options, eligible_trials(), exclude=excluded, family_weights=weights,
                              relevance=relevance, family_gains=family_gains,
                              pending=saved.get("pending_slices", ()))

        measured = [row for row in parents if row["sha256"] in measured_rows]
        pair = measured_gain_pair(measured, control, tried)
        if pair and pair[1] is measured[0]:
            recipe, parent = pair
            if not any(row["family"] == "measured combination" and row.get("search_parent_sha256") == parent["sha256"]
                       for row in chain(history, saved.get("pending_slices", ()))):
                return "measured combination", recipe, {"search_parent_sha256": parent["sha256"]}

        options = dict(families)
        options.update((f, [r]) for f, (r, _) in proposals.items())
        repair, redirect = find_geometry_repair(tried) if viable else (None, None)
        if repair and redirect:
            family, recipe = repair
            options[family] = [recipe, *(r for r in options.get(family, ()) if r != recipe)]
        if pair:
            frontier = options.get("frontier refinement", ())
            refinement_parents["frontier refinement", key(pair[0])] = pair[1]["sha256"]
            options["frontier refinement"] = lambda: chain((pair[0],), frontier() if callable(frontier) else frontier)
        chosen = select(options)
        if chosen:
            if redirect and chosen == repair:
                return *chosen, {"serial": True, "geometry_repair": redirect}
            family, recipe = chosen
            if family in proposals and recipe == proposals[family][0]:
                return *chosen, proposals[family][1]
            parent_sha = refinement_parents.get((family, key(recipe)))
            return family, recipe, ({"search_parent_sha256": parent_sha} if parent_sha else {})

    opening_trials = (
        _covered_opening_trials(control_geometry, families, orientation_coverage, baseline.config,
                                initial_poses=min(len(initial_orientations), max(0, budget - 3)))
    )

    def prepare_trial(proposal):
        family, recipe, extra = proposal
        row = {"family": family, "recipe": recipe}
        if parent_sha := extra.get("search_parent_sha256"):
            row["search_parent_sha256"] = parent_sha
        if note := extra.get("construction_search"):
            row["construction_search"] = note
            parent = by_sha(note["parent_sha256"], require_replay=True)
            note.update(parent_gcode_sha256=parent.get("gcode_sha256"),
                        parent_deposition_sha256=parent["deposition_sha256"])
        if repair_parent := extra.get("construction_repair"):
            row["construction_repair"] = {**repair_parent, "kind": recipe["repair"]["kind"]}
        signature = _construction_key(recipe)
        if redirect := extra.get("geometry_repair"):
            redirects.append(redirect)
            row["geometry_repair"] = redirect
        try:
            state = build_recipe(recipe)
            if "rejected" in control_geometry and (failure := control_geometry.get("failure")):
                from .optimize import _recovery_affects_placement

                rotated = rotations[recipe["pose"]][0] if "pose" in recipe else None
                if not _recovery_affects_placement(project, state, plate, failure, rotated=rotated):
                    raise ValueError("candidate does not affect the failing geometry or placement")
            row["sha256"] = state.sha256
            if state.sha256 in seen:
                raise ValueError("equivalent editable project")
            seen.add(state.sha256)
        except MachineLimitError as exc:
            row.update(machine_feasible=False, reason=str(exc))
            state = None
        except ERRORS as exc:
            row["reason"] = str(exc)
            state = None
        return row, state, signature

    nozzle = _first(baseline.config, "nozzle_diameter")
    nozzle_count = len(baseline.config.get("nozzle_diameter", "").split(","))
    split_ends = all(_tool_setting(baseline.config, "nozzle_diameter", i, 0) == 0.4 for i in range(nozzle_count))

    worker_context.update(orca=orca, single_oid=selected[0][0] if single else None,
                          floor_repair=single and global_ok and not protected)
    stock_backing = None

    @timed("solid_backing_s")
    def check_backing(analysis, row):
        nonlocal stock_backing
        row.pop("experimental_bridge_spans_mm", None)
        row.pop("backing_failure_site", None)
        if issue := _bridge_start_regression(control, row):
            return issue
        identity = row["deposition_sha256"], row["support_top_z_distance"]
        if identity == (control["deposition_sha256"], control["support_top_z_distance"]):
            return None
        if stock_backing is None:
            stock = quality.solid_backing(baseline, split_bridge_ends=split_ends)
            stock_backing = stock, _backing_limits(stock, nozzle, split_ends)
        stock, limits = stock_backing
        sites = []
        spans = quality.solid_backing(analysis, limits=limits, failed_bridge_layer=sites, split_bridge_ends=split_ends)
        issue = _solid_backing_regression(stock, spans, limits)
        if issue and sites:
            row["backing_failure_site"] = sites[0]
        if not issue and split_ends and any(after > before + 0.5 for after, before in zip(spans[1:], stock[1:])):
            row["experimental_bridge_spans_mm"] = {"both_ends": spans[1], "start_only": spans[2]}
        return issue


    assessment_pool = None
    if pool is not None:
        worker_context["quality_geometry"] = run_stats.get()["geometry"].copy()
        if not single:
            worker_context["placement_reference"] = work / "placement-reference.pkl"
            with worker_context["placement_reference"].open("wb") as stream:
                pickle.dump((baseline, placement_stock, piece_error), stream, protocol=pickle.HIGHEST_PROTOCOL)
        assessment_pool = stack.enter_context(ProcessPoolExecutor(
            max_workers=min(args.jobs, budget), mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_search_worker, initargs=(worker_context,)))
        stack.callback(cpu_pool.reset, cpu_pool.set(assessment_pool))

    def slice_worker(state, recipe):
        fresh_attempted = False

        def mark_fresh():
            nonlocal fresh_attempted
            fresh_attempted = True

        stats = {"runtime": {}}
        token = run_stats.set(stats)
        process_token = slicer.slice_processes.set(processes)
        try:
            try:
                result = slicer.slice_bytes(state.data, plate, before_fresh=mark_fresh, orca=orca)
            except ERRORS as exc:
                result = exc
            prepared = None
            if assessment_pool is not None and not isinstance(result, Exception):
                try:
                    prepared = evaluate(result, recipe, state)
                except ERRORS as exc:
                    prepared = exc
            return result, stats["runtime"], prepared, fresh_attempted
        finally:
            slicer.slice_processes.reset(process_token)
            run_stats.reset(token)

    def search_stopped():
        if stop_requested() and not saved.get("stop_search"):
            saved["stop_search"] = True
            _save_checkpoint(checkpoint, saved)
            print("Finishing dispatched evaluations, then verifying the shortlist.", flush=True)
        return saved.get("stop_search", False)

    def dispatch_trials():
        reservations = saved.setdefault("pending_slices", [])
        for reserved in list(reservations):
            row = dict(reserved)
            sha = row["sha256"]
            rejection = None
            try:
                state = build_recipe(row["recipe"])
                if state.sha256 != sha:
                    raise ValueError("reserved candidate project changed")
            except ERRORS as exc:
                rejection = f"cannot recover reserved candidate: {exc}"
                trial = None
            else:
                trial = slicer.slice_bytes(state.data, plate, cache_only=True, orca=orca)
            if trial is None:
                reservations.remove(reserved)
                row["reason"] = rejection or "interrupted before a reusable slice was saved"
                history.append(row)
                seen.add(sha)
                continue
            seen.add(sha)
            yield row, state, _construction_key(row["recipe"]), lambda: (trial, {}, None, False)
        active = {}
        while active or (not search_stopped() and not publication_pending):
            slots = native_budget - saved["used"] - (fresh_reserve if viable else 1)
            width = args.jobs + processes.max_slicers if pool is not None and viable else 1
            queued = []
            while not search_stopped() and not publication_pending and slots > 0 and len(active) + len(queued) < width:
                tried = {key(r["recipe"]) for r in history}
                pending = {key(prepared[0]["recipe"]) for prepared in chain(active.values(), queued)}
                if opening_trials is not None and not viable:
                    item = next((it for it in opening_trials if key(it[1]) not in tried | pending), None)
                    proposal = (*item, {}) if item is not None else choose_proposal(tried | pending)
                else:
                    proposal = choose_proposal(tried | pending)
                if proposal is None:
                    if not (active or queued):
                        print("No remaining eligible proposals. Verifying finalists.", flush=True)
                    break
                family, recipe, extra = proposal
                serial = (family in ("placement construction", "joint placement construction", "construction repair")
                          or bool(extra.get("geometry_repair") or recipe.get("repair")) or extra.get("serial"))
                if (active or queued) and serial:
                    break
                prepared = prepare_trial(proposal)
                row, state, _ = prepared
                if search_stopped():
                    break
                if state is None:
                    yield (*prepared, None)
                else:
                    reservations.append(dict(row))
                    saved["used"] += 1
                    queued.append(prepared)
                slots = native_budget - saved["used"] - (fresh_reserve if viable else 1)
                if serial and queued:
                    break
            if queued:
                _save_checkpoint(checkpoint, saved)
                for prepared in queued:
                    row, state, _ = prepared
                    launch = partial(slice_worker, state, row["recipe"])
                    if pool is None:
                        yield (*prepared, launch)
                    else:
                        active[pool.submit(launch)] = prepared
                if pool is None:
                    continue
            if not active:
                return
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                prepared = active.pop(future)
                yield (*prepared, future.result)

    evaluated = {r["sha256"] for r in history if "gcode_sha256" in r}

    for row, state, signature, collect in dispatch_trials():
        if state is None:
            history.append(row)
            continue
        family, recipe = row["family"], row["recipe"]
        note = row.get("construction_search")
        if note:
            parent = by_sha(note["parent_sha256"], require_replay=True)
        try:
            trial, runtime, prepared, fresh_attempted = collect()
            for name, elapsed in runtime.items():
                count_event(name, elapsed)
            if isinstance(trial, Exception):
                saved["fresh_slices"] += int(fresh_attempted)
                raise trial
            saved["fresh_slices"] += trial.runs
            row["gcode_sha256"] = trial.gcode_sha256
            evaluated.add(state.sha256)
            if isinstance(prepared, Exception):
                raise prepared
            measured, pose_offset = prepared if prepared is not None else evaluate(trial, recipe, state)
            if single and pose_offset is not None:
                pose_offsets[recipe.get("pose")] = tuple(pose_offset)
            row.update(measured)
            if note:
                reference = by_sha(note.get("reference_sha256"), parent)
                row["native_parent_timing"] = construction_search.compare_replay_time(parent, row)
                row["volume_match"] = construction_search.volume_match(reference, row)
            if not row["geometry_feasible"]:
                record_search_feedback(row)
                reason = row["early_geometry_rejection"]
                if row.get("geometry_failure") or row["geometry_failure_type"] == "ValueError":
                    feature = geometry_failure_site(reason, row["geometry_failure_type"], row.get("geometry_failure"))
                    row.update(construction=signature, failure_feature=feature)
                    failure_clusters[signature, feature] += 1
                    pose_clusters[recipe.get("pose"), feature] += 1
                    if not viable and pose_clusters[recipe.get("pose"), feature] == 2:
                        print(f"  Repeated geometry failure. Prioritizing a different construction: {feature}")
                print(f"  {family} geometry rejected: {reason}", flush=True)
            else:
                record_yield(row, state, {state.sha256}, row["gcode_sha256"], native=True)
                row.update(objective_rank(control, row))
                viable = viable or viable_parent(row)
                print(f"  [{saved['used']}/{budget} budget used or reserved, {len(evaluated)} evaluated] "
                      f"{family} {row['replay_s']:.1f}s, {row['grams']:.2f}g, joint score {row['score']:.4f}", flush=True)
                record_search_feedback(row)
                if capacity_eligible([row]):
                    refine(row)
        except MachineLimitError as exc:
            row.update(machine_feasible=False, reason=str(exc))
        except ERRORS as exc:
            row["reason"] = str(exc)
        history.append(row)
        saved["pending_slices"][:] = [pending for pending in saved["pending_slices"]
                                        if pending["sha256"] != state.sha256]

    failures = saved.setdefault("publication_failures", [])

    @timed("inner_wall_postprocess_s")
    def postprocess(state, verified, row, analysis, trace, *, selected_replay=None):
        original = verified.gcode_path.read_bytes()
        motion, edits = {"before_quality": row["quality"]}, {}
        if orca:
            return original, analysis.total_s, motion, edits
        if args.optimize_inner_walls is False:
            return inner_walls.update_estimates(original, analysis, trace), analysis.total_s, motion, edits
        try:
            ceiling, protected = inner_walls.wall_limits(
                state, project, plate, defect_caps, analysis.config.get("inner_wall_speed"))
            depth = max(_first(analysis.config, k) for k in ("top_shell_thickness", "bottom_shell_thickness"))
            final, _, trial, edits, _ = inner_walls.run(
                verified, verified.folder, min(ceiling, env["speed"]), protected, {}, "yolo", {},
                "pose" in row["recipe"], motion, shell_depth=depth, replay=(analysis, trace),
                report_revisits=False, selected_replay=selected_replay,
            )
            seconds = trial["time_s"]
        except ERRORS as exc:
            motion["reason"], seconds = str(exc), analysis.total_s
            final = inner_walls.update_estimates(original, analysis, trace)
            inner_walls.verify_moves(original.splitlines(), final, edits)
        else:
            if motion["source_gcode_sha256"] != digest(original):
                raise ValueError("replay source differs from the original toolpath")
        return final, seconds, motion, edits

    fresh_scores = saved.setdefault("fresh_scores", [])
    rejected_geometry = set(saved.get("rejected_geometry", []))

    if custom_reserve and not publication_pending:
        cooling_taus, cooling_runs = thermal.matched_cooling(entries)

    @timed("fresh_assessment_s")
    def publishable(row, state):
        if row["sha256"] != state.sha256:
            raise ValueError("recipe produced a different editable project")
        if row is control:
            if "rejected" in control_geometry:
                raise ValueError(control_geometry["rejected"])
            verified = result
        else:
            verified = slice_one(state, work)
        if verified.sha256 != state.sha256 or verified.plate != plate:
            raise ValueError("fresh slice does not identify the selected editable recipe")
        slicer.check_fresh_slice(verified, row)
        if row is control:
            slicer.read_verified_gcode(verified.gcode_path, control_sha, read=False)
            a, trace = baseline, control_trace
            fresh = dict(control_measurements)
        else:
            trace = WallTrace() if not orca else None
            a = analyze(verified.gcode_path, wall_trace=trace)
            fresh = assess(verified, row["recipe"], state, a)
        if row is not control and (issue := _unsupported_flow(fresh, env, control)):
            raise ValueError(issue)
        record_yield(fresh, state, {state.sha256})
        fresh.update(objective_rank(control, fresh))
        if note := row.get("construction_search"):
            parent_row = by_sha(note["parent_sha256"], None, require_replay=True)
            fresh["native_parent_timing"] = construction_search.compare_replay_time(parent_row, fresh)
            fresh["volume_match"] = construction_search.volume_match(by_sha(note.get("reference_sha256"), parent_row), fresh)
        try:
            evidence = (control_geometry if row is control and fresh["deposition_sha256"] == control["deposition_sha256"]
                        else geometry_verdict(state, a, fresh["deposition_sha256"]))
        except ValueError:
            rejected_geometry.add(state.sha256)
            saved["rejected_geometry"] = sorted(rejected_geometry)
            _save_checkpoint(checkpoint, saved)
            raise
        measured = {**row, **fresh, "fresh_rescored": True, "geometry_checks": evidence}
        issue = check_backing(a, measured) if row is not control else None
        return verified, a, trace, measured, issue

    regional_strategies = (*path_strategies.REGIONAL_STRATEGIES, path_strategies.HOLE_INFILL)
    custom_trials = [dict(strategy=name, status="skipped", reason=path_skip)
                     for name in regional_strategies if path_skip]

    def variant_proposals(state, parent, base, paths, groups):
        pose = parent["recipe"].get("pose")
        rotation = rotations[pose][1] if pose is not None else IDENTITY

        def stress(oid, mesh, offset, local_groups):
            if single and field:
                return field, stress_voxels, rotation, pose_offsets[pose]
            piece = (_by_object(parent) or {}).get(oid, {})
            load_cases = cases if single else piece.get("load_cases")
            transform_offset = pose_offsets[pose] if single else (*offset, 0)
            reason = "no attributable load cases" if not load_cases else "no writable sparse infill"
            if load_cases and any(g[0].feature == "Sparse infill" for g in local_groups):
                try:
                    local_field = reinforcement.targets(selected_mesh if single else mesh, load_cases)
                    return local_field, local_field.pop("voxels"), rotation, transform_offset
                except (*ERRORS, ImportError) as exc:
                    reason = str(exc) or type(exc).__name__
            custom_trials.append(dict(strategy="stress-based toolpaths", object_id=oid, status="skipped",
                                      parent_sha256=state.sha256, reason=reason))
            print(f"  Skipping stress-based toolpaths on object {oid}: {reason}.", flush=True)
            return None, [], rotation, transform_offset

        try:
            yield from path_strategies.placement_proposals(state, plate, base, paths, groups, path_env, stress, hole_infill=True)
        except ValueError as exc:
            custom_trials.extend(dict(strategy=name, status="skipped", parent_sha256=state.sha256,
                                      reason=f"placement attribution unavailable: {exc}")
                                 for name in regional_strategies)

    def variants(state, verified, parent, base_bytes):
        from dataclasses import replace

        base_sha = digest(base_bytes)
        (folder := work / "custom").mkdir(exist_ok=True)
        model, path = replace(verified, folder=folder, gcode_compressed=False), folder / f"plate_{plate}.gcode"
        path.write_bytes(base_bytes)
        paths = []
        base = analyze(path, track_deposition=True, path_trace=paths)
        if base.config.get("print_sequence") != "by layer":
            return
        if any(base.features[f] in PART for f in base.uncertain_extrusion_features):
            custom_trials.append(dict(status="rejected", strategy="regional replacements",
                                      parent_sha256=state.sha256, parent_gcode_sha256=base_sha,
                                      reason="cannot establish unconditional native part deposition"))
            return
        lines = base_bytes.splitlines(keepends=True)
        groups = list(deposition.runs(paths, lines))
        thermal_base = None
        for oid, space, name, propose in variant_proposals(state, parent, base, paths, groups):
            if saved["used"] >= budget or saved.get("custom_used", 0) >= custom_reserve:
                break
            custom_trials.append(trial := {
                "strategy": name, "object_id": oid,
                "parent_sha256": state.sha256, "parent_gcode_sha256": base_sha, "parent_score": parent["score"],
                "parent_replay_s": parent["replay_s"], "parent_grams": parent["grams"],
                "parent_sections": parent["sections"], "parent_support_mm3": base.extrusion_volume("Support"),
            })
            try:
                with timed("custom_proposal_s"):
                    variant = propose()
                saved["used"] += 1
                saved["custom_used"] = saved.get("custom_used", 0) + 1
                _save_checkpoint(checkpoint, saved)
                print(f"  Experimental {saved['custom_used']}/{custom_reserve}: {name} on object {oid}", flush=True)
                trial["parameters"] = variant.parameters
                final, measured, a, sequence, changes = deposition.replay_variant(base_bytes, space, variant, path, model)
                trial.update(changes)
                fingerprint = deposition_digest(a)
                evidence = geometry_verdict(state, a, fingerprint)
                if not evidence.get("closed_mesh_sections") or (not single and not evidence.get("all_placements_sampled")):
                    raise ValueError("missing attributable closed mesh sections for the plate")
                metrics = assess(measured, parent["recipe"], state, a, fingerprint=fingerprint)
                check_load_paths(parent, metrics)
                if metrics["deposition_sha256"] == parent["deposition_sha256"]:
                    raise ValueError("no changed deposited geometry")
                final_sha = digest(final)
                child = {**parent, **metrics, "geometry_checks": evidence, "toolpath_strategy": name,
                         "toolpath_parameters": variant.parameters, "variant_sha256": final_sha}
                record_yield(child, state, {state.sha256}, final_sha)
                child.update(objective_rank(control, child))
                trial.update(
                    status="replayed", time_s=a.total_s, grams=measured.grams, score=child["score"], gcode_sha256=final_sha,
                    sections=child["sections"], weakest_capacity_ratio=child["weakest_capacity_ratio"],
                    deposition_sha256=metrics["deposition_sha256"], quality=metrics["quality"],
                    support_mm3=metrics["support_mm3"], peak_commanded_mm3_s=metrics["peak_commanded_flow"],
                    above_nominal_s=metrics["above_nominal_commanded_s"], matched_mass=variant.equal_mass)
                if not _productive_trial(child, parent):
                    trial["publication_screen"] = "no joint gain beyond timing resolution against the native parent"
                    continue
                incumbent = printable[0] if printable else None
                if incumbent is not None and child["score"] < incumbent["score"]:
                    trial["publication_screen"] = "below independently verified joint score"
                    continue
                if issue := (_unsupported_flow(child, env, control) or _lost_component_evidence(control, child)
                             or check_backing(a, child)):
                    trial.update(status="package rejected", reason=issue)
                    continue
                if thermal_base is None:
                    thermal_base = thermal.history(base, paths, cooling_taus)
                trial["parent_thermal"] = child["parent_thermal_history"] = thermal_base
                trial["thermal"] = child["thermal_history"] = thermal.history(a, sequence, cooling_taus)
                paired_thermal = list(zip(thermal_base["sensitivity"], trial["thermal"]["sensitivity"]))
                if paired_thermal and all(x["mean_interlayer_prior_C"] is not None and y["mean_interlayer_prior_C"] is not None
                                          and y["prior_above_80C_mm"] <= x["prior_above_80C_mm"] for x, y in paired_thermal):
                    child["thermal_tie_gain_C"] = max(0.0, min(y["mean_interlayer_prior_C"] - x["mean_interlayer_prior_C"] for x, y in paired_thermal))
                yield child, final, a, measured, trial
            except (*ERRORS, ImportError) as exc:
                reason = str(exc)
                trial.update(status="rejected", reason=reason)

    def replay_edited(state, verified, row, final, analysis, replay=None):
        if replay is None:
            final_path = work / "verified-final.gcode"
            final_path.write_bytes(final)
            replay = analyze(final_path)
        if replay.object_spans != analysis.object_spans:
            raise ValueError("packaged feedrate edits changed object ownership")
        metrics = assess(verified, row["recipe"], state, replay)
        check_load_paths(row, metrics)
        return metrics

    stage = work / "sliced.3mf"

    def check_package(state, material, analysis, data, seconds, *, variant):
        if orca:
            package = material.folder / slicer.ORCA_PACKAGE
            sliced_package.verify(package, data, material.total_s,
                                  material={"grams": material.grams, "filament_g": material.filament_g}, orca_plate=plate)
            return package, None
        sliced_package.write(stage, state, material, analysis, data, seconds)
        _, exit_code = verify_package(stage, data, seconds, material if variant else None)
        return stage, exit_code

    def record_failure(failure, *, deduplicate=False):
        if not deduplicate or failure not in failures:
            failures.append(failure)
            _save_checkpoint(checkpoint, saved)

    def missing_stock_cases(candidate):
        return [dict(source=source, case=case)
                for (source, case, stock_r), (_, _, measured) in zip(
                    _load_evidence(control, control, cases, origin),
                    _load_evidence(control, candidate, cases, origin), strict=True,
                ) if stock_r is not None and stock_r > 0 and measured is None]

    best_editable, retained = None, printable is not None
    @timed("publication_decision_s")
    def consider(candidate, data, analysis, material, state, verified, seconds, *,
                 edited, bridge_issue=None, variant_trial=None):
        nonlocal printable
        native_control = candidate["sha256"] == control["sha256"] and not edited and variant_trial is None
        if not native_control and variant_trial is None:
            if reason := (_unsupported_flow(candidate, env, control) or _lost_component_evidence(control, candidate)
                          or bridge_issue):
                return reason
        incumbent = printable[0] if printable else None
        if incumbent is not None and _printable_rank(incumbent) >= _printable_rank(candidate):
            return
        try:
            verified_package, exit_code = check_package(state, material, analysis, data, seconds, variant=variant_trial is not None)
        except ERRORS as exc:
            if edited and variant_trial is None:
                return str(exc) or type(exc).__name__
            raise
        if variant_trial is not None:
            variant_trial["package_verified"] = True
        if single and components is None and origin == "declared" and any(c["kind"] == "bending" for c in cases):
            from .piece_capacity import _extrusion_issue

            if not (_extrusion_issue(baseline, PART) or _extrusion_issue(analysis, PART)):
                original, selected = [], []
                pose = candidate["recipe"].get("pose")
                rotation = rotations[pose][1] if pose is not None else IDENTITY
                section_proxies(baseline, cases, offset=pose_offsets[None], bending_compliance=original)
                section_proxies(analysis, cases, rotation, pose_offsets[pose], bending_compliance=selected)
                candidate["bending_compliance_proxy"] = {
                    "model": "beam bending only, unit transverse force and unit modulus",
                    "original": original, "selected": selected,
                }
        if not missing_stock_cases(candidate):
            saved["verified_capacity_alternative"] = dict(
                sha256=state.sha256, gcode_sha256=candidate["variant_sha256"],
                recipe=candidate["recipe"], time_s=seconds, grams=material.grams,
                score=candidate["score"], weakest_capacity_ratio=candidate["weakest_capacity_ratio"],
            )
        obsolete = _retain_winner(
            candidate, state, verified, material, seconds, exit_code,
            stage=verified_package, checkpoint=checkpoint, saved=saved, plate=plate, package_name=package_name,
            toolpath_rewritten=edited or variant_trial is not None, orca=orca,
        )
        printable = candidate, state, verified
        if obsolete is not None:
            obsolete.unlink(missing_ok=True)

    failed_finalists, failed_backing = set(), set()
    if not publication_pending:
        _save_checkpoint(checkpoint, saved)
    shortlist_rows = [row for row in capacity_eligible(history)
                      if "score" in row and not _unsupported_flow(row, env, control)]
    order, alternates = ([], {}) if publication_pending else rank_finalists(
        shortlist_rows, progress=True, bridge_control=control)
    order.insert(0, control)

    proposals = chain(order, (r for sha, r in alternates.items() if sha in failed_finalists))
    for proposal in (() if publication_pending else proposals):
        if proposal is control:
            if retained:
                continue
        elif (saved["used"] >= native_budget
              or (proposal["deposition_sha256"], proposal["support_top_z_distance"]) in failed_backing):
            continue
        # If stock is still the winner, give its best measured motion change the last
        # fresh slice before spending every slot on constructions that lose backing.
        if (proposal is not control and failed_finalists and printable and printable[0]["sha256"] == control["sha256"]
                and (proposal is order[-1] or saved["used"] + 1 == native_budget)):
            tried = failed_finalists | {f["sha256"] for f in fresh_scores}
            fallback = _stock_motion_fallback(
                (r for r in shortlist_rows if (r["deposition_sha256"], r["support_top_z_distance"]) not in failed_backing),
                control, printable[0], tried)
            # An untried distinct finalist keeps its slice unless its family already failed or the fallback outscores it.
            failed_families = {_shortlist_family(r["recipe"]) for r in shortlist_rows
                               if r["sha256"] in failed_finalists}
            if (fallback is not None and fallback is not proposal
                    and (_shortlist_family(proposal["recipe"]) in failed_families
                         or fallback["score"] > proposal["score"])):
                print(f"  Trying {fallback['family']} on the stock construction after finalist rejection.", flush=True)
                proposal = fallback
        row = proposal
        failed = True
        try:
            state = build_recipe(row["recipe"])
            verified, a, trace, row, issue = publishable(row, state)
            if issue:
                proposal["fresh_bridge_rejection"] = issue
                failed_backing.add((row["deposition_sha256"], row["support_top_z_distance"]))
                if site := row.get("backing_failure_site"):
                    proposal["backing_failure_site"] = site
                # Leave enough slices for unvisited finalists before retrying a failed one
                index = next((i for i, r in enumerate(order) if r["sha256"] == proposal["sha256"]), len(order) - 1)
                remaining = sum(1 for r in order[index + 1:]
                                if (r["deposition_sha256"], r["support_top_z_distance"]) not in failed_backing)
                if (saved.get("backing_repair_attempted") or saved["used"] + 1 + remaining > native_budget
                        or (printable is not None and row["score"] <= printable[0]["score"])):
                    raise ValueError(issue)
                retry = _bridge_repair(project, state, row, a, worker_context)
                if not retry:
                    raise ValueError(issue)
                repair, action = retry
                recipe = {**row["recipe"], "repair": repair}
                repaired = build_recipe(recipe)
                if repaired.sha256 == row["sha256"]:
                    raise ValueError(issue)
                saved["backing_repair_attempted"] = True
                failed_finalists.add(proposal["sha256"])
                print(f"  Trying {action} for the unbacked bridge at Z {site[0]:g} mm.", flush=True)
                before_repair = row
                proposal = dict(recipe=recipe, sha256=repaired.sha256, family="bridge backing repair",
                                warning=row["warning"], slicer_version=row["slicer_version"],
                                filament_g=row["filament_g"], backing_repair_parent_sha256=row["sha256"])
                state = repaired
                verified, a, trace, row, issue = publishable(proposal, state)
                if not single and not construction_repair.unchanged_placements(before_repair, row, next(iter(repair["overlap"]))):
                    raise ValueError("bridge repair changed or could not verify sibling deposition")
                if issue:
                    raise ValueError(issue)
            if (not _lost_component_evidence(control, row)
                    and (best_editable is None or row["score"] > best_editable[0]["score"])):
                best_editable = (row, state, verified)
            native_row, edit_rejection = row, None
            try:
                selected_replay = []
                final, seconds, motion, edits = postprocess(state, verified, row, a, trace, selected_replay=selected_replay)
                if edits:
                    metrics = replay_edited(state, verified, row, final, a,
                                                          next(iter(selected_replay), None))
                    if metrics["deposition_sha256"] != row["deposition_sha256"]:
                        raise ValueError("packaged feedrate edits changed deposition")
                    row = {**row, **metrics, "native_replay_s": row["replay_s"]}
            except ERRORS as exc:
                edit_rejection = str(exc) or type(exc).__name__

            def evaluate_publication(cand, data, secs, mot, is_edited):
                cand = dict(cand, motion=mot, variant_sha256=digest(data))
                record_yield(cand, state, {state.sha256}, cand["variant_sha256"], native=not is_edited)
                cand.update(objective_rank(control, cand))
                b_issue = _bridge_start_regression(control, cand) if is_edited else None
                return cand, b_issue, consider(cand, data, a, verified, state, verified, secs,
                                               edited=is_edited, bridge_issue=b_issue)

            if not edit_rejection:
                row, bridge_issue, issue = evaluate_publication(row, final, seconds, motion, bool(edits))
                if issue and edits:
                    edit_rejection = issue
            if edit_rejection:
                record_failure({"family": native_row["family"], "sha256": state.sha256,
                                "reason": edit_rejection, "stage": "inner-wall edit"}, deduplicate=True)
                final, row = verified.gcode_path.read_bytes(), native_row
                seconds, edits, motion = a.total_s, {}, {"reason": "native fallback", "edit_rejection": edit_rejection}
                row, bridge_issue, issue = evaluate_publication(row, final, seconds, motion, False)

            if not issue and not bridge_issue:
                if row["sha256"] != control["sha256"]:
                    fresh_scores.append({"sha256": row["sha256"], "score": row["score"]})
            if issue:
                proposal["fresh_bridge_rejection"] = issue
                record_failure({"family": row["family"], "sha256": row["sha256"], "reason": issue}, deduplicate=True)
                print(f"  Publication failed for {row['family']}: {issue}", flush=True)
            failed = bool(issue)
        except ERRORS as exc:
            record_failure({"family": proposal["family"], "sha256": proposal["sha256"], "reason": str(exc)}, deduplicate=True)
            print(f"  Publication failed for {proposal['family']}: {exc}", flush=True)
        if failed:
            failed_finalists.add(proposal["sha256"])

    if custom_reserve and printable and not publication_pending and saved.get("custom_used", 0) < custom_reserve:
        parent, state, verified = printable
        if not parent.get("toolpath_strategy"):
            try:
                record = saved["printable"]["record"]
                artifact = directory / f"{record['package_sha256']}.gcode.3mf"
                with zipfile.ZipFile(artifact) as archive:
                    final = archive.read(sliced_package.PLATE_GCODE)
                if digest(final) != record["final_gcode_sha256"]:
                    raise ValueError("experimental parent differs from verified package")
                print("  Checking experimental toolpaths for the verified winner...", flush=True)
                with timed("experimental_toolpaths_s"):
                    for child, data, analysis, material, trial in variants(state, verified, parent, final):
                        try:
                            if issue := consider(child, data, analysis, material, state, verified,
                                                 child["replay_s"], edited=True, variant_trial=trial):
                                trial.update(status="package rejected", reason=issue)
                        except ERRORS as exc:
                            trial.update(status="package rejected", reason=str(exc))
                            if isinstance(exc, OSError):
                                record_failure({"family": child["toolpath_strategy"], "sha256": state.sha256,
                                                "reason": str(exc), "stage": "toolpath variant"})
            except ERRORS as exc:
                record_failure({"family": parent["family"], "sha256": state.sha256,
                                "reason": str(exc), "stage": "experimental toolpaths"})
                print(f"  Experimental toolpaths failed: {exc}", flush=True)
    best_editable = printable or best_editable
    if not best_editable:
        best_editable = ({**control, "editable_fallback": "original project, printable verification failed"}, project, result)
        print("Saving the original editable project. No printable plate passed verification.")
    winner, state, verified = best_editable
    configured_flow = winner.get("configured_flow", env["nominal_flow"])
    load_evidence = _load_evidence(control, winner, cases, origin)
    weakest_case = next((c for _, c, r in load_evidence if r is not None and r == winner["weakest_capacity_ratio"]), None)
    winner = {
        **winner, "provisional": True, "weakest_load_case": weakest_case,
        "weakest_component": weakest_case.get("component") if weakest_case else None,
        "flow_setting_mm3_s": configured_flow, "flow_extrapolation": configured_flow > env["nominal_flow"],
        "above_supported_flow": configured_flow > max(env["nominal_flow"], env["calibrated_flow"]),
        "nominal_flow_mm3_s": env["nominal_flow"], "calibrated_flow_mm3_s": env["calibrated_flow"] or None,
        "physical_flow": "unmeasured", "underextrusion_risk": "unmeasured", "yield_adjustment": winner.get("yield_adjustment", "UNKNOWN"),
    }
    calibration_text = (f"{env['calibrated_flow']:g} mm3/s calibrated"
                        if env["calibrated_flow"] else "no matching flow calibration")
    replay_peak = max(winner["peak_replay_flow_by_tool"].values(), default=None)
    replay_text = f" Replay peak {replay_peak:.2f} mm3/s." if replay_peak is not None else ""
    print(f"Flow setting {configured_flow:g} vs nominal {env['nominal_flow']:g} mm3/s "
          f"({calibration_text}).{replay_text} "
          f"{winner['above_nominal_commanded_s']:.2f}s commanded over nominal. Physical flow unmeasured.")
    fresh_scored_ids = {f["sha256"] for f in fresh_scores}
    failed_native = {r["sha256"] for r in failures if "stage" not in r} - fresh_scored_ids
    publication_errors = {r["sha256"]: r["reason"] for r in failures}
    fastest_viable = [
        dict(sha256=r["sha256"], recipe=r["recipe"], replay_s=r["replay_s"], grams=r["grams"],
             score=r["score"], capacity_ratios=r["capacity_ratios"], geometry_checks=r["geometry_checks"],
             reason=publication_errors.get(r["sha256"]) or (
                 "lower fresh speed–strength score" if r["sha256"] in fresh_scored_ids
                 else "not selected for fresh publication by speed–strength ranking"
             ))
        for r in sorted(
            (r for r in history if "score" in r and r.get("geometry_feasible")
             and r["sha256"] not in rejected_geometry | failed_native and r["sha256"] != state.sha256
             and not (r.get("search_bridge_rejection") or r.get("fresh_bridge_rejection"))),
            key=lambda r: r["replay_s"],
        )[:5]
    ]
    selected_geometry = winner.get("geometry_checks", {})
    accepted = {**saved["printable"]["record"], "package": package_name} if printable else None
    publication_status = (
        ("experimental_with_deviations" if winner.get("experimental_bridge_spans_mm") or any(selected_geometry.get(f) for f in (
            "opening_deviation_sections", "baseline_opening_deviations",
            "unresolved_island_sections", "unresolved_mesh_sections", "reason"
        )) else "accepted") if accepted else "no_verified_result"
    )
    rt = (run_stats.get() or {}).get("runtime", {})
    report = dict(
        goal=args.goal, construction_search="adaptive" if native_search else None,
        construction_restrictions=native_search.restrictions if native_search else [], experimental=True,
        stage_seconds={k: v for k, v in rt.items() if k.endswith("_s")},
        evaluation_cache_hits=rt.get("evaluation_cache_hits", 0), quality_cache_hits=rt.get("geometry_hits", 0),
        distinct_candidate_evaluations=len(evaluated),
        structural_cache_hits=rt.get("structural_cache_hits", 0),
        geometry_verdict_cache_hits=rt.get("geometry_verdict_cache_hits", 0),
        plate=plate, input_sha256=input_sha, output_sha256=state.sha256,
        time_s=verified.total_s, grams=verified.grams, filament_g=verified.filament_g,
        slicer_version=verified.version, warning=verified.warning, tolerance_s=verified.tolerance_s,
        budget=budget, budget_used=saved["used"], slices_used=saved["fresh_slices"],
        jobs=getattr(args, "jobs", 1), peak_slice_jobs=max(1, processes.peak) if processes else 1,
        control_recovery_slices=saved.get("control_recovery_slices", 0),
        printer=info["printer"], filaments=info["filaments"], machine=args.machine, envelope=env,
        load_cases=cases if single else None,
        load_source=origin if single else ("per-placement" if piece_compare else "unavailable"),
        **({"unattributed_load_declaration": cases} if not single and origin == "declared" else {}),
        geometry_only_setup_assumption=info["geometry_only_setup_assumption"],
        calibration={"machine": args.machine},
        generator_controls="ordinary minimum walls, shells, support, brim and baseline floors bypassed",
        load_frame="original placed part axes, before candidate rotation",
        fixtures="opposing end eighths in part coordinates, layer-height-scale sections between them",
        eligible_families=([probe_family] if speed_probe and probe_family not in families else []) + [family for family, _ in base_families],
        rotations=rotations,
        structural_model="connected finite bead footprints and equal-area rectangular bead inertia, uncalibrated welds",
        fresh_finalist_reserve=fresh_reserve,
        verified_finalist_scores=fresh_scores, original=control, control_geometry=control_geometry, selected=winner,
        publication_status=publication_status,
        verified_time_s=accepted["time_s"] if accepted else None,
        seconds_saved=control["replay_s"] - accepted["time_s"] if accepted else None,
        evaluated_build_normals=[normals[0], *[rotations[r["recipe"]["pose"]][1][2] for r in history
                                               if r.get("geometry_feasible") is not None and r["family"] == "orientation"]],
        geometry_failure_clusters=[dict(construction=c, feature=f, count=n) for (c, f), n in failure_clusters.items()],
        geometry_redirects=redirects,
        geometry_deferred_trials=sum(r.get("reason", "").startswith("deferred timing-only") for r in history),
        fastest_viable_alternatives=fastest_viable, custom_parent_quota=1,
        custom_evaluations=saved.get("custom_used", 0), custom_evaluation_budget=custom_reserve,
        reinforcement_field=field or {"unavailable": field_failure},
        trials=history, publication_failures=failures, sliced_package=accepted or {"status": "skipped"},
        experimental_limits=["thermal contact and voxel stress fields are uncalibrated; dimensional accuracy and print yield require physical measurements"],
    )
    if not publication_pending:
        report["toolpath_variants"] = custom_trials
        if custom_reserve:
            report.update(matched_cooling_runs=cooling_runs, cooling_time_constants_s=cooling_taus)
    report["native_slicing"] = {"stock": result.native_diagnostics, "winner": verified.native_diagnostics}
    if accepted and (breakdown := export.replay_breakdown(
            control["replay_s"], control.get("feature_s"), accepted["time_s"], winner.get("feature_s"))):
        report["replay_breakdown"] = breakdown
    if accepted and (missing := missing_stock_cases(winner)):
        report["missing_stock_capacity_cases"] = missing
        report["verified_capacity_alternative"] = saved.get("verified_capacity_alternative")

    if accepted:
        saved["publication_pending"] = True
        _save_checkpoint(checkpoint, saved)
    return _publish_yolo(args, output, work, paired_work, checkpoint, project, result,
                         state, accepted, report, cases, load_evidence, input_target=input_target)


def _publish_yolo(args, output, work, paired_work, checkpoint, project, result, state, accepted, report, cases, load_evidence,
                  *, input_target):
    plate, input_sha, winner, control = report["plate"], report["input_sha256"], report["selected"], report["original"]
    package, sidecar = output.with_suffix(".gcode.3mf"), export.output_provenance(output)
    experiment = digest(key([input_sha, plate, state.sha256, cases, report["slicer_version"], (accepted or {}).get("final_gcode_sha256")]).encode())
    paired = []
    if args.baseline_output:
        report.update(experiment=experiment, variant="optimized")
        if accepted and accepted.get("toolpath_rewritten") is False and winner["recipe"].keys() <= {"settings", "object_settings"}:
            report["changes"] = [asdict(change) for change in _recipe_changes(project, plate, winner["recipe"])]
        paired = export.stage_baseline(paired_work, args.baseline_output, project.data, export.baseline_provenance(
            plate, args.goal, experiment, project.sha256, result, args.machine, experimental=True, load_cases=cases))
    stage_project, stage_report = work / "editable.3mf", work / "report.json"
    stage_project.write_bytes(state.data)
    files, raw_output, companions = [(stage_project, output), (stage_report, sidecar), *paired], output.with_suffix(".gcode"), []
    raw_sidecar = export.output_provenance(raw_output)
    if accepted:
        cached_package, selected = checkpoint.parent / f"{accepted['package_sha256']}.gcode.3mf", work / "selected.gcode.3mf"
        try:
            os.link(cached_package, selected)
        except OSError:
            shutil.copyfile(cached_package, selected)
        with zipfile.ZipFile(selected) as archive:
            raw = archive.read(f"Metadata/plate_{accepted['package_plate']}.gcode")
        if (raw_sha := digest(raw)) != accepted["final_gcode_sha256"]:
            raise ValueError("raw G-code differs from the verified sliced plate")
        raw_stage, raw_report = work / "selected.gcode", work / "raw-report.json"
        raw_stage.write_bytes(raw)
        raw_report.write_text(json.dumps({"output_format": "gcode", "plate": plate, "output_sha256": raw_sha,
                                          "project_sha256": state.sha256, "time_s": accepted["time_s"],
                                          "grams": accepted["grams"], "slicer_version": report["slicer_version"]}, indent=2) + "\n")
        report.update(raw_gcode={"package": raw_output.name, "package_sha256": raw_sha},
                      raw_gcode_provenance={"package": raw_sidecar.name, "package_sha256": digest(raw_report.read_bytes())})
        files.extend([(selected, package), (raw_stage, raw_output), (raw_report, raw_sidecar)])
        companions = [(path, sidecar) for path in (package, raw_output, raw_sidecar)]
    stage_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    export.publish_outputs(files, input_path=args.input, input_target=input_target,
                           outputs=(output, args.baseline_output) if paired else (output,),
                           companions=companions, raw_companions_for=output)
    if accepted:
        checkpoint.unlink()
        cached_package.unlink(missing_ok=True)
    print(f"Saved {output} and {sidecar}.")
    if accepted and report["custom_evaluation_budget"] and "toolpath_variants" in report:
        trials = report["toolpath_variants"]
        motion = "inner-wall speed edit" if winner.get("motion", {}).get("selected_pct") else "native toolpath"
        print(f"Custom paths: {sum('parameters' in t for t in trials)} generated, "
              f"{sum(t.get('package_verified', False) for t in trials)} package-verified; "
              f"selected {winner.get('toolpath_strategy', motion)}.")
    if not accepted:
        print("No verified print-ready plate. The saved project is for editing.")
        if alternatives := report["fastest_viable_alternatives"]:
            print(f"Fastest geometry-checked alternative {alternatives[0]['replay_s']:.2f}s. {alternatives[0]['reason']}.")
        print(f"Search checkpoint retained at {checkpoint}.")
        return 2
    print(f"Publication status {report['publication_status']}.")
    if spans := winner.get("experimental_bridge_spans_mm"):
        print(f"Experimental bridge spans: {spans['both_ends']:.2f} mm backed at both ends, "
              f"{spans['start_only']:.2f} mm backed only at the start.")
    for label, evidence in (("Original", report["control_geometry"]), ("Selected", winner.get("geometry_checks", {}))):
        if deviations := evidence.get("opening_deviations", []):
            print(f"{label} largest sampled opening deviation {deviations[0]['depth_mm']:.3f} mm "
                  f"across {evidence['opening_deviation_sections']} affected sections.")
    print(f"Verified sliced plate {package}. Raw G-code saved to {raw_output}.\nSelected recipe {key(winner['recipe'])}")
    if winner["warning"]:
        print(f"{'OrcaSlicer' if slicer.sliced_by_orca(report) else 'Bambu Studio'} warning: {winner['warning']}")
    print(f"Estimated material {control['grams']:.2f} -> {winner['grams']:.2f}g. Near-cap exposure {control['near_cap_s']:.2f} -> {winner['near_cap_s']:.2f}s.")
    for label, record in (("Original", control), ("Selected", winner)):
        q, air = record["quality"], record["quality"]["air"]
        unsupported = air["bridge_anchors"]["unsupported_start"]["paths"] + air["bridge_anchors"]["neither_end"]["paths"]
        print(f"{label} exposed bridges {air['bridges_mm']} mm, longest run along path {air['longest_bridge_mm']} mm, "
              f"{unsupported} bridge paths starting unsupported, overhang walls {air['overhang_wall_area_mm2']} mm². "
              f"Top/bottom mean solid thickness {q['top']['solid_mm']} / {q['bottom']['solid_mm']} mm.")
    if missing := report.get("missing_stock_capacity_cases"):
        print(f"Selected toolpath lost capacity evidence for {len(missing)} stock-measured load cases.")
        if alt := report.get("verified_capacity_alternative"):
            print(f"Best previously verified toolpath retaining that evidence: {duration(alt['time_s'])}, {alt['grams']:.2f} g ({alt['sha256'][:12]}).")
    for source, case, ratio in load_evidence:
        cap = "UNKNOWN" if ratio is None else f"{ratio:.3f}x control section proxy"
        print(f"  {source} {case['kind']} along {case['axis']}" + (f" (depth {case['depth']})" if case.get("depth") else "") + f": {cap}")
    cap_text = "Unknown" if (cap := winner["weakest_capacity_ratio"]) is None else f"{cap:.1%}"
    break_even = winner["break_even_capacity_at_equal_yield"]
    print(f"{winner['family']}: Weakest capacity proxy {cap_text} of original. Physical strength UNKNOWN.")
    print(f"Break-even if every load case retains the same fraction of original capacity and yield is unchanged: {break_even:.1%}.")
    if cap is not None and cap < min(break_even, 1.0) and winner["score"] > 1:
        print("The joint score favors this toolpath even though its weakest measured load case falls below that break-even.")
    print(f"\nYOLO toolpath estimates\n{'Toolpath':<10} {'Print time':>14}  {'Material':>10}  {'Capacity proxy':>14}")
    for label, seconds, grams, proxy in (("Original", control["replay_s"], control["grams"], "Baseline"),
                                         ("Verified", accepted["time_s"], accepted["grams"], cap_text)):
        print(f"{label:<10} {duration(seconds):>14}  {grams:8.2f} g  {proxy:>14}")
    print(f"Compared to original: {savings(control['replay_s'], control['grams'], accepted['time_s'], accepted['grams'])}.")
    export.print_replay_breakdown(report.get("replay_breakdown"))
    if control.get("motion_s") and winner.get("motion_s"):
        changes = [f"{name} {delta:+.1f} s" for name, stock in control["motion_s"].items()
                   if abs(delta := winner["motion_s"][name] - stock) >= 1]
        if changes:
            print("By move: " + ", ".join(changes))
    return 0
