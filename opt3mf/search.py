"""Candidate constraints, goal-specific trial order, and weighted selection."""

from __future__ import annotations

from itertools import combinations, zip_longest
from math import ceil, floor, inf, isfinite, pi
from typing import NamedTuple

from .gcode import _first
from .project import OBJECT_KEYS, Project

A1_MINI_CATALOG = [
    {"key": "bridge_speed", "feature": "Bridge", "scope": "object", "values": ["30", "40", "50", "75", "100"]},
    {"key": "top_shell_layers", "feature": "Top surface", "scope": "object", "values": ["3", "4", "5", "6"]},
    {"key": "bottom_shell_layers", "feature": "Bottom surface", "scope": "object", "values": ["2", "3", "4", "5"]},
    {"key": "sparse_infill_density", "feature": "Sparse infill", "scope": "object", "values": ["5%", "10%", "15%", "20%", "25%", "30%"]},
    {"key": "sparse_infill_pattern", "scope": "object", "values": ["grid", "gyroid", "cubic", "adaptivecubic"]},
    {"key": "wall_loops", "scope": "object", "values": ["2", "3", "4", "5"]},
    {"key": "overhang_2_4_speed", "feature": "Overhang wall", "scope": "object", "values": ["30", "40", "60", "80"]},
    {"key": "overhang_3_4_speed", "feature": "Overhang wall", "scope": "object", "values": ["20", "30", "40", "50"]},
    {"key": "overhang_4_4_speed", "feature": "Overhang wall", "scope": "object", "values": ["10", "20", "30"]},
    {"key": "outer_wall_speed", "feature": "Outer wall", "scope": "object", "values": ["60", "100", "150", "200", "250"]},
    {"key": "top_surface_speed", "feature": "Top surface", "scope": "object", "values": ["60", "100", "150", "250"]},
    {"key": "internal_solid_infill_pattern", "feature": "Internal solid infill", "scope": "object", "values": ["zig-zag"], "requires_preset": True},
    {"key": "internal_solid_infill_speed", "feature": "Internal solid infill", "scope": "object", "values": ["200", "250", "300"]},
    {"key": "sparse_infill_speed", "feature": "Sparse infill", "scope": "object", "values": ["200", "270", "350"]},
    {"key": "inner_wall_speed", "feature": "Inner wall", "scope": "object", "values": ["200", "250", "300", "350"]},
    {"key": "layer_height", "scope": "object", "values": ["0.12", "0.16", "0.2", "0.24", "0.26", "0.28"]},
    {"key": "filament_max_volumetric_speed", "scope": "print-wide", "values": ["16", "18", "21", "24"]},
    {"key": "support_type", "scope": "object", "values": ["normal(auto)", "tree(auto)"]},
    {"key": "support_on_build_plate_only", "scope": "object", "values": ["0", "1"]},
    {"key": "enable_support", "scope": "object", "values": ["1", "0"]},
    {"key": "seam_position", "scope": "object", "values": ["aligned", "back", "nearest"]},
    {"key": "infill_combination", "scope": "object", "values": ["0", "1"]},
    {"key": "flush_into_infill", "scope": "print-wide", "values": ["0", "1"]},
    {"key": "brim_type", "feature": "Brim", "scope": "object", "values": ["none", "outer_only", "full"]},
    {"key": "brim_width", "feature": "Brim", "scope": "object", "values": ["4", "6", "8"]},
    {"key": "enable_height_slowdown", "scope": "object", "values": ["1", "0"]},
    {"key": "internal_solid_infill_line_width", "feature": "Internal solid infill", "scope": "object", "values": ["0.42", "0.45", "0.47", "0.5"], "requires_preset": True, "block_only": True},
    {"key": "sparse_infill_line_width", "feature": "Sparse infill", "scope": "object", "values": ["0.42", "0.45", "0.47", "0.5"], "requires_preset": True, "block_only": True},
    {"key": "inner_wall_line_width", "feature": "Inner wall", "scope": "object", "values": ["0.4", "0.42", "0.45"], "requires_preset": True},
    {"key": "outer_wall_acceleration", "feature": "Outer wall", "scope": "print-wide", "values": ["2000", "3500", "5000", "6000"], "requires_preset": True},
    {"key": "inner_wall_acceleration", "feature": "Inner wall", "scope": "print-wide", "values": ["2500", "4000", "6000"], "requires_preset": True},
    {"key": "top_surface_acceleration", "feature": "Top surface", "scope": "print-wide", "values": ["1500", "2500", "3500"], "requires_preset": True},
    {"key": "support_style", "feature": "Support", "scope": "object", "values": ["default", "snug"], "requires_preset": True, "block_only": True},
    {"key": "support_base_pattern_spacing", "feature": "Support", "scope": "object", "values": ["2", "2.5", "3"], "requires_preset": True},
    {"key": "support_interface_top_layers", "feature": "Support interface", "scope": "object", "values": ["2", "3"], "requires_preset": True},
    {"key": "support_interface_spacing", "feature": "Support interface", "scope": "object", "values": ["0.4", "0.5", "0.6"], "requires_preset": True},
    {"key": "support_speed", "feature": "Support", "scope": "object", "values": ["100", "125", "150"], "requires_preset": True},
    {"key": "support_interface_speed", "feature": "Support interface", "scope": "object", "values": ["60", "80", "100"], "requires_preset": True},
]

FEATURE_MOTION_KEYS = {knob["key"] for knob in A1_MINI_CATALOG
                       if knob.get("feature") and knob["key"].endswith(("_speed", "_acceleration"))}

HIGHER_IS_BETTER = {
    **dict.fromkeys(("time_s", "grams", "support_g", "near_cap_s"), False),
    **dict.fromkeys(("stiffness_pct", "deposited_capacity_pct", "balanced_structure_pct", "quality_index", "quality_worst"), True),
}

GOAL_PRESETS: dict[str, tuple[dict[str, float], dict[str, tuple[str, float]]]] = {
    "balanced": ({"time_s": 3.0, "grams": 3.0, "stiffness_pct": 3.0, "quality_index": 2.0},
                 {"quality_worst": (">=", 95.0), "stiffness_pct": (">=", 98.0)}),
    "fast": ({"time_s": 5.0, "grams": 1.5}, {"quality_worst": (">=", 85.0), "stiffness_pct": (">=", 95.0)}),
    "light": ({"grams": 5.0, "time_s": 2.0}, {"quality_worst": (">=", 92.0), "deposited_capacity_pct": (">=", 95.0)}),
    "strong": ({"deposited_capacity_pct": 5.0, "time_s": 1.0, "grams": 1.0}, {"quality_worst": (">=", 92.0)}),
    "quality": ({"quality_index": 5.0, "time_s": 1.0}, {"quality_worst": (">=", 100.0)}),
}

PRIMARY_METRIC = {"fast": "time_s", "light": "grams", "strong": "deposited_capacity_pct", "quality": "quality_index"}


class GoalPolicy(NamedTuple):
    weights: dict[str, float]
    floors: dict[str, tuple[str, float]]


def _num(value: str) -> float:
    return float(value.rstrip("%"))


def _num_pair(config: dict, key: str, value: str) -> tuple[float, float] | None:
    try:
        return _num(Project._setting_text(config[key])), _num(Project._setting_text(value))
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def _is_finite(value) -> bool:
    return value is not None and isfinite(value)


def _sign(metric: str) -> int:
    return 1 if HIGHER_IS_BETTER.get(metric) else -1


def _ranking(goal: str, weights: dict[str, float]) -> dict[str, float]:
    return {PRIMARY_METRIC[goal]: 1} if goal in PRIMARY_METRIC else weights


def _goal_ranking(goal: str):
    weights, limits = GOAL_PRESETS[goal]
    return _ranking(goal, weights), limits


def _solo_gain(candidate: dict, baseline: dict, limits: dict, ranking: dict, resolution) -> float | None:
    if feasible(candidate, limits) and _clears_resolution(candidate, baseline, ranking, resolution):
        return goal_gain(candidate, baseline, ranking)
    return None


def _best_solos(solos, baseline, goal, resolution, *, ranking=None, limits=None):
    if ranking is None or limits is None:
        ranking, limits = _goal_ranking(goal)
    ranking = _ranking(goal, ranking)
    best, counts = {}, {}
    for c in solos:
        if len(c["assignment"]) != 1:
            continue
        key, value = next(iter(c["assignment"].items()))
        counts[key] = counts.get(key, 0) + 1
        if (gain := _solo_gain(c, baseline, limits, ranking, resolution)) is not None and gain > best.get(key, (0, ""))[0]:
            best[key] = gain, value
    return best, counts


def goal_policy(goal, *, orientation_capacity=False, reoriented=False, raster_piece=False, limits=None,
                structural_metric="stiffness_pct", balanced_bending=False):
    weights, preset_floors = GOAL_PRESETS[goal]
    weights, floors = dict(weights), dict(preset_floors if limits is None else limits)
    swap_capacity = (orientation_capacity and goal in ("fast", "balanced")) or (raster_piece and goal == "fast")
    if swap_capacity and (source := floors.get("stiffness_pct")) is not None:
        floors.setdefault("deposited_capacity_pct", source)
        if (orientation_capacity and reoriented) or (raster_piece and goal == "fast"):
            floors.pop("stiffness_pct", None)
    if orientation_capacity and goal == "balanced":
        weights["deposited_capacity_pct"] = weights.pop("stiffness_pct")
    if structural_metric == "deposited_capacity_pct":
        if "stiffness_pct" in weights:
            weights["deposited_capacity_pct"] = weights.pop("stiffness_pct")
        if "stiffness_pct" in floors:
            floors.setdefault("deposited_capacity_pct", floors.pop("stiffness_pct"))
    if goal == "balanced" and balanced_bending and "deposited_capacity_pct" in weights:
        weights["balanced_structure_pct"] = weights.pop("deposited_capacity_pct")
    return GoalPolicy(weights, floors)


# Try one value from each leading knob before spending more slices on any of them.
GOAL_KNOBS = {
    "balanced": ("sparse_infill_density", "outer_wall_speed", "wall_loops", "layer_height",
                 "sparse_infill_pattern", "top_shell_layers"),
    "fast": ("layer_height", "bottom_shell_layers", "sparse_infill_density", "bridge_speed",
             "sparse_infill_pattern", "inner_wall_speed", "infill_combination", "outer_wall_speed"),
    "light": ("sparse_infill_density", "sparse_infill_pattern", "wall_loops",
              "top_shell_layers", "bottom_shell_layers", "brim_type"),
    "strong": ("wall_loops", "sparse_infill_pattern", "infill_direction", "sparse_infill_density",
               "top_shell_layers", "bottom_shell_layers"),
    "quality": ("layer_height", "top_shell_layers", "bottom_shell_layers", "enable_support", "seam_position"),
}

PREFERRED = {
    "balanced": {"sparse_infill_density": ("10%", "20%"), "outer_wall_speed": ("100",), "wall_loops": ("3",),
                 "layer_height": ("0.24", "0.16"), "sparse_infill_pattern": ("adaptivecubic",)},
    "fast": {"layer_height": ("0.26", "0.24", "0.28"), "inner_wall_speed": ("350", "300"),
             "bridge_speed": ("100", "75"), "outer_wall_speed": ("250",),
             "sparse_infill_pattern": ("cubic", "adaptivecubic")},
    "light": {"sparse_infill_pattern": ("adaptivecubic", "gyroid")},
    "strong": {"wall_loops": ("5", "4", "3"), "sparse_infill_density": ("25%", "30%", "20%"),
               "top_shell_layers": ("6", "5"), "bottom_shell_layers": ("5", "4")},
    "quality": {"layer_height": ("0.16", "0.12"), "top_shell_layers": ("6", "5")},
}

BLOCK_INPUTS = (
    "top_shell_thickness", "bottom_shell_thickness", "initial_layer_print_height", "line_width",
    "sparse_infill_line_width", "internal_solid_infill_line_width", "nozzle_diameter",
    "filament_max_volumetric_speed", "enable_support", "support_base_pattern_spacing", "support_interface_spacing",
)

_STRUCTURAL_KNOBS = frozenset({"wall_loops", "sparse_infill_density", "top_shell_layers", "bottom_shell_layers"})
_INFILL_KEYS = ("sparse_infill_density", "sparse_infill_pattern", "infill_combination")
_SHELL_ROLES = {
    "top_shell_layers": ("Internal solid infill", "Top surface"),
    "bottom_shell_layers": ("Internal solid infill", "Bottom surface"),
}
_TIME_ROLES = {
    **_SHELL_ROLES, **dict.fromkeys(_INFILL_KEYS, ("Sparse infill",)),
    "wall_loops": ("Inner wall",), "support_type": ("Support", "Support interface", "Support transition"),
}
_VOLUME_ROLES = {
    **_SHELL_ROLES, **dict.fromkeys((*_INFILL_KEYS, "infill_direction"), ("Sparse infill",)),
    "wall_loops": ("Inner wall", "Outer wall"), "inner_wall_line_width": ("Inner wall",),
}
_FAMILIES = {
    **dict.fromkeys((*_INFILL_KEYS, "infill_direction"), "infill"),
    **dict.fromkeys(("wall_loops", "inner_wall_line_width", "outer_wall_line_width"), "walls"),
    **dict.fromkeys(("layer_height", "top_shell_layers", "bottom_shell_layers"), "layers"),
}
_QUALITY_FACES = {
    "layer_height": "slopes", "seam_position": "walls", "enable_support": "air",
    "top_shell_layers": "top", "bottom_shell_layers": "bottom",
}


def _knob_family(key: str) -> str:
    if key.endswith(("_speed", "_acceleration")):
        return key.rsplit("_", 1)[1]
    return "support" if key.startswith("support_") or key == "enable_support" else _FAMILIES.get(key, key)


def interleave_trials(queues):
    for row in zip_longest(*queues):
        yield from (trial for trial in row if trial is not None)


def goal_trials(goal: str, catalog: list[dict], effective: dict[str, set[str]]) -> list[tuple[dict, str]]:
    """Keep real alternatives in each round and respect pruning and defect caps."""
    priorities, preferred = GOAL_KNOBS[goal], PREFERRED[goal]
    by_key = {k["key"]: k for k in catalog
              if not k.get("block_only")}
    ordered = []
    for keys in (priorities, (key for key in by_key if key not in priorities)):
        rows = [[(knob, v) for v in dict.fromkeys((*preferred.get(key, ()), *knob["values"]))
                 if v in knob["values"] and effective.get(key) != {v}]
                for key in keys if (knob := by_key.get(key)) is not None]
        ordered.extend(interleave_trials(rows))
    return ordered


def _shell_count(thickness: float, height: float, first: float) -> int:
    return max(1, 1 + ceil((thickness - first) / height - 1e-9)) if thickness > 0 else 0


def _first_shell_height(settings: dict, face: str, height: float) -> float:
    return float(settings.get("initial_layer_print_height") or height) if face == "bottom" else height


def shell_thickness(settings: dict, face: str) -> float:
    height = float(settings["layer_height"])
    first = _first_shell_height(settings, face, height)
    layers = max(int(settings[f"{face}_shell_layers"]), _shell_count(float(settings.get(f"{face}_shell_thickness") or 0), height, first))
    return first + (layers - 1) * height if layers else 0.0


def _matched_shells(settings: dict, face: str, height: float) -> int:
    return _shell_count(shell_thickness(settings, face), height, _first_shell_height(settings, face, height))


def _matched_shell_layers(stock: dict, height: float, allowed: dict | None = None) -> dict[str, str]:
    out = {}
    for face in ("top", "bottom"):
        key = f"{face}_shell_layers"
        if stock.get(key):
            count = str(_matched_shells(stock, face, height))
            if allowed is None or (int(count) < int(stock[key]) and count in allowed.get(key, ())):
                out[key] = count
    return out


def raster_trials(motion, resolution_s):
    sparse = motion.get("Sparse infill", {})
    if sparse.get("acceleration_s", 0) > max(resolution_s, sparse.get("near_cap_s", 0)):
        yield {"sparse_infill_pattern": "alignedrectilinear", "infill_direction": "90"}
        yield {"sparse_infill_pattern": "rectilinear", "infill_direction": "0"}


def raster_density(density, stock_volume, trial_volume, *, digits: int):
    """First-order density correction to recover missing sparse-road volume."""
    if 0 < trial_volume < .95 * stock_volume and 0 < density < 100:
        value = round(min(100, density * stock_volume / trial_volume), digits or None)
        if value > density:
            return f"{value:g}%"
    return None


def bead_area(width: float, height: float) -> float:
    return height * (width - (1 - pi / 4) * height)


def _flow_speed_ceiling(config, key, machine_limit):
    height = _first(config, "layer_height")
    width_key = key.replace("_speed", "_line_width")
    if not _first(config, width_key):
        width_key = "line_width"
    width = 0 if "%" in str(config.get(width_key, "")) else _first(config, width_key)
    flow = _first(config, "filament_max_volumetric_speed")
    ceiling = machine_limit
    if width >= height > 0 and flow > 0:
        ceiling = min(ceiling, flow / bead_area(width, height))
    return ceiling


def native_motion_catalog(catalog, config, pinned, speed_limit=inf):
    """Add an intermediate speed for conservative profiles; keep one trial at saturation."""
    out = []
    for knob in catalog:
        key = knob["key"]
        if key not in ("inner_wall_speed", "sparse_infill_speed", "internal_solid_infill_speed") or key in pinned:
            out.append(knob)
            continue
        stock = _first(config, key)
        values = sorted(map(float, knob["values"]))
        if stock <= 0 or not values:
            out.append(knob)
            continue
        machine_limit = min(speed_limit, *(_first(config, "machine_max_speed_" + axis, inf) for axis in "xy"))
        if stock < values[0]:
            midpoint = round((stock * values[0]) ** .5)
            if stock < machine_limit < midpoint:
                bounded = (stock * machine_limit) ** .5
                midpoint = round(bounded)
                if not stock < midpoint < machine_limit:
                    midpoint = bounded
            if stock < midpoint < values[0]:
                values.insert(0, midpoint)
        ceiling = _flow_speed_ceiling(config, key, machine_limit)
        speeds = []
        for value in values:
            if stock < value <= machine_limit:
                speeds.append(f"{value:g}")
                if value >= ceiling:
                    break
        if speeds:
            out.append({**knob, "values": speeds, "speed_ceiling": ceiling})
    return out


def deliberate_blocks(catalog: list[dict], effective: dict[str, set[str]], *,
                      single_filament: bool, validated_flow: float = 0.0):
    """Probe stock-relative tradeoffs without requiring successful solo trials."""
    allowed = {knob["key"]: knob["values"] for knob in catalog}
    stock = {key: next(iter(values)) for key, values in effective.items() if len(values) == 1}

    def options(key, *, higher):
        try:
            bound = (max if higher else min)(_num(v) for v in effective.get(key, ()))
        except (ValueError, AttributeError):
            return []
        return [v for v in sorted(allowed.get(key, ()), key=_num)
                if (_num(v) > bound if higher else _num(v) < bound)][:2]

    wall_blocks = [{"wall_loops": w, "sparse_infill_density": d}
                   for w in options("wall_loops", higher=True)
                   for d in options("sparse_infill_density", higher=False)]
    if wall_blocks and (cur_pat := stock.get("sparse_infill_pattern")):
        if pat := next((p for p in allowed.get("sparse_infill_pattern", ()) if p != cur_pat), None):
            wall_blocks.insert(1, {**wall_blocks[0], "sparse_infill_pattern": pat})

    shell_blocks = [
        {"layer_height": h, **shells}
        for h in sorted(allowed.get("layer_height", ()), key=float)
        if stock.get("layer_height") and float(h) > float(stock["layer_height"])
        and (shells := _matched_shell_layers(stock, float(h), allowed))
    ]

    extrusion_blocks, raised_flow_blocks = [], []
    if single_filament and all(stock.get(k) for k in ("layer_height", "nozzle_diameter", "filament_max_volumetric_speed")):
        height, nozzle, cap = (float(stock[k]) for k in ("layer_height", "nozzle_diameter", "filament_max_volumetric_speed"))
        for feature in ("sparse_infill", "internal_solid_infill"):
            width_key, speed_key = f"{feature}_line_width", f"{feature}_speed"
            if width_key not in allowed:
                continue
            try:
                width = float(stock.get(width_key) or 0) or float(stock.get("line_width") or 0)
                speed = float(stock.get(speed_key) or 0)
            except ValueError:
                continue
            wider = round(min(1.25 * nozzle, width + 0.05), 2)
            if width <= height or wider <= width or speed <= 0 or cap <= 0:
                continue
            stock_flow, wider_area = speed * bead_area(width, height), bead_area(wider, height)
            if 0 < (slower := floor(min(cap, stock_flow) / wider_area)) < speed:
                extrusion_blocks.append({width_key: f"{wider:g}", speed_key: str(slower)})
                if (raised_block := next(
                    ({width_key: f"{wider:g}", speed_key: str(ns), "filament_max_volumetric_speed": v}
                     for v in allowed.get("filament_max_volumetric_speed", ())
                     if cap < (r := float(v)) <= validated_flow and slower < (ns := floor(min(r, stock_flow) / wider_area)) < speed),
                    None,
                )):
                    raised_flow_blocks.append(raised_block)

    support_blocks = []
    if (effective.get("enable_support") == {"1"} and (st := stock.get("support_type")) in {"normal(auto)", "tree(auto)"}
            and (kind := "normal(auto)" if st.startswith("tree") else "tree(auto)") in allowed.get("support_type", ())):
        body, interface = stock.get("support_base_pattern_spacing"), stock.get("support_interface_spacing")
        if body and float(body) > 0 and interface and float(interface) > 0:
            snug = kind == "normal(auto)" and stock.get("support_style") not in (None, "snug") and "snug" in allowed.get("support_style", ())
            support_blocks = [
                {"support_type": kind, "support_base_pattern_spacing": f"{float(body) * bs:.3g}",
                 "support_interface_spacing": f"{float(interface) * is_:.3g}",
                 **({"support_style": "snug"} if bs > 1 and snug else {})}
                for bs, is_ in ((1.2, 0.8), (0.8, 1.2))
            ]

    yield from interleave_trials((wall_blocks, shell_blocks, [*extrusion_blocks, *raised_flow_blocks], support_blocks))


WALL_SPEEDS = {"inner_wall_speed", "outer_wall_speed"}
COOLING_KNOB = {"key": "slow_down_layer_time", "scope": "print-wide"}


def cooling_targets(config):
    if _first(config, "slow_down_for_layer_cooling") == 1:
        yield from (str(seconds) for seconds in (3, 2) if seconds < _first(config, "slow_down_layer_time"))


def scoped_wall_speeds(project, eligible, times, max_speed, defect_caps, tolerance_s, *, allow_overrides=False):
    for oid in sorted(eligible & times.keys()):
        config = project.settings_snapshot(oid)
        pinned = {} if allow_overrides else project.object_overrides(oid)
        diagnostics = {"config": config, "feature_s": times[oid]}
        for knob in A1_MINI_CATALOG:
            key = knob["key"]
            if (key not in WALL_SPEEDS or not project.has_key(key)
                    or key in pinned or _first(config, key) <= 0):
                continue
            bounded = {**knob, "speed_ceiling": _flow_speed_ceiling(config, key, max_speed)}
            for value in knob["values"]:
                if (float(value) <= max_speed and float(value) < defect_caps.get(key, inf)
                        and recoverable_seconds(bounded, value, diagnostics) > tolerance_s):
                    yield oid, bounded, value, diagnostics


def recoverable_seconds(knob: dict, value: str, analysis: dict, *, cruise_only=True) -> float:
    """A ranking prior from stock path times and the setting's available headroom."""
    key, feature = knob["key"], knob.get("feature")
    feature_s, motion, config = analysis.get("feature_s", {}), analysis.get("bottlenecks", {}), analysis.get("config", {})
    if key == "slow_down_layer_time":
        return sum(row.get("short_layer_exposure_s", 0) for row in motion.values())
    if key == "filament_max_volumetric_speed":
        cap, target = analysis.get("flow", {}).get("cap", 0), float(value)
        if cap is None or target <= 0:
            return 0.0
        return sum(r.get("near_cap_s", 0) for r in motion.values()) * max(0, 1 - cap / target)
    if feature and key.endswith("_acceleration"):
        try:
            old = float(config[key]) or float(config["default_acceleration"])
            return motion.get(feature, {}).get("acceleration_s", 0) * max(0, 1 - (old / float(value))**0.5)
        except (KeyError, ValueError, TypeError):
            return 0.0
    if feature and key.endswith("_speed"):
        if (pair := _num_pair(config, key, value)) is None:
            return 0.0
        row = motion.get(feature, {})
        elapsed = row.get("extrusion_s", feature_s.get(feature, 0))
        controllable = max(0, elapsed - max(row.get("acceleration_s", 0), row.get("near_cap_s", 0), row.get("commanded_near_cap_s", 0)))
        seconds = min(controllable, row.get("cruise_s", elapsed)) if cruise_only else controllable
        target = min(pair[1], knob.get("speed_ceiling", inf))
        return seconds * max(0, 1 - pair[0] / target) if target > 0 else 0.0
    roles = feature_s.keys() - {"Custom", "Flush"} if key == "layer_height" else _TIME_ROLES.get(key, (feature,) if feature else ())
    seconds = sum(feature_s.get(role, 0) for role in roles)
    if (pair := _num_pair(config, key, value)) is None:
        return 0.20 * seconds
    old, new = pair
    if key == "layer_height" and new > 0:
        return seconds * max(0, 1 - old / new)
    return seconds * max(0, 1 - new / old) if old > 0 and key in _STRUCTURAL_KNOBS else 0.10 * seconds


def defer_speed_probe(knob, value, analysis, measured, baseline, tolerance, *, prior=True):
    """Try other stock-relative settings before repeating an ineffective speed increase."""
    key, feature = knob["key"], knob.get("feature")
    if not (feature and key.endswith("_speed") and (pair := _num_pair(analysis.get("config", {}), key, value))
            and (feature_time := analysis.get("feature_s", {}).get(feature)) is not None and pair[1] > pair[0]):
        return False
    motion = analysis.get("bottlenecks", {}).get(feature, {})
    if prior and ({"extrusion_s", "acceleration_s", "cruise_s", "near_cap_s"} <= motion.keys()
            and recoverable_seconds(knob, value, analysis) <= tolerance):
        return True
    samples = sorted((float(row["assignment"][key]), row["time_s"], seconds) for row in measured
                     if row["assignment"].keys() == {key} and float(row["assignment"][key]) > pair[0]
                     and (seconds := row.get("feature_s", {}).get(feature)) is not None)
    if len(samples) >= 2 and pair[1] > samples[-1][0]:
        lower, higher = samples[-2:]
        if lower[0] < higher[0] and abs(lower[1] - higher[1]) <= tolerance and abs(lower[2] - higher[2]) <= tolerance:
            return True
    return any(speed <= pair[1] and baseline["time_s"] - total <= tolerance and feature_time - seconds <= tolerance
               for speed, total, seconds in samples)


def _goal_prior(knob, value, analysis, goal):
    key, keys = knob["key"], GOAL_KNOBS[goal]
    rank_prior = 0.05 * (len(keys) - keys.index(key)) / len(keys) if key in keys else 0
    pair = _num_pair(analysis.get("config", {}), key, value)
    if goal == "quality":
        quality = analysis.get("quality") or {}
        if (face := _QUALITY_FACES.get(key)) and quality and not (quality.get(face) or {}).get("area_mm2"):
            return 0
        if (key == "layer_height" and (pair is None or pair[1] >= pair[0])) or (
                key in ("top_shell_layers", "bottom_shell_layers") and pair is not None and pair[1] < pair[0]):
            return 0
        return rank_prior
    if goal == "strong" and key.startswith(("support_", "enable_support", "infill_combination")):
        return 0
    if key in _STRUCTURAL_KNOBS and pair is not None and ((goal == "light" and pair[1] >= pair[0]) or (goal == "strong" and pair[1] <= pair[0])):
        return 0
    if analysis.get("volumes") is None:
        return rank_prior
    return material_prior(knob, analysis)


def material_prior(knob, analysis):
    key = knob["key"]
    volumes = {**analysis.get("volumes", {}), "Support": analysis.get("support_mm3") or 0}
    total = sum(volumes.values())
    roles = ("Support",) if _knob_family(key) == "support" else _VOLUME_ROLES.get(key, ())
    return 0.05 * sum(volumes.get(role, 0) for role in roles) / total if total else 0


def prioritized_trial(trials, analysis, measured, goal, baseline, attempted=None, resolution=None,
                      explore=False, *, ranking=None, limits=None):
    """Choose the next solo using measured feasible gains and a motion-time prior."""
    best_solos, counts = _best_solos(measured, baseline, goal, resolution, ranking=ranking, limits=limits)
    counts = counts if attempted is None else attempted
    wall_accels = ("outer_wall_acceleration", "inner_wall_acceleration")
    if goal == "fast" and not explore and resolution and not any(counts.get(k) for k in wall_accels):
        options = [(recoverable_seconds(k, v, analysis), i) for i, (k, v) in enumerate(trials) if k["key"] in wall_accels]
        if options and (best := max(options))[0] > resolution.get("time_s", 0):
            return trials.pop(best[1])
    attempted_families = {_knob_family(k) for k, n in counts.items() if n}
    eligible = [i for i, (k, _) in enumerate(trials) if _knob_family(k["key"]) not in attempted_families] if explore else []
    def priority(i):
        knob, value = trials[i]
        evidence = knob.get("evidence", analysis)
        if goal in ("fast", "balanced") and knob.get("feature") and knob["key"].endswith("_speed") and "object_id" not in knob and knob["key"] in best_solos:
            # Rank the next speed against the fastest measured result for this setting.
            measured_value = best_solos[knob["key"]][1]
            gain = recoverable_seconds(knob, value, evidence) - recoverable_seconds(knob, measured_value, evidence)
            return max(0, gain) / baseline["time_s"] / (1 + counts.get(knob["key"], 0))**2
        prior = (min(0.25, recoverable_seconds(knob, value, evidence, cruise_only=goal == "fast") / baseline["time_s"])
                 if goal in ("fast", "balanced") or "object_id" in knob or knob["key"] == COOLING_KNOB["key"]
                 else _goal_prior(knob, value, analysis, goal))
        return (prior + min(0.4, best_solos.get(knob["key"], (0, ""))[0])) / (1 + counts.get(knob["key"], 0))**2
    return trials.pop(max(eligible or range(len(trials)), key=priority))


def _clears_resolution(candidate, baseline, weights, resolution):
    resolution = resolution or {}
    return any(_sign(m) * (cur - ref) > resolution.get(m, 0) for m, w in weights.items()
               if w > 0 and _is_finite(cur := candidate.get(m)) and _is_finite(ref := baseline.get(m)))


def combination_trials(solos: list[dict], baseline: dict, goal: str, resolution=None, *, ranking=None, limits=None):
    """Combine the best measured value of each useful setting."""
    best, _ = _best_solos(solos, baseline, goal, resolution, ranking=ranking, limits=limits)
    ranked = sorted(best, key=lambda k: -best[k][0])
    subsets = ([ranked[:2]] if len(ranked) >= 2 else []) + (
        [ranked[:3], *sorted(list(combinations(ranked, 2))[1:], key=lambda p: -sum(best[k][0] for k in p))]
        if len(ranked) > 2 else []
    )
    if goal in ("fast", "balanced") and subsets:
        # Put compatible measured motion gains on the leading construction in one slice.
        motion = [k for k in ranked[2:] if k in FEATURE_MOTION_KEYS]
        if motion:
            joint = [*ranked[:2], *motion]
            subsets = [joint, *(s for s in subsets if s != joint)]
    yield from ({k: best[k][1] for k in subset} for subset in subsets)


def interaction_trials(solos, baseline, goal, resolution=None, *, ranking=None, limits=None):
    """Probe distinct settings even when their individual gains were nonpositive."""
    if ranking is None or limits is None:
        ranking, limits = _goal_ranking(goal)
    ranking = _ranking(goal, ranking)
    required = limits.keys() | {m for m, w in ranking.items() if w > 0}
    exploratory, positive = {}, {}
    for c in solos:
        if len(c["assignment"]) != 1 or not all(_is_finite(c.get(m)) for m in required):
            continue
        key, value = next(iter(c["assignment"].items()))
        if (gain := _solo_gain(c, baseline, limits, ranking, resolution)) is not None and gain > 0:
            positive[key] = min(positive.get(key, (inf, "")), (-gain, value))
        else:
            shortfall = sum(max(0, (bound - c[m]) if op == ">=" else (c[m] - bound)) / (abs(bound) or 1)
                            for m, (op, bound) in limits.items())
            priority = (shortfall, abs(goal_gain(c, baseline, ranking)), value)
            exploratory[key] = min(exploratory.get(key, priority), priority)
    weak = sorted(exploratory, key=lambda k: (exploratory[k], k))[:4]
    strong = sorted(positive, key=lambda k: (positive[k], k))
    pairs = [{a: exploratory[a][-1], b: exploratory[b][-1]} for a, b in combinations(weak, 2)]
    mixed = ({a: exploratory[a][-1], b: positive[b][-1]} for a in weak for b in strong if a != b)
    yield from pairs[:1]
    if (first := next(mixed, None)):
        yield first
    yield from pairs[1:]
    yield from mixed


def neighbor_trials(assignment: dict[str, str], catalog: list[dict]):
    """Try adjacent numeric values and alternative categories."""
    for knob in catalog:
        key, values = knob["key"], knob["values"]
        if (cur := assignment.get(key)) not in values:
            continue
        try:
            ordered = sorted(values, key=_num)
            i = ordered.index(cur)
            alts = ordered[max(0, i - 1):i] + ordered[i + 1:i + 2]
        except ValueError:
            alts = [v for v in values if v != cur]
        yield from ({**assignment, key: v} for v in alts)


def check_scope(key: str, per_object: bool) -> None:
    if per_object and key not in OBJECT_KEYS:
        raise ValueError(f"{key!r} is ignored per-object by Bambu Studio; set it print-wide")


def feasible(point: dict, limits: dict[str, tuple[str, float]]) -> bool:
    return all(_is_finite(v := point.get(g)) and (v <= b if op == "<=" else v >= b if op == ">=" else True)
               for g, (op, b) in limits.items())


def dominates(a: dict, b: dict, goals: list[str]) -> bool:
    better = False
    for g in goals:
        x, y = a.get(g), b.get(g)
        if x is None or y is None or (d := _sign(g) * (x - y)) < 0:
            return False
        better = better or d > 0
    return better


def pareto(points: list[dict], goals: list[str]) -> list[int]:
    return [i for i, p in enumerate(points) if not any(dominates(q, p, goals) for j, q in enumerate(points) if j != i)]


def goal_gain(candidate: dict, baseline: dict, weights: dict) -> float:
    """Weighted fractional gain using the fixed baseline as the unit of comparison."""
    return sum((w * _sign(m) * (cur - ref) / abs(ref) for m, w in weights.items()
                if w > 0 and (ref := baseline.get(m)) and (cur := candidate.get(m)) is not None), 0.0)


_TRADEOFF_METRICS = ("time_s", "grams", "stiffness_pct", "deposited_capacity_pct", "quality_index", "quality_worst")


def refinement_archive(candidates: list[dict], baseline: dict, goal: str, leader: dict, *,
                       eligible=None, weights=None) -> list[dict]:
    """Expand the leader and Pareto alternatives, with a feasible block as backfill."""
    default_weights, limits = GOAL_PRESETS[goal]
    weights = default_weights if weights is None else weights
    objectives = tuple(k for k, w in weights.items() if w > 0)
    pool = sorted(
        (c for c in candidates if (c["assignment"] or c["reoriented"]) and all(_is_finite(c.get(m)) for m in objectives)
         and (eligible(c) if eligible else feasible(c, limits) and (goal == "light" or not c["reoriented"]))),
        key=lambda c: -goal_gain(c, baseline, _ranking(goal, weights)),
    )
    def ids(c):
        recipe = c.get("effective_recipe_sha256")
        out = {("recipe", (frozenset(c["assignment"].items()), c.get("target")) if recipe is None else recipe)}
        if dep := c.get("deposition_digest"):
            out.add(("deposition", dep, tuple(c.get(m) for m in _TRADEOFF_METRICS)))
        return out

    archive, represented = [leader], ids(leader)
    metrics = (*objectives, *(m for m in _TRADEOFF_METRICS if m not in objectives and all(_is_finite(c.get(m)) for c in pool)))
    frontier = [pool[i] for i in pareto(pool, metrics) if not dominates(leader, pool[i], metrics)]
    block = next((c for c in pool if c.get("block") and represented.isdisjoint(ids(c))), None)
    for c in (*frontier, *([block] if block is not None else ()), *pool):
        if represented.isdisjoint(keys := ids(c)):
            archive.append(c)
            represented.update(keys)
            if len(archive) == 3:
                break
    return archive


def pick(points: list[dict], weights: dict[str, float], limits: dict[str, tuple[str, float]] | None = None,
         *, reference: dict | None = None) -> int | None:
    """Choose the best weighted gain with scales independent of other candidates."""
    if not (goals := [g for g, w in weights.items() if w > 0]) or not points:
        return None
    base = points[0] if reference is None else reference
    ok = (i for i, p in enumerate(points) if feasible(p, limits or {}) and all(_is_finite(p.get(g)) for g in goals))
    return max(ok, key=lambda i: (goal_gain(points[i], base, weights), -len(points[i].get("assignment", {})), -i), default=None)


def prune_knobs(catalog: list[dict], baseline_analysis: dict, baseline_gcode: dict,
                goal: str = "fast", *, validated_flow: float = 0.0) -> list[dict]:
    """Prune knobs using the selected goal and measured feature time."""
    feature_times = baseline_analysis.get("feature_s", {})
    cap = baseline_gcode.get("flow", {}).get("cap")
    kept = []
    for knob in catalog:
        key, feature, values = knob["key"], knob.get("feature", ""), knob["values"]
        if key == "filament_max_volumetric_speed":
            values = values if cap is None else [v for v in values if float(v) <= max(cap, validated_flow)]
        elif feature and feature_times.get(feature, 0 if feature_times else 1) < 0.5:
            continue
        if values is knob["values"] or values:
            kept.append(knob if values is knob["values"] else {**knob, "values": values})
    return kept


def wall_pairs(nozzle: float):
    """Yield candidate wall counts and nozzle-scaled bead widths."""
    if nozzle > 0:
        for count, ratio in ((2, 1.5), (2, 1.75), (3, 1.5), (2, 1.25), (3, 1.75), (3, 1.25), (1, 1.5), (4, 1.25)):
            yield count, round(nozzle * ratio, 3)


def joint_wall_speed(stock, assignment, caps):
    get = lambda k: float(assignment.get(k, stock[k]))
    height, width = get("layer_height"), get("inner_wall_line_width")
    cap = min(get("filament_max_volumetric_speed"),
              float(stock["inner_wall_speed"]) * bead_area(float(stock["inner_wall_line_width"]), float(stock["layer_height"])),
              float(stock["machine_max_speed_e"]) * pi * (float(stock["filament_diameter"]) / 2)**2,
              caps.get("filament_max_volumetric_speed", inf) * .999)
    if not 0 < height < width or cap <= 0:
        return None
    speed = min(get("inner_wall_speed"), float(stock["machine_max_speed_x"]), float(stock["machine_max_speed_y"]),
                floor(cap / bead_area(width, height)),
                ceil(caps["inner_wall_speed"]) - 1 if "inner_wall_speed" in caps else inf)
    return f"{speed:g}" if speed > 0 else None


def joint_wall_trials(stock, pinned, *, strong=False, seed=None, quality_floor=0, caps=None):
    """Stock-height anchors followed by a measured shell, fill or layer refinement."""
    try:
        count = int(stock["wall_loops"])
        height, width, nozzle = float(stock["layer_height"]), float(stock["inner_wall_line_width"]), float(stock["nozzle_diameter"])
        vals = [float(stock[k]) for k in ("inner_wall_speed", "filament_max_volumetric_speed", "filament_diameter",
                                          "machine_max_speed_x", "machine_max_speed_y", "machine_max_speed_e")]
    except (KeyError, ValueError, TypeError):
        return
    if not all(isfinite(v) and v > 0 for v in (height, width, *vals)) or nozzle != 0.4 or not 2 <= count <= 5 or width <= height:
        return
    caps, base = caps or {}, (seed["assignment"] if seed else {})
    if seed is None:
        target = count if "wall_loops" in pinned else (min(5, count + 1) if strong else max(2, count - 1))
        anchors = [(target, w, {}) for w in dict.fromkeys(w for _, w in wall_pairs(nozzle))]
        anchors.insert(1, (count if target != count else min(5, count + 1), 0.6, {}))
        anchors.append((target, 0.45, {}))
    else:
        target, w, extras = int(base.get("wall_loops", count)), float(base.get("inner_wall_line_width", width)), []
        if seed["quality_floor_terms"].get("top_retention", 100) < quality_floor and stock.get("top_shell_layers") and (layers := int(stock["top_shell_layers"]) + 1) <= 6:
            extras.append({"top_shell_layers": str(layers)})
        if (density := _num(stock.get("sparse_infill_density") or "0")) > 5:
            extras.append({"sparse_infill_density": f"{max(n for n in (5, 10, 15, 20, 25, 30) if n < density)}%"})
        if all(stock.get(f"{f}_shell_layers") for f in ("top", "bottom")) and (h := next((h for h in (0.16, 0.20, 0.24, 0.28) if h > height), None)) is not None:
            extras.insert(1 if extras else 0, {"layer_height": str(h), **_matched_shell_layers(stock, h)})
        anchors = [(target, w, extra) for extra in extras]
    numeric_keys = ("wall_loops", "inner_wall_line_width", "inner_wall_speed")
    for walls, w, extra in anchors:
        changes = {**base, "wall_loops": str(walls), "inner_wall_line_width": f"{w:g}", **extra}
        if not (rate := joint_wall_speed(stock, changes, caps)):
            continue
        changes["inner_wall_speed"] = rate
        changes = {k: v for k, v in changes.items()
                   if stock.get(k) is None or (v != stock[k] and (k not in numeric_keys or float(v) != float(stock[k])))}
        if changes and not pinned.intersection(changes):
            yield changes


def select_winner(candidates: list[dict], baseline_metrics: dict, baseline_winner: dict,
                   weights: dict, limits: dict | None, *, primary: str | None = None,
                   resolution: dict | None = None) -> dict:
    """Optimize the primary metric, using the weighted score to break near ties."""
    resolution, pool = resolution or {}, [baseline_winner, *candidates]
    if primary:
        goals = [k for k, w in weights.items() if w > 0]
        pool = [c for c in pool if _clears_resolution(c, baseline_metrics, {primary: 1}, resolution)
                and all(_is_finite(c.get(g)) for g in goals) and feasible(c, limits or {})]
        if pool:
            best = (max if HIGHER_IS_BETTER[primary] else min)(c[primary] for c in pool)
            pool = [c for c in pool if abs(c[primary] - best) <= resolution.get(primary, 0)]
    else:
        pool = [c for c in pool if c is baseline_winner or (
            _clears_resolution(c, baseline_metrics, weights, resolution)
            and goal_gain(c, baseline_metrics, weights) > 0)]
    idx = pick(pool, weights, limits, reference=baseline_metrics)
    return pool[idx] if idx is not None else baseline_winner
