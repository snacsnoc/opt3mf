"""Candidate constraints, goal-specific trial order, and goal floors."""

from __future__ import annotations

from math import ceil, inf, pi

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

GOAL_PRESETS: dict[str, dict[str, tuple[str, float]]] = {
    "balanced": {"quality_worst": (">=", 95.0), "capacity_pct": (">=", 98.0)},
    "fast": {"quality_worst": (">=", 85.0), "capacity_pct": (">=", 95.0)},
}


def _num(value: str) -> float:
    return float(value.rstrip("%"))


def _num_pair(config: dict, key: str, value: str) -> tuple[float, float] | None:
    try:
        return _num(Project._setting_text(config[key])), _num(Project._setting_text(value))
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


# Try one value from each leading knob before spending more slices on any of them.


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


def _knob_family(key: str) -> str:
    if key.endswith(("_speed", "_acceleration")):
        return key.rsplit("_", 1)[1]
    return "support" if key.startswith("support_") or key == "enable_support" else _FAMILIES.get(key, key)


def _shell_count(thickness: float, height: float, first: float) -> int:
    return max(1, 1 + ceil((thickness - first) / height - 1e-9)) if thickness > 0 else 0


def _first_shell_height(settings: dict, face: str, height: float) -> float:
    return float(settings.get("initial_layer_print_height") or height) if face == "bottom" else height


def shell_thickness(settings: dict, face: str) -> float:
    height = float(settings["layer_height"])
    first = _first_shell_height(settings, face, height)
    layers = max(int(settings[f"{face}_shell_layers"]), _shell_count(float(settings.get(f"{face}_shell_thickness") or 0), height, first))
    return first + (layers - 1) * height if layers else 0.0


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


WALL_SPEEDS = {"inner_wall_speed", "outer_wall_speed"}


def cooling_targets(config):
    if _first(config, "slow_down_for_layer_cooling") == 1:
        yield from (str(seconds) for seconds in (3, 2) if seconds < _first(config, "slow_down_layer_time"))


def scoped_wall_speeds(project, eligible, times, max_speed, tolerance_s, *, allow_overrides=False):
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
                if (float(value) <= max_speed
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


def material_prior(knob, analysis):
    key = knob["key"]
    volumes = {**analysis.get("volumes", {}), "Support": analysis.get("support_mm3") or 0}
    total = sum(volumes.values())
    roles = ("Support",) if _knob_family(key) == "support" else _VOLUME_ROLES.get(key, ())
    return 0.05 * sum(volumes.get(role, 0) for role in roles) / total if total else 0


def check_scope(key: str, per_object: bool) -> None:
    if per_object and key not in OBJECT_KEYS:
        raise ValueError(f"{key!r} is ignored per-object by Bambu Studio; set it print-wide")


def wall_pairs(nozzle: float):
    """Yield candidate wall counts and nozzle-scaled bead widths."""
    if nozzle > 0:
        for count, ratio in ((2, 1.5), (2, 1.75), (3, 1.5), (2, 1.25), (3, 1.75), (3, 1.25), (1, 1.5), (4, 1.25)):
            yield count, round(nozzle * ratio, 3)




