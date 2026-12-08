"""G-code analysis and motion replay modeling Bambu Studio's
motion-planning behavior.
"""

# Bambu Studio 02.09.01.70 motion planner reference
# https://github.com/bambulab/BambuStudio/blob/v02.09.01.70/src/libslic3r/GCode/GCodeProcessor.cpp
# Upstream credits: https://github.com/bambulab/BambuStudio/tree/v02.09.01.70#license

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
from array import array
from collections import Counter, deque
from functools import partial
from pathlib import Path
from typing import NamedTuple

try:
    import cython
except ImportError:
    from types import SimpleNamespace
    cython = SimpleNamespace(compiled=False, double=float, locals=lambda **types: lambda fn: fn)

if cython.compiled:
    from cython.cimports.libc.math import isfinite as finite_time, sqrt as sqrt_motion
else:
    finite_time = math.isfinite
    sqrt_motion = math.sqrt

from .runtime import timed

QUEUE = 64
REFRESH = 4 * QUEUE
MIN_PREV_FEED = 1e-4
ARC_CHORD_MM = 0.005
REVISIT_COMPARISON_LIMIT = 10_000_000

EXTRUDE, TRAVEL, WIPE, RETRACT, UNRETRACT, TOOLCHANGE = range(6)

ROLE_ALIASES = {"Floating vertical shell": "Internal solid infill", "Internal Bridge": "Bridge"}
KNOWN_ROLES = {"Inner wall", "Outer wall", "Overhang wall", "Sparse infill", "Internal solid infill",
               "Top surface", "Bottom surface", "Ironing", "Support ironing", "Bridge", "Gap infill",
               "Skirt", "Brim", "Support", "Support interface", "Support transition", "Prime tower",
               "Custom", "Multiple", "Flush"}


PART_ROLES = {"Inner wall", "Outer wall", "Overhang wall", "Sparse infill", "Internal solid infill",
              "Top surface", "Bottom surface", "Ironing", "Bridge", "Gap infill"}


class RevisitSampleLimit(ValueError):
    """The requested thermal analysis exceeds the sample budget."""


class WallMove(NamedTuple):
    layer: int
    feed: float
    axis_limit: float
    flow_limit: float
    cooling_s: float


class PathMove(NamedTuple):
    line: int
    command: str
    start: tuple
    end: tuple
    feed: float
    layer: int
    feature: str
    width: float
    height: float
    tool: int
    temperature: float | None
    fan: float | None
    relative_e: bool
    writable: bool
    first_segment: int
    center: tuple | None
    axis_limits: tuple
    known_e: bool
    known_xy: bool
    z_bounds: tuple
    accelerations: tuple = ()
    route_known: bool = False


class WallTrace:
    """Replay times and moves keyed by G-code line number."""

    def __init__(self):
        self.moves: dict[int, WallMove] = {}
        self.end_times: dict[int, float] = {}
        self.entry_speeds = array("d")


class _Block:
    __slots__ = ("dist", "accel", "cruise", "entry", "max_entry", "safe",
                 "acc_until", "dec_after", "cr", "role", "layer", "mtype", "prepare", "seg", "nseg", "tool", "volume_per_mm", "flow_cap", "command", "flow_bound", "line", "routing")

    def __init__(self):
        self.routing = None
        self.dist = self.accel = self.cruise = self.entry = self.max_entry = self.safe = 0.0
        self.acc_until = self.dec_after = self.cr = 0.0
        self.prepare = False
        self.role = 0
        self.line = -1
        self.layer = 1
        self.mtype = TOOLCHANGE
        self.seg = -1
        self.nseg = 1
        self.tool = 0
        self.volume_per_mm = self.flow_cap = self.command = self.flow_bound = 0.0


def _trapezoid(b: _Block, entry: float, exit_: float) -> None:
    a = b.accel
    cruise = b.cruise
    d = b.dist
    if a != 0:
        acc_d = (cruise * cruise - entry * entry) / (2 * a)
        dec_d = (exit_ * exit_ - cruise * cruise) / (-2 * a)
    else:
        acc_d = dec_d = 0.0
    acc_d = acc_d if acc_d > 0 else 0.0
    dec_d = dec_d if dec_d > 0 else 0.0
    cruise_d = d - acc_d - dec_d
    cr = cruise
    if cruise_d < 0:
        acc_d = (2 * a * d - entry * entry + exit_ * exit_) / (4 * a) if a != 0 else 0.0
        acc_d = 0.0 if acc_d < 0 else (d if acc_d > d else acc_d)
        cruise_d = 0.0
        v2 = entry * entry + 2 * a * acc_d
        cr = sqrt_motion(v2) if v2 > 0 else 0.0
    b.acc_until = acc_d
    b.dec_after = acc_d + cruise_d
    b.cr = cr


def _block_time(b: _Block) -> float:
    a = b.accel
    entry = b.entry
    cr = b.cr
    if a != 0:
        v2 = entry * entry + 2 * a * b.acc_until
        t_acc = ((sqrt_motion(v2) if v2 > 0 else 0.0) - entry) / a
        v2 = cr * cr - 2 * a * (b.dist - b.dec_after)
        t_dec = ((sqrt_motion(v2) if v2 > 0 else 0.0) - cr) / -a
    else:
        t_acc = t_dec = 0.0
    t_cruise = (b.dec_after - b.acc_until) / cr if cr != 0 else 0.0
    return t_acc + t_cruise + t_dec


def _time_above(b: _Block, speed: float, duration: float) -> float:
    if b.cr < speed:
        return 0.0
    if b.accel <= 0:
        return duration
    exit_speed = math.sqrt(max(0.0, b.cr**2 - 2 * b.accel * (b.dist - b.dec_after)))
    ramps = (max(0.0, b.cr - max(b.entry, speed))
             + max(0.0, b.cr - max(exit_speed, speed))) / b.accel
    return min(duration, ramps + (b.dec_after - b.acc_until) / b.cr)


def road_z(a, i):
    if hasattr(a, "z0"):
        return a.z0[i], a.z1[i]
    z = a.layers[a.layer[i]]["z"]
    return z, z


class MachineLimitError(ValueError):
    """A measured recipe violates a physical machine limit."""


def build_road_metrics(a, build, part, xy_limits, z_limit, nominal):
    """Measure deposited roads and enforce the physical axis limits in deposition order."""
    x_limit, y_limit = xy_limits
    xmin = ymin = zmin = math.inf
    xmax = ymax = zmax = -math.inf
    above = peak = 0.
    volumes, lengths, widths, effective_widths = Counter(), Counter(), Counter(), Counter()
    for i, feat in enumerate(a.feat):
        role = a.features[feat]
        if role not in build:
            continue
        start_z, end_z = road_z(a, i)
        x, y, u, v, volume = a.x0[i], a.y0[i], a.x1[i], a.y1[i], a.volume[i]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(u) and math.isfinite(v)
                and math.isfinite(start_z) and math.isfinite(end_z) and math.isfinite(volume) and volume > 0):
            raise ValueError("invalid build extrusion")
        xmin, xmax = min(xmin, x, u), max(xmax, x, u)
        ymin, ymax = min(ymin, y, v), max(ymax, y, v)
        zmin, zmax = min(zmin, start_z, end_z), max(zmax, start_z, end_z)
        dx, dy, dz = u - x, v - y, end_z - start_z
        length = math.hypot(dx, dy)
        distance = math.hypot(length, dz)
        if distance:
            speed = a.speed[i]
            if ((x_limit > 0 and abs(dx) * speed > x_limit * distance * 1.001)
                    or (y_limit > 0 and abs(dy) * speed > y_limit * distance * 1.001)
                    or (z_limit > 0 and abs(dz) * speed > z_limit * distance * 1.001)):
                raise MachineLimitError("commanded deposition exceeds the physical axis speed")
        flow = a.flow[i]
        peak = max(peak, flow)
        if nominal > 0 and flow > nominal:
            above += a.time[i]
        if role not in part:
            continue
        volumes[role] += volume
        lengths[role] += length
        if role == "Inner wall" and a.layer[i] > 1:
            widths[round(a.width[i], 3)] += volume
            if length > 0 and a.height[i] > 0:
                effective_widths[round(extrusion_width(a, i), 2)] += volume
    return volumes, lengths, widths, effective_widths, [xmin, xmax, ymin, ymax, zmin, zmax], above, peak


def bead_width(volume, xy_length, dz, height, free_strand=False):
    if free_strand:
        return math.sqrt(4 * volume / (math.pi * math.hypot(xy_length, dz)))
    # Layer height is the vertical gap. Its swept volume uses projected XY length.
    return volume / (xy_length * height) + height * (1 - math.pi / 4)


def extrusion_width(a, i):
    length = a.path_length_xy[i]
    height, volume = a.height[i], a.volume[i]
    if not (math.isfinite(length) and length > 0 and math.isfinite(height) and height > 0
            and math.isfinite(volume) and volume > 0):
        raise ValueError(
            f"layer {a.layer[i]} road {i}: missing footprint evidence (path length, local height or commanded volume)"
        )
    free = i in getattr(a, "free_strands", ())
    dz = a.z1[i] - a.z0[i] if free else 0
    return bead_width(volume, length, dz, height, free)


def _thermal_revisits(deposit_start_s, layer_ids, layers, x0, y0, x1, y1, time, window_s, radius_mm):
    cells = {}
    hotspots = {}
    hits = samples = comparisons = 0
    deposition_mm = 0.0
    for i, start in enumerate(deposit_start_s):
        if start < 0:
            continue
        layer = layer_ids[i]
        z = layers[layer]["z"]
        dx, dy = x1[i] - x0[i], y1[i] - y0[i]
        length = math.hypot(dx, dy)
        n = max(1, math.ceil(length / radius_mm))
        for j in range(n):
            fraction = (j + 0.5) / n
            x, y = x0[i] + dx * fraction, y0[i] + dy * fraction
            at = start + time[i] * fraction
            along = deposition_mm + length * fraction
            cx, cy = math.floor(x / radius_mm), math.floor(y / radius_mm)
            best = window_s
            for ax in range(cx - 1, cx + 2):
                for ay in range(cy - 1, cy + 2):
                    recent = cells.get((ax, ay))
                    if recent is None:
                        continue
                    while recent and at - recent[0][3] >= window_s:
                        recent.popleft()
                    for px, py, pz, then, prior_layer, path_mm in reversed(recent):
                        comparisons += 1
                        if comparisons > REVISIT_COMPARISON_LIMIT:
                            raise RevisitSampleLimit(
                                f"revisit search exceeds the {REVISIT_COMPARISON_LIMIT:,}-comparison work limit"
                            )
                        dt = at - then
                        if dt >= best:
                            break
                        adjacent_path = prior_layer == layer and along - path_mm < 2 * radius_mm
                        if (dt > 0 and not adjacent_path and abs(z - pz) <= radius_mm
                                and math.hypot(x - px, y - py) <= radius_mm):
                            best = dt
                            break
            if best < window_s:
                hits += 1
                key = (layer, cx, cy)
                count, shortest = hotspots.get(key, (0, best))
                hotspots[key] = count + 1, min(best, shortest)
            cell = (cx, cy)
            if cell not in cells:
                cells[cell] = deque()
            cells[cell].append((x, y, z, at, layer, along))
            samples += 1
        deposition_mm += length
    ranked = sorted(hotspots.items(), key=lambda row: (-row[1][0], row[1][1], row[0]))[:20]
    return {
        "tier": "TOOLPATH_TIMING_PROXY", "physically_validated": False, "window_s": window_s,
        "radius_mm": radius_mm, "samples": samples, "short_revisits": hits,
        "hotspots": [{"layer": layer, "x_mm": round((x + .5) * radius_mm, 3),
                      "y_mm": round((y + .5) * radius_mm, 3), "z_mm": layers[layer]["z"],
                      "revisits": count, "min_interval_s": round(interval, 4)}
                     for (layer, x, y), (count, interval) in ranked],
    }


class Analysis:
    """Result of analyze(): toolpath segments, per-layer data and time totals."""

    def __init__(self, track_deposition: bool = False):
        self.config: dict[str, str] = {}
        self.header: dict[str, float | str] = {}
        self.features: list[str] = []
        self.roles: list[str] = []
        self.object_spans: list[tuple[int, int, str]] = []
        self.object_layers: dict[str, dict[int, float]] = {}
        self.layers: list[dict] = [{"z": 0.0, "h": 0.0}]
        self.x0, self.y0, self.x1, self.y1 = array("f"), array("f"), array("f"), array("f")
        self.z0, self.z1 = array("f"), array("f")
        self.path_length_xy = array("f")
        self.width, self.height = array("f"), array("f")
        self.speed, self.flow, self.time, self.volume = array("f"), array("f"), array("f"), array("f")
        self.free_strands = set()
        self.uncertain_extrusion_features: set[int] = set()
        self.deposit_start_s = array("d") if track_deposition else None
        self.feat = array("B")
        self.layer = array("H")
        self.tx0, self.ty0, self.tx1, self.ty1 = array("f"), array("f"), array("f"), array("f")
        self.ttime = array("f")
        self.tlayer = array("H")
        self.travel_arc_digest = b""
        self.seam_x, self.seam_y = array("f"), array("f")
        self.seam_layer = array("H")
        self.total_s = 0.0
        self.bambu_total_s = 0.0
        self.bambu_roles_time: dict[int, float] = {}
        self.bambu_moves_time: dict[int, float] = {}
        self.prepare_s = 0.0
        self.wall_beads = {"paths": 0, "length_mm": 0., "volume_mm3": 0., "width_length_mm": {},
                           "peak_flow_mm3_s": 0., "over_cap_s": 0., "known": True, "axis_limits_ok": True}
        self.near_cap_s = self.part_extrusion_s = 0.0
        self.feature_motion: dict[str, dict[str, float]] = {}
        self.part_layer_s: dict[tuple[int, str], float] = {}
        self.roles_time: dict[int, float] = {}
        self.moves_time: dict[int, float] = {}
        self.layer_time: dict[int, float] = {}
        self.layer_role_time: dict[tuple[int, int], float] = {}
        self.commanded_flow_by_feature_tool = {}
        self.replay_flow_by_feature_tool = {}
        self.uncertain_replay_flow = {}
        self.extrusion_mm_by_feature_tool: dict[tuple[int, int], float] = {}
        self.extruded_mm = 0.0

    def _id(self, table: list[str], name: str) -> int:
        try:
            return table.index(name)
        except ValueError:
            table.append(name)
            return len(table) - 1

    def time_by_feature(self, bambu: bool = False) -> dict[str, float]:
        roles, moves = (self.bambu_roles_time, self.bambu_moves_time) if bambu else (self.roles_time, self.moves_time)
        out = {self.roles[r]: t for r, t in roles.items()}
        out["Travel"] = moves.get(TRAVEL, 0.0)
        return out

    def bottlenecks(self, cooling_floor: float) -> dict[str, dict[str, float]]:
        """Seconds per feature and the subset printed on layers near the cooling floor."""
        out = {role: {**row, "short_layer_exposure_s": 0.0} for role, row in self.feature_motion.items()}
        if cooling_floor > 0:
            for (layer, role), seconds in self.part_layer_s.items():
                if layer > 0 and self.layer_time.get(layer, 0) <= 1.05 * cooling_floor:
                    out[role]["short_layer_exposure_s"] += seconds
        return out

    def extrusion_volume(self, feature_prefix: str, *, mass: bool = False) -> float | None:
        """Net deposited volume in mm³, or grams using the active tool's density."""
        total = 0.0
        for (feature, tool), length in self.extrusion_mm_by_feature_tool.items():
            if not self.features[feature].startswith(feature_prefix) or length <= 0:
                continue
            diameter = _tool_setting(self.config, "filament_diameter", tool, 1.75)
            density = _tool_setting(self.config, "filament_density", tool, 0) if mass else 1
            if diameter <= 0 or density <= 0:
                return None
            volume = length * math.pi * (diameter / 2) ** 2
            total += volume * density / 1000 if mass else volume
        return total

    def extrusion_grams(self, feature_prefix: str) -> float | None:
        return self.extrusion_volume(feature_prefix, mass=True)

    def thermal_revisits(self, window_s: float = 1.0, radius_mm: float = 0.8) -> dict:
        """Flag short revisits to deposited material using motion-model timestamps."""
        return self.prepare_thermal_revisits(window_s, radius_mm)()

    def prepare_thermal_revisits(self, window_s: float = 1.0, radius_mm: float = 0.8):
        if self.deposit_start_s is None:
            raise ValueError("deposition tracking is required")
        if not all(math.isfinite(v) and v > 0 for v in (window_s, radius_mm)):
            raise ValueError("revisit window and radius must be positive and finite")
        sample_limit = 1_000_000
        projected = 0
        for i, start in enumerate(self.deposit_start_s):
            if start < 0:
                continue
            length = math.hypot(self.x1[i] - self.x0[i], self.y1[i] - self.y0[i])
            ratio = length / radius_mm
            if (not math.isfinite(ratio) or ratio > sample_limit - projected
                    or not all(math.isfinite(v / radius_mm)
                               for v in (self.x0[i], self.x1[i], self.y0[i], self.y1[i]))):
                raise RevisitSampleLimit(f"revisit resolution exceeds the {sample_limit:,}-sample work limit")
            projected += max(1, math.ceil(ratio))
            if projected > sample_limit:
                raise RevisitSampleLimit(f"revisit resolution exceeds the {sample_limit:,}-sample work limit")
        return partial(_thermal_revisits, self.deposit_start_s, self.layer, self.layers,
                       self.x0, self.y0, self.x1, self.y1, self.time, window_s, radius_mm)

    def layer_heights(self) -> list[float]:
        skip = {i for i, name in enumerate(self.features) if name in ("Bridge", "Ironing", "Support ironing")}
        votes: list[dict[float, float]] = [{} for _ in self.layers]
        for i, layer in enumerate(self.layer):
            if self.feat[i] in skip:
                continue
            h = round(self.height[i], 4)
            v = votes[layer]
            v[h] = v.get(h, 0.0) + math.hypot(self.x1[i] - self.x0[i], self.y1[i] - self.y0[i])
        out = []
        for k, layer in enumerate(self.layers):
            if votes[k]:
                out.append(max(votes[k].items(), key=lambda kv: kv[1])[0])
            else:
                prev_z = self.layers[k - 1]["z"] if k > 0 else 0.0
                out.append(round(layer["z"] - prev_z, 4) if k else round(layer["z"], 4))
        return out


def _f32(x: float) -> float:
    if not finite_time(x):
        raise ReplayError("non-finite motion timing")
    if cython.compiled and abs(x) <= 3.4028234663852886e38:
        return cython.cast(cython.float, x)
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError as exc:
        raise ReplayError("motion timing exceeds the float32 range") from exc


def _first(cfg: dict, key: str, default: float = 0.0) -> float:
    """Read the first tool value from a Studio scalar, comma-separated value, or list."""
    v = cfg.get(key)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        v = v[0] if v else default
    try:
        return float(str(v).split(",")[0].strip().rstrip("%"))
    except ValueError:
        return default


def _slow_down_layer_time(config: dict) -> float:
    return _first(config, "slow_down_layer_time", 0.0) if _first(config, "slow_down_for_layer_cooling", 1) else 0.0


def envelope(cfg, machine, calibrated):
    def limit(k):
        return _first(machine, k)

    speed = min(limit("machine_max_speed_x"), limit("machine_max_speed_y"))
    accel = min(limit("machine_max_acceleration_" + a) for a in ("x", "y", "extruding"))
    model = cfg.get("printer_model")
    mini = model == "Bambu Lab A1 mini"
    p1s = model == "Bambu Lab P1S"
    if mini:
        speed, accel = min(speed, 500), min(accel, 10000)
    filament = _first(cfg, "filament_diameter")
    feed = limit("machine_max_speed_e") * math.pi * (filament / 2) ** 2
    nominal = _first(cfg, "filament_max_volumetric_speed")
    # 28 on the A1 mini is a published ABS test point, never a measured PLA limit.
    trial_flow = min(feed, max(nominal * 1.35, calibrated))
    high = _first(cfg, "nozzle_temperature_range_high")
    thermal_limit = 300 if mini else _first(machine, "max_nozzle_temperature")
    if p1s:
        if machine.get("printer_model") != model:
            raise ValueError(f"{model}: hotend limit requires a matching installed printer preset")
        if "max_nozzle_temperature" not in machine:
            # Bambu Lab P1S Quick Start Guide, toolhead specifications.
            thermal_limit = 300
    for name, value in (
        ("physical motion speed", speed),
        ("physical motion acceleration", accel),
        ("filament diameter", filament),
        ("filament-drive limit", feed),
        ("hotend limit (max_nozzle_temperature)", thermal_limit),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{model or 'unknown printer'}: missing or invalid {name}")
    if p1s:
        thermal_limit = min(thermal_limit, 300)
    def mode_limit(*keys):
        limits = [value for k in keys if math.isfinite(value := limit(k)) and value > 0]
        return min(limits, default=0)

    travel_acceleration = mode_limit("machine_max_acceleration_x", "machine_max_acceleration_y",
                                     "machine_max_acceleration_travel")
    if mini:
        travel_acceleration = min(travel_acceleration, 10000)
    retract_acceleration = mode_limit("machine_max_acceleration_e", "machine_max_acceleration_retracting")
    return dict(
        speed=speed,
        axis_speeds=[
            min(500 if mini else math.inf, limit(k))
            for k in ("machine_max_speed_x", "machine_max_speed_y")
        ],
        axis_speed_z=limit("machine_max_speed_z"),
        head_radius_mm=limit("extruder_clearance_max_radius"),
        carriage_height_mm=limit("extruder_clearance_height_to_rod"),
        hardware_temp_high=thermal_limit,
        acceleration=accel,
        travel_acceleration=travel_acceleration,
        retract_acceleration=retract_acceleration,
        feed_ceiling_mm3_s=feed,
        machine_bed={
            k: machine[k]
            for k in ("printable_area", "bed_exclude_area")
            if k in machine
        },
        build_height=min(
            _first(cfg, "printable_height"),
            _first(machine, "printable_height", math.inf),
        ),
        nominal_flow=nominal,
        experimental_flow=trial_flow,
        calibrated_flow=calibrated,
        temp_high=min(high, thermal_limit),
        temp_low=_first(cfg, "nozzle_temperature_range_low"),
        min_layer=max(
            _first(cfg, "min_layer_height"), _first(machine, "min_layer_height")
        ),
        max_layer=min(
            _first(cfg, "max_layer_height"), _first(machine, "max_layer_height")
        ),
    )


def _tool_setting(cfg: dict, key: str, tool: int, default: float) -> float:
    raw = cfg.get(key, "")
    values = raw.split(",") if isinstance(raw, str) else raw
    if not isinstance(values, (list, tuple)):
        values = [values]
    if len(values) == 1 or tool < 0:
        tool = 0
    try:
        value = float(values[tool])
    except (IndexError, ValueError, TypeError):
        return default
    return value if math.isfinite(value) else default


def validate_commands(path, env):
    printing = False
    with open_text(path) as stream:
        for line_number, line in enumerate(stream):
            line = line.lstrip()
            if line.startswith(";"):
                marker = line[1:].strip()
                if marker == "CHANGE_LAYER":
                    printing = True
                elif marker == "MACHINE_END_GCODE_START":
                    printing = False
                continue
            if not line.startswith(("M104", "M109", "M204")):
                continue
            words = line.partition(";")[0].split()
            if not words or words[0] not in ("M104", "M109", "M204"):
                continue
            command, *words = words
            if command == "M204":
                values = _m204_values(words, line_number)
                if printing:
                    ceilings = {"S": env["acceleration"], "P": env["acceleration"]}
                    if "S" in values:
                        ceilings["T"] = env.get("retract_acceleration", 0)
                    else:
                        ceilings["T"] = env.get("travel_acceleration", 0)
                        ceilings["R"] = env.get("retract_acceleration", 0)
                    for field, limit in ceilings.items():
                        if field not in values:
                            continue
                        if limit <= 0 or not math.isfinite(limit):
                            raise MachineLimitError(f"M204 {field} has no resolved acceleration ceiling")
                        if values[field] > limit + 1e-6:
                            raise MachineLimitError(
                                f"M204 {field}{values[field]:g} exceeds the machine envelope ({limit:g})"
                            )
                continue
            else:
                limit = env["hardware_temp_high"]
                fields = "SR"
            if limit > 0:
                for word in words:
                    if word[0] in fields:
                        target = float(word[1:])
                        if (
                            not math.isfinite(target)
                            or target < 0
                            or target > limit + 1e-6
                        ):
                            raise MachineLimitError(
                                f"{command} {word} exceeds the machine envelope ({limit:g})"
                            )


def deposition_digest(gcode) -> str:
    """Fingerprint deposited geometry and volume without feedrate or timing."""
    digest = hashlib.sha256()
    for field in ("x0", "y0", "z0", "x1", "y1", "z1", "volume", "height", "path_length_xy", "feat", "layer"):
        digest.update(memoryview(getattr(gcode, field)))
    digest.update(json.dumps([gcode.features, gcode.layers, sorted(gcode.free_strands)]).encode())
    return digest.hexdigest()


def open_text(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _norm3(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 0 else (0.0, 0.0, 0.0)


class ReplayError(ValueError):
    """A command could not be represented by the motion replay."""


def _motion_number(word, line_number):
    try:
        value = float(word[1:])
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ReplayError(f"invalid motion operand {word!r} at G-code line {line_number + 1}")
    return value


def _motion_feedrate(word, line_number):
    try:
        speed = float(word[1:]) / 60.0
    except ValueError:
        speed = 0.0
    if not (0 < speed < math.inf):
        raise ReplayError(f"invalid motion feed rate {word!r} at G-code line {line_number + 1}")
    return speed


def _m204_values(words, line_number):
    values = {}
    for word in words:
        if word[0] in "SPRT":
            try:
                value = _motion_number(word, line_number)
            except ReplayError as exc:
                raise ReplayError(f"invalid M204 {word[0]} acceleration at G-code line {line_number + 1}") from exc
            if value < 0:
                raise ReplayError(f"negative M204 {word[0]} acceleration at G-code line {line_number + 1}")
            values[word[0]] = value
    return values


def _lookahead(blocks, committed_entry, partial):
    if not blocks:
        return 0
    last = blocks[-1]
    # Plan for a stop in the uncommitted tail until its successor is known.
    tail = 0.0 if partial else last.safe
    next_speed = tail
    settled = 0 if partial else len(blocks)
    for i in range(len(blocks) - 1, -1, -1):
        block = blocks[i]
        block.entry = block.max_entry
        if block.accel > 0:
            reachable = math.sqrt(next_speed * next_speed + 2 * block.accel * block.dist)
            if reachable < block.entry:
                block.entry = reachable
            elif not settled:
                # This junction cap breaks the dependency on the provisional stop.
                settled = i
        elif not settled:
            settled = i
        next_speed = block.entry
    if committed_entry >= 0:
        blocks[0].entry = committed_entry
    for i in range(len(blocks) - 1):
        block, following = blocks[i], blocks[i + 1]
        if block.accel > 0:
            reachable = math.sqrt(block.entry * block.entry + 2 * block.accel * block.dist)
            following.entry = min(following.entry, reachable)
        _trapezoid(block, block.entry, following.entry)
    if last.accel > 0:
        reachable = math.sqrt(last.entry * last.entry + 2 * last.accel * last.dist)
        tail = min(tail, reachable)
    _trapezoid(last, last.entry, tail)
    return settled


def _junction(enter, cruise, safe, previous, previous_feed, previous_safe, jerk) -> float:
    vmax = safe
    if previous_feed > MIN_PREV_FEED:
        vmax = previous_feed if previous_feed < cruise else cruise
        eu = _norm3(previous)
        nu = _norm3(enter)
        limited = False
        kmin = 10000.0
        for i in range(3):
            jv = abs(nu[i] - eu[i])
            if jv > 0:
                limited = True
                k = jerk[i] / jv
                if k < kmin:
                    kmin = k
        if limited:
            vmax = kmin
        thr = vmax * 0.99
        if previous_safe > thr and safe > thr:
            vmax = safe
        vmax = min(vmax, previous_feed)
    return min(vmax, cruise)


def _axis_limits(feed, x, y, z, e, max_v, jerk, safe, linear):
    speeds = (x, y, z, e)
    factor = 1.0
    for i in range(4):
        speed = abs(speeds[i])
        limit = max_v[i]
        if speed and limit:
            factor = min(factor, limit / speed)
    cruise = feed * factor
    if linear:
        safe = cruise
    for i in range(4):
        if abs(speeds[i] * factor) > jerk[i] and jerk[i] < safe:
            safe = jerk[i]
    return cruise, min(safe, cruise)


def _append_arc(res, nseg, px, py, ex, ey, sz, dz, cx, cy, a0, turn, radius,
                segment_length, width, height, vol, feedrate, flow, feat, layer):
    for k in range(1, nseg + 1):
        if k == nseg:
            qx, qy = ex, ey
        else:
            ang = a0 + turn * k
            qx, qy = cx + radius * math.cos(ang), cy + radius * math.sin(ang)
        res.z0.append(sz + dz * (k - 1) / nseg); res.z1.append(sz + dz * k / nseg)
        res.path_length_xy.append(segment_length)
        res.x0.append(px); res.y0.append(py); res.x1.append(qx); res.y1.append(qy)
        res.width.append(width); res.height.append(height)
        res.volume.append(vol)
        res.speed.append(feedrate)
        res.flow.append(flow)
        res.time.append(0.0)
        if res.deposit_start_s is not None:
            res.deposit_start_s.append(-1.0)
        res.feat.append(feat)
        res.layer.append(layer)
        px, py = qx, qy


def _arc_offsets(dx, dy, ci, cj, radius_word, turns, ccw, error):
    if radius_word is not None:
        chord = math.hypot(dx, dy)
        radius = abs(radius_word)
        if (ci is not None or cj is not None or turns is not None
                or not math.isfinite(radius) or not 0 < chord <= 2 * radius + 1e-9):
            raise ReplayError(error)
        offset = math.sqrt(max(0., (radius - chord / 2) * (radius + chord / 2)))
        if ccw != (radius_word > 0):
            offset = -offset
        ci, cj = dx / 2 - dy / chord * offset, dy / 2 + dx / chord * offset
    if not 0 < math.hypot(ci or 0., cj or 0.) < math.inf:
        raise ReplayError(error)
    # Native I/J and endpoints are rounded independently to microns.
    if abs(math.hypot(ci or 0., cj or 0.) -
           math.hypot(dx-(ci or 0.), dy-(cj or 0.))) > .01:
        raise ReplayError(f"{error}: endpoint is off the commanded circle")
    if turns is not None and (dx != 0 or dy != 0 or turns != 1):
        raise ReplayError(error)
    return ci or 0.0, cj or 0.0


class _ReplayConfig(NamedTuple):
    axis_speeds: tuple
    axis_accelerations: tuple
    axis_jerk: tuple
    minimum_rates: tuple
    acceleration_limits: tuple
    initial_accelerations: tuple
    filament_area: float
    tool_cap: float
    load_time: float
    unload_time: float
    prepare_comp: float


def _decode_replay_config(cfg, filament):
    max_accel = _first(cfg, "machine_max_acceleration_extruding")
    max_travel = _first(cfg, "machine_max_acceleration_travel")
    max_retract = _first(cfg, "machine_max_acceleration_retracting")
    diameter = _tool_setting(cfg, "filament_diameter", filament, 1.75)
    return _ReplayConfig(
        axis_speeds=tuple(_first(cfg, f"machine_max_speed_{ax}") for ax in "xyze"),
        axis_accelerations=tuple(_first(cfg, f"machine_max_acceleration_{ax}") for ax in "xyze"),
        axis_jerk=tuple(_first(cfg, f"machine_max_jerk_{ax}") for ax in "xyze"),
        minimum_rates=(_first(cfg, "machine_min_extruding_rate"), _first(cfg, "machine_min_travel_rate")),
        acceleration_limits=(max_accel, max_travel, max_retract),
        initial_accelerations=(max_accel if max_accel > 0 else 1500.0,
                               max_travel if max_travel > 0 else 1250.0,
                               max_retract if max_retract > 0 else 1500.0),
        filament_area=math.pi * (diameter / 2) ** 2,
        tool_cap=_tool_setting(cfg, "filament_max_volumetric_speed", filament, 21.0),
        load_time=_first(cfg, "machine_load_filament_time"),
        unload_time=_first(cfg, "machine_unload_filament_time"),
        prepare_comp=_first(cfg, "machine_prepare_compensation_time"),
    )


@timed("gcode_replay_s")
def analyze(
    path: str | Path,
    *,
    track_deposition: bool = False,
    wall_trace: WallTrace | None = None,
    path_trace: list[PathMove] | None = None,
    native_uncertainty: set[int] | None = None,
    routing=None,
    measure_roads: bool = False,
) -> Analysis:
    object_id = None
    command_events = []
    wait_end_times = {}
    if path_trace is not None and wall_trace is None:
        wall_trace = WallTrace()
    res = Analysis(track_deposition)
    cfg = res.config
    undefined = res._id(res.roles, "Undefined")
    custom_role = res._id(res.roles, "Custom")
    flush_role = res._id(res.roles, "Flush")

    max_v = [0.0] * 4
    profile_speed = [0.0] * 4
    max_a = [0.0] * 4
    jerk = [0.0] * 4
    min_extruding = min_travel = max_possible_min_extruding = 0.0
    max_accel = max_travel = max_retract = 0.0
    accel = travel_accel = retract_accel = 0.0
    fil_area = math.pi * (1.75 / 2) ** 2
    load_time = unload_time = prepare_comp = 0.0
    tool_cap = 21.0
    trace_limits = tuple(max_v)
    trace_accels = (accel, travel_accel, retract_accel)

    def load_config():
        nonlocal min_extruding, min_travel, max_possible_min_extruding, max_accel, max_travel, max_retract
        nonlocal accel, travel_accel, retract_accel, fil_area, load_time, unload_time, prepare_comp
        nonlocal tool_cap, trace_limits, trace_accels
        # Orca imports Bambu's clearance radius under this name.
        if "extruder_clearance_radius" in cfg:
            cfg.setdefault("extruder_clearance_max_radius", cfg["extruder_clearance_radius"])
        limits = _decode_replay_config(cfg, filament)
        max_v[:] = profile_speed[:] = limits.axis_speeds
        max_a[:] = limits.axis_accelerations
        jerk[:] = limits.axis_jerk
        min_extruding, min_travel = limits.minimum_rates
        max_possible_min_extruding = min_extruding
        max_accel, max_travel, max_retract = limits.acceleration_limits
        accel, travel_accel, retract_accel = limits.initial_accelerations
        trace_limits, trace_accels = limits.axis_speeds, limits.initial_accelerations
        fil_area, tool_cap = limits.filament_area, limits.tool_cap
        load_time, unload_time, prepare_comp = limits.load_time, limits.unload_time, limits.prepare_comp

    sx = sy = sz = se = 0.0
    modal_feedrate = max_possible_feedrate = 0.0
    travel_arcs = None
    speed_factor = 1.0
    flow_factor = 1.0
    arc_plane = "G17"
    absolute_arc_center = False
    rel_xyz = False
    rel_e = False
    feat = res._id(res.features, "Undefined")
    role = undefined
    prepare = False
    wiping = False
    layer_id = 0
    g1_line_id = 0
    measure_g29 = False
    filament = -1
    prev_role, prev_feat = undefined, feat
    width = height = slab_height = 0.0
    wall_modes = {"units": True, "feed": True, "flow": True, "per_minute": True, "linear_e": True}
    wall_feature_layer = -1
    conditional_depth = 0
    config_done = False
    seam_pending = True
    free_strand = False
    temperature = fan = None
    coordinate_frame_known = True
    ambiguous = set()
    wall_state = {"X", "Y", "Z", "xyz", "emode", "tool", "F", "feed", "flow", "units", "linear_e",
                  "limitX", "limitY", "limitZ", "limitE"}
    motion_limits = {"accel", "travel_accel", "retract_accel", "min_extruding", "min_travel"}
    motion_limits.update(prefix + axis for prefix in ("limit", "accel", "jerk") for axis in "XYZE")
    conditional_states = []
    z_offsets = (0.,0.)
    outer_wall = res._id(res.features, "Outer wall")

    c_safe = 0.0
    p_feed = p_safe = 0.0
    p_exit = (0.0, 0.0, 0.0)

    blocks: list[_Block] = []
    optional_reach_sq = None
    previous_motion_known = False
    committed_entry = -1.0
    refresh_at = REFRESH
    pending: list[list] = []
    roles_time = res.roles_time
    moves_time = res.moves_time
    layer_time = res.layer_time
    layer_role_time = res.layer_role_time
    seg_time = res.time
    tr_time = res.ttime

    previous_road = None
    road_lengths = {"Sparse infill": [], "Inner wall": []}

    @cython.locals(b=_Block, t=cython.double, t32=cython.double, move_t=cython.double,
                   threshold=cython.double, elapsed=cython.double)
    def calculate_time(keep: int, additional: float = 0.0, target: int | None = None,
                       optional_drain: bool = False) -> None:
        nonlocal pending, previous_road, committed_entry, refresh_at
        if keep and len(blocks) < 2:
            if additional > 0:
                pending.append([target, additional])
            return
        buf = pending + ([[target, additional]] if additional > 0 else [])
        merged: list[list] = []
        for item in buf:
            if merged and merged[-1][0] == item[0]:
                merged[-1][1] += item[1]
            else:
                merged.append(list(item))
        settled = _lookahead(blocks, committed_entry, bool(keep))
        m = min(len(blocks) - keep, settled)
        idx = 0
        for i in range(m):
            b = blocks[i]
            t = _block_time(b)
            move_t = t
            if b.volume_per_mm > 0:
                if res.deposit_start_s is not None and b.seg >= 0:
                    for offset in range(b.nseg):
                        res.deposit_start_s[b.seg + offset] = res.total_s + move_t * offset / b.nseg
                role_name = res.roles[b.role]
                stats = res.feature_motion.get(role_name)
                if stats is None:
                    stats = res.feature_motion[role_name] = dict.fromkeys(
                        ("extrusion_s", "cruise_s", "near_cap_s", "commanded_near_cap_s", "acceleration_s", "speed_limit_s"), 0.0)
                stats["extrusion_s"] += move_t
                if b.cr > 0:
                    stats["cruise_s"] += (b.dec_after - b.acc_until) / b.cr
                res.part_extrusion_s += move_t
                layer_key = (b.layer, role_name)
                res.part_layer_s[layer_key] = res.part_layer_s.get(layer_key, 0.0) + move_t
                if b.cruise > 0:
                    stats["acceleration_s"] += max(0.0, move_t - b.dist / b.cruise)
                if b.command > 0 and b.cruise > 0:
                    stats["speed_limit_s"] += max(0.0, b.dist / b.cruise - b.dist / b.command)
                if measure_roads:
                    stats["peak_actual_flow_mm3_s"] = max(stats.get("peak_actual_flow_mm3_s", 0),
                                                          b.cr * b.volume_per_mm)
                    if role_name in road_lengths:
                        stats["max_bead_height_mm"] = max(stats.get("max_bead_height_mm", 0),
                                                          res.height[b.seg])
                        lengths = road_lengths[role_name]
                        first, last = b.seg, b.seg + b.nseg - 1
                        continuous = (previous_road is not None and previous_road[0] == b.role
                                      and previous_road[1] == b.layer and previous_road[2] == first - 1
                                      and math.hypot(res.x1[first - 1] - res.x0[first],
                                                     res.y1[first - 1] - res.y0[first]) <= .001)
                        if continuous:
                            old = first - 1
                            x, y = res.x1[old] - res.x0[old], res.y1[old] - res.y0[old]
                            u, v = res.x1[first] - res.x0[first], res.y1[first] - res.y0[first]
                            straight = x * u + y * v >= .966 * math.hypot(x, y) * math.hypot(u, v)
                            if b.max_entry < .8 * min(b.cruise, previous_road[3]):
                                stats["limited_junctions"] = stats.get("limited_junctions", 0) + 1
                        else:
                            straight = False
                            stats["extrusion_starts"] = stats.get("extrusion_starts", 0) + 1
                        if straight:
                            lengths[-1] += b.dist
                        else:
                            lengths.append(b.dist)
                        previous_road = b.role, b.layer, last, b.cruise
                    else:
                        previous_road = None
                if b.flow_cap > 0:
                    if role_name == "Inner wall" and b.layer > 1:
                        beads = res.wall_beads
                        beads["peak_flow_mm3_s"] = max(beads["peak_flow_mm3_s"], b.cr * b.volume_per_mm)
                        beads["over_cap_s"] += _time_above(b, 1.001 * b.flow_cap / b.volume_per_mm, move_t)
                    threshold = 0.95 * b.flow_cap / b.volume_per_mm
                    elapsed = _time_above(b, threshold, move_t)
                    res.near_cap_s += elapsed
                    stats["near_cap_s"] += elapsed
                    if b.command >= threshold:
                        stats["commanded_near_cap_s"] += move_t
            elif measure_roads:
                previous_road = None
            if idx < len(merged):
                r, extra = merged[idx]
                if r is None or r == b.role:
                    t += extra
                    idx += 1
            if routing is not None:
                routing.record(b, move_t, t-move_t, res.roles[b.role])
            res.total_s += t
            if wall_trace is not None and b.line >= 0:
                wall_trace.end_times[b.line] = res.total_s
                if b.dist > 0:
                    wall_trace.entry_speeds.append(b.entry if b.acc_until > 0 else b.cr)
            t32 = _f32(t)
            res.bambu_total_s = _f32(res.bambu_total_s + t32)
            res.bambu_roles_time[b.role] = _f32(res.bambu_roles_time.get(b.role, 0.0) + t32)
            if not (b.prepare and b.mtype == TRAVEL):
                moves_time[b.mtype] = moves_time.get(b.mtype, 0.0) + t
                res.bambu_moves_time[b.mtype] = _f32(res.bambu_moves_time.get(b.mtype, 0.0) + t32)
            roles_time[b.role] = roles_time.get(b.role, 0.0) + t
            layer_time[b.layer] = layer_time.get(b.layer, 0.0) + t
            lr = (b.layer, b.role)
            layer_role_time[lr] = layer_role_time.get(lr, 0.0) + t
            if b.prepare:
                res.prepare_s += t
            if b.seg >= 0:
                if b.mtype == EXTRUDE:
                    identity = res.feat[b.seg], b.tool
                    speed = res.speed[b.seg]
                    peak_flow = res.flow[b.seg] * b.cr / speed if speed > 0 else math.inf
                    peaks = res.replay_flow_by_feature_tool
                    peaks[identity] = max(peaks.get(identity, 0.), peak_flow)
                    if optional_drain:
                        uncertain = res.uncertain_replay_flow
                        uncertain[identity] = max(uncertain.get(identity, 0), b.flow_bound)
                    if b.nseg == 1:
                        seg_time[b.seg] += move_t
                    else:
                        share = move_t / b.nseg
                        for k in range(b.seg, b.seg + b.nseg):
                            seg_time[k] += share
                else:
                    tr_time[b.seg] += move_t
        pending = merged[idx:]
        if keep == 0 and pending:
            # Final flush: pending entries whose role matches no block (dwell,
            # flush/load time at the end of the file) would otherwise be lost.
            for r, extra in pending:
                if routing is not None:
                    routing.wait_s += extra
                res.total_s += extra
                res.bambu_total_s = _f32(res.bambu_total_s + _f32(extra))
                layer_time[layer_id] = layer_time.get(layer_id, 0.0) + extra
                if r is not None:
                    lr = (layer_id, r)
                    layer_role_time[lr] = layer_role_time.get(lr, 0.0) + extra
                    res.bambu_roles_time[r] = _f32(res.bambu_roles_time.get(r, 0.0) + _f32(extra))
                    roles_time[r] = roles_time.get(r, 0.0) + extra
            pending = []
        if not keep:
            committed_entry = -1.0
        elif m:
            committed_entry = blocks[m].entry
        del blocks[:m]
        # Avoid repeatedly replanning a long tail with no settled junction.
        refresh_at = max(REFRESH, 2 * len(blocks))

    previous_wall_layer = None

    @cython.locals(b=_Block)
    def push(b: _Block) -> None:
        nonlocal previous_wall_layer, optional_reach_sq, previous_motion_known
        if optional_reach_sq is not None:
            known = (not conditional_depth and not raw.startswith(";")
                     and cmd in ("G0", "G1", "G2", "G3")
                     and (rel_e or "E" not in ambiguous)
                     and not (ambiguous - {"E", "temp", "fan"})
                     and all(wall_modes.values())
                     and max_possible_feedrate == modal_feedrate
                     and max_possible_min_extruding == min_extruding)
            common_junction = known and previous_motion_known and blocks
            cap_sq = b.max_entry * b.max_entry
            if common_junction and optional_reach_sq >= cap_sq:
                # Even a path starting from rest reaches the same junction cap here.
                optional_reach_sq = None
            else:
                if b.seg >= 0 and b.mtype == EXTRUDE:
                    identity = res.feat[b.seg], b.tool
                    uncertain = res.uncertain_replay_flow
                    uncertain[identity] = max(uncertain.get(identity, 0), b.flow_bound)
                entry_sq = min(optional_reach_sq, cap_sq) if common_junction else 0.0
                optional_reach_sq = entry_sq + 2 * b.accel * b.dist if known and b.accel > 0 else 0.0
            previous_motion_known = known
        if b.volume_per_mm > 0 and b.layer > 1 and res.roles[b.role] == "Inner wall":
            beads = res.wall_beads
            beads["paths"] += int(previous_wall_layer != b.layer)
            beads["length_mm"] += b.dist
            beads["volume_mm3"] += b.volume_per_mm * b.dist
            # Both straight and curved wall paths must fit the active planar and E speed limits.
            xy_limit = min(profile_speed[0], profile_speed[1], max_v[0], max_v[1])
            e_limit = min(profile_speed[3], max_v[3])
            if b.command > xy_limit * 1.001 or b.command * b.volume_per_mm > e_limit * fil_area * 1.001:
                beads["axis_limits_ok"] = False
            if height > 0 and all(wall_modes.values()) and not conditional_depth:
                width_mm = b.volume_per_mm / height + height * (1 - math.pi / 4)
                key = f"{width_mm:.3f}"
                widths = beads["width_length_mm"]
                widths[key] = widths.get(key, 0.) + b.dist
            else:
                beads["known"] = False
            previous_wall_layer = b.layer
        else:
            previous_wall_layer = None
        if wall_trace is not None:
            b.line = line_number
        blocks.append(b)
        if len(blocks) > refresh_at:
            calculate_time(QUEUE)

    def time_role(mtype: int) -> int:
        return role if (mtype != TRAVEL or role == custom_role) else undefined

    def uncertain_deposition():
        return (conditional_depth or not (wall_modes["units"] and wall_modes["linear_e"] and wall_modes["flow"])
                or (ambiguous and ambiguous.intersection(("X", "Y", "Z", "xyz", "tool", "emode", "units", "flow", "linear_e")))
                or (not rel_e and "E" in ambiguous)
                or (cmd in ("G2", "G3") and ambiguous.intersection(("plane", "arc_center"))))

    def check_extrusion_units():
        if uncertain_deposition():
            res.uncertain_extrusion_features.add(feat)
            if native_uncertainty is not None:
                native_uncertainty.add(feat)
        elif path_trace is not None and not coordinate_frame_known:
            res.uncertain_extrusion_features.add(feat)

    def record_extrusion(length: float) -> None:
        key = (feat, filament)
        lengths = res.extrusion_mm_by_feature_tool
        lengths[key] = lengths.get(key, 0.0) + length

    def record_commanded_flow(flow):
        peaks = res.commanded_flow_by_feature_tool
        identity = feat, max(0, filament)
        if flow > peaks.get(identity, 0):
            peaks[identity] = flow

    def modal_state():
        return dict(
            X=sx,
            Y=sy,
            Z=sz,
            E=se,
            F=modal_feedrate,
            xyz=rel_xyz,
            emode=rel_e,
            temp=temperature,
            fan=fan,
            tool=filament,
            plane=arc_plane,
            arc_center=absolute_arc_center,
            accel=accel,
            travel_accel=travel_accel,
            retract_accel=retract_accel,
            min_extruding=min_extruding,
            min_travel=min_travel,
            **{"accel" + axis: v for axis, v in zip("XYZE", max_a)},
            **{"jerk" + axis: v for axis, v in zip("XYZE", jerk)},
            **{"limit" + axis: v for axis, v in zip("XYZE", max_v)},
            **wall_modes,
        )

    def trace_path(command, end, writable, center=None):
        nonlocal z_offsets
        zlo,zhi=sz+z_offsets[0],sz+z_offsets[1]
        if "Z" in ax and "xyz" in ambiguous:
            z_offsets=(-math.inf,math.inf)
        elif "Z" in ax and not rel_xyz:
            z_offsets=(0.,0.)
        extent=(min(zlo,end[2]+z_offsets[0]),max(zhi,end[2]+z_offsets[1]))
        route_known = (writable and layer_id > 1 and not (rel_xyz or conditional_depth)
                       and coordinate_frame_known and not (ambiguous - {"E", "temp", "fan"})
                       and (rel_e or "E" not in ambiguous) and all(wall_modes.values())
                       and wall_feature_layer == layer_id)
        path_trace.append(
            PathMove(
                line_number,
                command,
                (sx, sy, sz, se),
                end,
                modal_feedrate,
                layer_id,
                res.features[feat],
                width,
                height,
                filament,
                None if "temp" in ambiguous else temperature,
                None if "fan" in ambiguous else fan,
                rel_e,
                route_known and not wiping,
                len(res.x0),
                center,
                trace_limits,
                "E" not in ambiguous,
                coordinate_frame_known and not ({"xyz","X","Y"} & ambiguous),
                extent if coordinate_frame_known else (-math.inf,math.inf),
                trace_accels, route_known,
            )
        )

    def record_seam(extruding: bool, allow: bool) -> None:
        nonlocal seam_pending
        if extruding and feat == outer_wall:
            if seam_pending and allow:
                res.seam_x.append(sx); res.seam_y.append(sy); res.seam_layer.append(min(layer_id, 65535))
            seam_pending = False
        elif not extruding:
            seam_pending = True

    def parse_axes(tokens) -> dict:
        nonlocal modal_feedrate, max_possible_feedrate
        axes = {}
        for tok in tokens:
            k = tok[0]
            if k in "XYZE":
                axes[k] = _motion_number(tok, line_number)
            elif k == "F":
                modal_feedrate = max_possible_feedrate = _motion_feedrate(tok, line_number)
        return axes

    @cython.locals(b=_Block, dist=cython.double, inv=cython.double, acc=cython.double,
                   cruise=cython.double, safe=cython.double, vmax=cython.double,
                   v2=cython.double, v_allow=cython.double, comp=cython.double,
                   dz=cython.double, de=cython.double, feedrate=cython.double)
    def finish_move(ex, ey, ez, ee, dist, inv, acc, comps, enter, exit_dir, cruise, safe,
                    mtype, seg, nseg, dz, de, feedrate, record_part) -> _Block:
        nonlocal sx, sy, sz, se, c_safe, p_feed, p_safe, p_exit
        for i in range(4):
            comp = comps[i]
            if max_a[i] > 0 and acc * comp > max_a[i]:
                acc = max_a[i] / comp
        vmax = _junction(enter, cruise, safe, p_exit, p_feed if blocks else 0., p_safe, jerk)
        v2 = safe * safe + 2 * acc * dist
        v_allow = sqrt_motion(v2) if v2 > 0 else 0.0
        b = _Block()
        b.dist = dist
        b.accel = acc
        b.cruise = cruise
        b.entry = vmax if vmax < v_allow else v_allow
        b.max_entry = vmax
        b.safe = safe
        if routing is not None:
            b.routing = (object_id, bool(prepare or conditional_depth or role in (custom_role, flush_role)), dz)
        b.role = time_role(mtype)
        b.layer = layer_id
        b.mtype = mtype
        b.prepare = prepare
        b.tool = max(0, filament)
        b.seg, b.nseg = seg, nseg
        if seg >= 0 and mtype == EXTRUDE:
            upper_feedrate = max_possible_feedrate * speed_factor
            b.flow_bound = de * fil_area * flow_factor * inv * max(upper_feedrate, max_possible_min_extruding)
            # Allow for XY endpoint serialization rounding at 0.001 mm.
            if cmd in ("G0", "G1") and not rel_xyz:
                max_dist = math.sqrt((abs(ex - sx) + 0.001) ** 2 + (abs(ey - sy) + 0.001) ** 2 + dz * dz)
                b.flow_bound *= dist / max_dist
            if (upper_feedrate > feedrate or max_possible_min_extruding > min_extruding
                    or not ambiguous.isdisjoint(motion_limits)):
                identity = feat, b.tool
                uncertain = res.uncertain_replay_flow
                uncertain[identity] = max(uncertain.get(identity, 0), b.flow_bound)
        if record_part and res.roles[b.role] in PART_ROLES and not prepare:
            b.volume_per_mm = de * fil_area * flow_factor * inv
            b.flow_cap, b.command = tool_cap, feedrate
        c_safe = safe
        p_feed, p_safe, p_exit = cruise, safe, exit_dir
        sx, sy, sz, se = ex, ey, ez, ee
        return b

    @cython.locals(b=_Block, ex=cython.double, ey=cython.double, ez=cython.double, ee=cython.double,
                   dx=cython.double, dy=cython.double, dz=cython.double, de=cython.double,
                   feedrate=cython.double, sq=cython.double, inv=cython.double,
                   f=cython.double, acc=cython.double, cruise=cython.double, safe=cython.double)
    def g1(ex: float, ey: float, ez: float, ee: float, seg_kind: bool, *, virtual: bool = False) -> None:
        feedrate = modal_feedrate * speed_factor
        dx, dy, dz, de = ex - sx, ey - sy, ez - sz, ee - se
        if dx == 0 and dy == 0 and dz == 0 and de == 0:
            return
        if seg_kind and not virtual and modal_feedrate <= 0:
            raise ReplayError(f"missing modal feed rate at G-code line {line_number + 1}")
        if path_trace is not None:
            trace_path("VG1" if virtual else cmd, (ex, ey, ez, ee), seg_kind and not virtual)
        if wiping:
            mtype = WIPE
        elif de < 0:
            mtype = TRAVEL if (dx != 0 or dy != 0 or dz != 0) else RETRACT
        elif de > 0:
            if dx == 0 and dy == 0:
                mtype = UNRETRACT if dz == 0 else TRAVEL
            else:
                mtype = EXTRUDE
        else:
            mtype = TRAVEL
        sq = dx * dx + dy * dy + dz * dz
        e_only = sq == 0
        dist = sqrt_motion(sq) if not e_only else abs(de)
        inv = 1.0 / dist
        if role == flush_role and not virtual and de:
            record_extrusion(de)

        seg = -1
        record_seam(mtype == EXTRUDE, seg_kind)
        if seg_kind:
            if mtype == EXTRUDE:
                check_extrusion_units()
                seg = len(res.x0)
                res.z0.append(sz); res.z1.append(ez)
                res.path_length_xy.append(math.hypot(dx, dy))
                res.x0.append(sx); res.y0.append(sy); res.x1.append(ex); res.y1.append(ey)
                res.width.append(width); res.height.append(height)
                if free_strand:
                    res.free_strands.add(seg)
                vol = de * fil_area * flow_factor
                res.volume.append(vol)
                res.speed.append(feedrate)
                flow = vol * feedrate * inv
                res.flow.append(flow)
                record_commanded_flow(flow)
                res.time.append(0.0)
                if res.deposit_start_s is not None:
                    res.deposit_start_s.append(-1.0)
                res.feat.append(feat)
                res.layer.append(min(layer_id, 65535))
                res.extruded_mm += de * flow_factor
                if not virtual and role != flush_role:
                    record_extrusion(de * flow_factor)
            elif (mtype == TRAVEL or mtype == WIPE) and (dx != 0 or dy != 0):
                seg = len(res.tx0)
                res.tx0.append(sx); res.ty0.append(sy); res.tx1.append(ex); res.ty1.append(ey)
                res.ttime.append(0.0)
                res.tlayer.append(min(layer_id, 65535))

        f = (min_travel if feedrate < min_travel else feedrate) if de == 0 else \
            (min_extruding if feedrate < min_extruding else feedrate)
        enter = (0.0, 0.0, 0.0) if e_only else (dx * inv, dy * inv, dz * inv)
        acc = travel_accel if mtype == TRAVEL else (retract_accel if e_only else accel)
        if (p_exit[0] != 0 or p_exit[1] != 0) and (enter[0] != 0 or enter[1] != 0) and not e_only:
            l1 = math.hypot(p_exit[0], p_exit[1])
            l2 = math.hypot(enter[0], enter[1])
            v1x, v1y = p_exit[0] / l1, p_exit[1] / l1
            v2x, v2y = enter[0] / l2, enter[1] / l2
            nd = math.hypot(v2x - v1x, v2y - v1y)
            if 0.00001 < nd < 0.5:
                ang = math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)
                s2 = math.sqrt((1.0 - math.cos(ang)) * 0.5)
                r = math.sqrt(dx * dx + dy * dy) * 0.5 / s2
                lim = math.sqrt(acc * r)
                if lim < f:
                    f = lim
        cruise, safe = _axis_limits(f, f * dx * inv, f * dy * inv, f * dz * inv,
                                    f * de * inv, max_v, jerk, 0., True)
        d4 = (dx, dy, dz, de)
        b = finish_move(ex, ey, ez, ee, dist, inv, acc,
                        (abs(dx) * inv, abs(dy) * inv, abs(dz) * inv, abs(de) * inv),
                        enter, enter, cruise, safe, mtype, seg, 1, dz, de, feedrate,
                        seg >= 0 and mtype == EXTRUDE and not virtual)
        if (b.volume_per_mm > 0 and wall_trace is not None and layer_id > 1
                and res.roles[b.role] == "Inner wall" and wall_feature_layer == layer_id
                and cmd == "G1" and dz == 0 and not conditional_depth and all(wall_modes.values())
                and not (ambiguous & wall_state) and (rel_e or rel_xyz or "E" not in ambiguous)
                and all(token[:1] in "XYEF" for token in code[1:])):
            cap = _tool_setting(cfg, "filament_max_volumetric_speed", filament, 0)
            diameter = _tool_setting(cfg, "filament_diameter", filament, 0)
            cooling = _tool_setting(cfg, "slow_down_for_layer_cooling", filament, -1)
            floor = _tool_setting(cfg, "slow_down_layer_time", filament, -1) if cooling else 0
            axis_cap = min(min(max_v[i], profile_speed[i]) * dist / abs(delta)
                           for i, delta in enumerate(d4) if delta)
            if (filament >= 0 and cap > 0 and diameter > 0 and axis_cap > 0
                    and cooling in (0, 1) and floor >= 0 and feedrate > 0):
                wall_trace.moves[line_number] = WallMove(
                    layer_id, feedrate, axis_cap, cap / b.volume_per_mm, floor)
        push(b)

    @cython.locals(b=_Block, ex=cython.double, ey=cython.double, ez=cython.double, ee=cython.double,
                   ci=cython.double, cj=cython.double,
                   feedrate=cython.double, radius=cython.double, a0=cython.double, a1=cython.double,
                   sweep=cython.double, length=cython.double, dz=cython.double, de=cython.double,
                   dist=cython.double, inv=cython.double, vol=cython.double, flow=cython.double,
                   f=cython.double, acc=cython.double, cruise=cython.double, safe=cython.double)
    def arc(ex, ey, ez, ee, ci, cj, ccw: bool, p_mode: bool) -> None:
        nonlocal travel_arcs
        feedrate = modal_feedrate * speed_factor
        cx, cy = sx + ci, sy + cj
        radius = math.hypot(sx - cx, sy - cy)
        a0 = math.atan2(sy - cy, sx - cx)
        if p_mode:
            sweep = 2 * math.pi
            length = 2 * math.pi * radius
        else:
            a1 = math.atan2(ey - cy, ex - cx)
            sweep = (a1 - a0) if ccw else (a0 - a1)
            while sweep < 0:
                sweep += 2 * math.pi
            if sweep == 0:
                sweep = 2 * math.pi
            length = radius * sweep

        def tangent(px, py):
            rx, ry = px - cx, py - cy
            n = math.hypot(rx, ry)
            if n == 0:
                return (0.0, 0.0, 0.0)
            return ((-ry / n, rx / n, 0.0) if ccw else (ry / n, -rx / n, 0.0))

        start_dir = tangent(sx, sy)
        end_dir = tangent(ex, ey)
        dz, de = ez - sz, ee - se
        if length == 0 and dz == 0:
            return
        if modal_feedrate <= 0:
            raise ReplayError(f"missing modal feed rate at G-code line {line_number + 1}")
        if path_trace is not None:
            trace_path(cmd, (ex, ey, ez, ee), True, (cx, cy))
        mtype = TRAVEL if de == 0 else EXTRUDE
        dist = math.sqrt(length * length + dz * dz)
        inv = 1.0 / dist

        seg, nseg = -1, 1
        extruding = de > 0 and not wiping and length > 0
        record_seam(extruding, True)
        if extruding:
            check_extrusion_units()
            step = min(math.pi / 2, 2 * math.acos(max(-1.0, 1.0 - ARC_CHORD_MM / radius)))
            nseg = max(1, math.ceil(sweep / step))
            seg = len(res.x0)
            vol = de * fil_area * flow_factor
            flow = vol * feedrate * inv
            record_commanded_flow(flow)
            vol /= nseg
            turn = sweep / nseg if ccw else -sweep / nseg
            _append_arc(res, nseg, sx, sy, ex, ey, sz, dz, cx, cy, a0, turn, radius,
                        length / nseg, width, height, vol, feedrate, flow, feat, min(layer_id, 65535))
            res.extruded_mm += de * flow_factor
            record_extrusion(de * flow_factor)
        elif mtype == TRAVEL:
            seg = len(res.tx0)
            res.tx0.append(sx); res.ty0.append(sy); res.tx1.append(ex); res.ty1.append(ey)
            res.ttime.append(0.0)
            res.tlayer.append(min(layer_id, 65535))
            if travel_arcs is None:
                travel_arcs = hashlib.sha256()
            travel_arcs.update(struct.pack("<QQ9d", seg, layer_id, sx, sy, sz, ex, ey, ez,
                                           cx, cy, sweep if ccw else -sweep))

        f = (min_travel if feedrate < min_travel else feedrate) if mtype == TRAVEL else \
            (min_extruding if feedrate < min_extruding else feedrate)
        acc = travel_accel if mtype == TRAVEL else accel
        lim = math.sqrt(acc * radius) / (length * inv) if length > 0 else f
        if lim < f:
            f = lim
        cruise, safe = _axis_limits(f, f * length * inv, f * length * inv, f * dz * inv,
                                    f * de * inv, max_v, jerk, c_safe, False)
        push(finish_move(ex, ey, ez, ee, dist, inv, acc,
                         (length * inv, length * inv, abs(dz) * inv, abs(de) * inv),
                         start_dir, end_dir, cruise, safe, mtype, seg, nseg, dz, de, feedrate, extruding))

    def target(tok_axes: dict) -> tuple[float, float, float, float]:
        ex = (sx + tok_axes["X"] if rel_xyz else tok_axes["X"]) if "X" in tok_axes else sx
        ey = (sy + tok_axes["Y"] if rel_xyz else tok_axes["Y"]) if "Y" in tok_axes else sy
        ez = (sz + tok_axes["Z"] if rel_xyz else tok_axes["Z"]) if "Z" in tok_axes else sz
        if "E" in tok_axes:
            ee = se + tok_axes["E"] if (rel_e or rel_xyz) else tok_axes["E"]
        else:
            ee = se
        return ex, ey, ez, ee

    def recover_endpoint(axes):
        if not rel_xyz and "xyz" not in ambiguous:
            ambiguous.difference_update(k for k in axes if k in "XYZ")
            if not rel_e and "emode" not in ambiguous and "E" in axes:
                ambiguous.discard("E")

    object_start = None
    section_roles = PART_ROLES - {"Ironing"}
    valid_object_spans = True
    lines = open_text(path)
    for line_number, raw in enumerate(lines):
        if raw[:4] == ";VG1":
            g1_line_id += 1
            ax = parse_axes(raw[1:].split(";", 1)[0].split()[1:])
            g1(*target(ax), True, virtual=True)
            continue
        if raw[:1] == ";":
            s = raw[1:].strip()
            if s in ("FLUSH_START", "VFLUSH_START"):
                prev_role, prev_feat = role, feat
                role = flush_role
                feat = res._id(res.features, "Flush")
                continue
            if s in ("FLUSH_END", "VFLUSH_END"):
                role, feat = prev_role, prev_feat
                continue
            if not s:
                continue
            if not config_done:
                if s == "CONFIG_BLOCK_END":
                    load_config()
                    config_done = True
                    continue
                if " = " in s and not s.startswith("FEATURE"):
                    k, _, val = s.partition(" = ")
                    cfg[k.strip()] = val.strip()
                    continue
                if s.startswith("total filament length [mm] :"):
                    each = [float(x) for x in s.split(":")[1].split(",")]
                    res.header["filament_mm"] = sum(each)
                    res.header["filament_mm_each"] = each
                elif s.startswith("total filament weight [g] :"):
                    each = [float(x) for x in s.split(":")[1].split(",")]
                    res.header["filament_g"] = sum(each)
                    res.header["filament_g_each"] = each
                elif s.startswith("filament:") and "filament" not in res.header:
                    res.header["filament"] = s.split(":", 1)[1].strip()
            if s in ("OPT3MF_FREE_STRAND_BEGIN", "OPT3MF_FREE_STRAND_END"):
                free_strand = s.endswith("BEGIN")
            if s.startswith(("start printing object, unique label id:", "stop printing object, unique label id:")):
                label = s.partition(":")[2].strip()
                if s.startswith("start"):
                    valid_object_spans &= object_start is None and label.isdecimal()
                    object_start = len(res.feat), label
                else:
                    if object_start is None or object_start[1] != label:
                        valid_object_spans = False
                    elif object_start[0] < len(res.feat):
                        res.object_spans.append((object_start[0], len(res.feat), label))
                    object_start = None
                continue
            if routing is not None and s.startswith("OBJECT_ID:"):
                object_id = s.partition(":")[2].strip()
            if s.startswith("FEATURE:"):
                name = s[8:].strip()
                wall_feature_layer = layer_id
                rname = ROLE_ALIASES.get(name, name)
                new_feat = res._id(res.features, rname if name == "Internal Bridge" else name)
                if new_feat != feat:
                    seam_pending = True
                feat = new_feat
                # Keep part-layer markers even when their extrusion is missing.
                if object_start is not None and rname in section_roles:
                    schedule = res.object_layers.setdefault(object_start[1], {})
                    if rname in ("Inner wall", "Outer wall"):
                        schedule[layer_id] = height
                    else:
                        schedule.setdefault(layer_id, slab_height)
                role = res._id(res.roles, rname if rname in KNOWN_ROLES else "Undefined")
                prepare = (rname == "Custom" and g1_line_id == 0)
            elif s.startswith("LINE_WIDTH:"):
                width = float(s[11:])
            elif s.startswith("LAYER_HEIGHT:"):
                height = float(s[13:])
                res.layers[-1]["h"] = height
                if wall_feature_layer != layer_id:
                    slab_height = height
                elif object_start is not None and res.roles[role] in ("Inner wall", "Outer wall"):
                    res.object_layers.setdefault(object_start[1], {})[layer_id] = height
            elif s.startswith("Z_HEIGHT:"):
                res.layers[-1]["z"] = float(s[9:])
            elif s == "CHANGE_LAYER":
                layer_id += 1
                res.layers.append({"z": 0.0, "h": height})
            elif s.startswith("WIPE_START"):
                wiping = True
            elif s.startswith("WIPE_END"):
                wiping = False
            continue

        code = raw.split(";", 1)[0].split()
        if not code:
            continue
        cmd = code[0]
        c1 = cmd[:1]
        if conditional_depth or ambiguous or cmd == "M622":
            if cmd == "M622":
                if not conditional_depth:
                    # Settle the shared prefix before any optional moves enter the queue.
                    calculate_time(1)
                conditional_states.append((modal_state(), ambiguous.copy(), z_offsets,
                                           max_possible_min_extruding, max_possible_feedrate))
            elif cmd == "M623" and conditional_states:
                old, unknown, skipped_z, skipped_minimum, skipped_feedrate = conditional_states.pop()
                max_possible_min_extruding = max(max_possible_min_extruding, skipped_minimum)
                max_possible_feedrate = max(max_possible_feedrate, skipped_feedrate)
                if path_trace is not None:
                    z_offsets=(min(z_offsets[0],old["Z"]+skipped_z[0]-sz),max(z_offsets[1],old["Z"]+skipped_z[1]-sz))
                ambiguous.update(unknown)
                ambiguous.update(k for k, v in modal_state().items() if v != old[k])
            elif cmd == "M204":
                words = {w[0] for w in code[1:]}
                if "S" in words:
                    ambiguous.difference_update(("accel", "travel_accel"))
                    if "T" in words:
                        ambiguous.discard("retract_accel")
                else:
                    ambiguous.difference_update(
                        v
                        for k, v in (
                            ("P", "accel"),
                            ("T", "travel_accel"),
                            ("R", "retract_accel"),
                        )
                        if k in words
                    )
            elif cmd == "G92":
                ambiguous.difference_update(w[0] for w in code[1:])
            elif cmd in ("G90", "G91"):
                ambiguous.discard("xyz")
            elif cmd in ("M82", "M83"):
                ambiguous.discard("emode")
            elif cmd in ("G17", "G18", "G19"):
                ambiguous.discard("plane")
            elif cmd in ("G90.1", "G91.1"):
                ambiguous.discard("arc_center")
            elif cmd in ("G0", "G1", "G2", "G3") and any(
                w.startswith("F") for w in code[1:]
            ):
                ambiguous.discard("F")
        if path_trace is not None:
            if cmd in ("M104", "M109", "M106", "M107"):
                if cmd in ("M104", "M109"):
                    if not any(w.startswith("T") for w in code[1:]):
                        ambiguous.discard("temp")
                        temperature = next(
                            (float(w[1:]) for w in code[1:] if w[:1] in ("R", "S")),
                            None,
                        )
                        if not conditional_depth and temperature is not None:
                            command_events.append(
                                (line_number, "temperature", temperature)
                            )
                elif not any(w.startswith("P") and w != "P1" for w in code[1:]):
                    ambiguous.discard("fan")
                    fan = (
                        0.0
                        if cmd == "M107"
                        else next(
                            (float(w[1:]) for w in code[1:] if w.startswith("S")), 255.0
                        )
                    )
                    if not conditional_depth:
                        command_events.append((line_number, "fan", fan))
            if layer_id and cmd in (
                "G53",
                "G54",
                "G55",
                "G56",
                "G57",
                "G58",
                "G59",
                "G68",
                "G69",
                "G10",
                "G11",
                "G51",
                "G52",
                "M206",
                "M428",
            ):
                coordinate_frame_known = False
        if cmd == "G1" or cmd == "G0":
            g1_line_id += 1
            ax = parse_axes(code[1:])
            if ambiguous and "E" in ax and ("X" in ax or "Y" in ax):
                check_extrusion_units()
            g1(*target(ax), True)
            if ambiguous:
                recover_endpoint(ax)
            continue
        if cmd in ("M622", "M623"):
            conditional_depth = conditional_depth + 1 if cmd == "M622" else max(0, conditional_depth - 1)
        elif cmd == "M220":
            factor = next((float(t[1:]) / 100 for t in code[1:] if t.startswith("S")), None)
            if factor is None or not math.isfinite(factor) or factor <= 0:
                lines.close()
                raise ReplayError(f"unsupported speed override at G-code line {line_number + 1}")
            speed_factor = factor
            wall_modes["feed"] = factor == 1
            ambiguous.discard("feed")
        elif cmd == "M221":
            # Bambu uses bare S/R to save and restore soft endstops.
            flow = next((t[1:] for t in code[1:] if t.startswith("S") and len(t) > 1), None)
            if flow is not None:
                value = float(flow)
                if not math.isfinite(value) or value < 0:
                    lines.close()
                    raise ReplayError(f"unsupported flow override at G-code line {line_number + 1}")
                flow_factor = value / 100
                wall_modes["flow"] = flow_factor == 1.0
                ambiguous.discard("flow")
        elif cmd in ("G17", "G18", "G19"):
            arc_plane = cmd
        elif cmd in ("G90.1", "G91.1"):
            absolute_arc_center = cmd == "G90.1"
        elif cmd in ("G20", "G21"):
            wall_modes["units"] = cmd == "G21"
            ambiguous.discard("units")
        elif cmd in ("G93", "G95"):
            raise ReplayError(f"unsupported feed mode {cmd} at G-code line {line_number + 1}")
        elif cmd == "M200":
            wall_modes["linear_e"] = "D0" in code
            ambiguous.discard("linear_e")
        if cmd == "G2" or cmd == "G3":
            g1_line_id += 1
            ax = {}
            ci = cj = None
            turns = radius_word = None
            for tok in code[1:]:
                k = tok[0]
                if k in "XYZE":
                    ax[k] = _motion_number(tok, line_number)
                elif k == "I":
                    ci = _motion_number(tok, line_number)
                elif k == "J":
                    cj = _motion_number(tok, line_number)
                elif k == "P":
                    turns = _motion_number(tok, line_number)
                elif k == "R":
                    radius_word = _motion_number(tok, line_number)
                elif k == "F":
                    modal_feedrate = max_possible_feedrate = _motion_feedrate(tok, line_number)
            ex, ey, ez, ee = target(ax)
            error = f"unsupported or malformed {cmd} arc at G-code line {line_number + 1}"
            ccw = cmd == "G3"
            try:
                if arc_plane != "G17" or absolute_arc_center:
                    raise ReplayError(error)
                ci, cj = _arc_offsets(ex - sx, ey - sy, ci, cj, radius_word, turns, ccw, error)
            except ReplayError:
                lines.close()
                raise
            if ambiguous and "E" in ax:
                check_extrusion_units()
            arc(ex, ey, ez, ee, ci, cj, ccw, turns is not None)
            if ambiguous:
                recover_endpoint(ax)
        elif cmd == "G28":
            ax = {k: 0.0 for k in "XYZ" if any(t[0] == k for t in code[1:])} or {"X": 0.0, "Y": 0.0, "Z": 0.0}
            g1(ax.get("X", sx), ax.get("Y", sy), ax.get("Z", sz), se, False)
        elif cmd == "G90":
            rel_xyz = False
        elif cmd == "G91":
            rel_xyz = True
        elif cmd == "M82":
            rel_e = False
        elif cmd == "M83":
            rel_e = True
        elif cmd == "G92":
            if (layer_id or g1_line_id) and any(tok[0] in "XYZ" for tok in code[1:]):
                lines.close()
                raise ReplayError(f"unsupported XYZ coordinate reset at G-code line {line_number + 1}")
            for tok in code[1:]:
                k = tok[0]
                if k == "X":
                    sx = _motion_number(tok, line_number)
                elif k == "Y":
                    sy = _motion_number(tok, line_number)
                elif k == "Z":
                    sz = _motion_number(tok, line_number)
                elif k == "E":
                    se = _motion_number(tok, line_number)
        elif cmd == "M204":
            vals = _m204_values(code[1:], line_number)
            if "S" in vals:
                accel = min(vals["S"], max_accel) if max_accel else vals["S"]
                travel_accel = min(vals["S"], max_travel) if max_travel else vals["S"]
                if "T" in vals:
                    retract_accel = min(vals["T"], max_retract) if max_retract else vals["T"]
            else:
                if "P" in vals:
                    accel = min(vals["P"], max_accel) if max_accel else vals["P"]
                if "R" in vals:
                    retract_accel = min(vals["R"], max_retract) if max_retract else vals["R"]
                if "T" in vals:
                    travel_accel = min(vals["T"], max_travel) if max_travel else vals["T"]
            trace_accels = (accel, travel_accel, retract_accel)
        elif cmd == "M201" or cmd == "M203":
            dest = max_a if cmd == "M201" else max_v
            for tok in code[1:]:
                if tok[0] in "XYZE":
                    value = _motion_number(tok, line_number)
                    if value < 0:
                        raise ReplayError(f"negative motion limit {tok!r} at G-code line {line_number + 1}")
                    dest["XYZE".index(tok[0])] = value
                    ambiguous.discard(("accel" if cmd == "M201" else "limit") + tok[0])
            if cmd == "M203":
                trace_limits = tuple(max_v)
        elif cmd == "M205":
            for tok in code[1:]:
                k = tok[0]
                if k not in "XYZEST":
                    continue
                v = _motion_number(tok, line_number)
                if v < 0:
                    raise ReplayError(f"negative motion limit {tok!r} at G-code line {line_number + 1}")
                if k == "X":
                    jerk[0] = jerk[1] = v
                    ambiguous.difference_update(("jerkX", "jerkY"))
                elif k == "Y":
                    jerk[1] = v
                    ambiguous.discard("jerkY")
                elif k == "Z":
                    jerk[2] = v
                    ambiguous.discard("jerkZ")
                elif k == "E":
                    jerk[3] = v
                    ambiguous.discard("jerkE")
                elif k == "S":
                    min_extruding = max_possible_min_extruding = v
                    ambiguous.discard("min_extruding")
                elif k == "T":
                    min_travel = v
                    ambiguous.discard("min_travel")
        elif cmd == "G4" or cmd == "M400":
            secs = 0.0
            found = False
            for tok in code[1:]:
                if len(tok) > 1 and tok[0] in "SP":
                    found = True
                    duration = _motion_number(tok, line_number)
                    if duration < 0:
                        raise ReplayError(f"negative wait at G-code line {line_number + 1}")
                    secs += duration * (0.001 if tok[0] == "P" else 1.0)
            if found or cmd == "M400":
                optional_drain = bool(conditional_depth and blocks)
                calculate_time(0, optional_drain=optional_drain)
                if optional_drain:
                    optional_reach_sq = 0.0
                    previous_motion_known = False
                if not conditional_depth:
                    optional_reach_sq = None
                if found:
                    calculate_time(0, secs, None)
                if path_trace is not None:
                    wait_end_times[line_number] = res.total_s
        elif cmd == "G29":
            if measure_g29:
                calculate_time(0, prepare_comp, None)
        elif cmd == "M622":
            for tok in code[1:]:
                if tok[0] == "J" and round(float(tok[1:])) == 1:
                    measure_g29 = True
        elif cmd == "M623":
            measure_g29 = False
        elif cmd == "SYNC":
            secs = None
            r = 1
            for tok in code[1:]:
                if tok[:1] == "T" and len(tok) > 1:
                    secs = _motion_number(tok, line_number)
                    if secs < 0:
                        raise ReplayError(f"negative wait at G-code line {line_number + 1}")
                elif tok[:1] == "R" and len(tok) > 1:
                    r = round(float(tok[1:]))
            if secs is not None:
                calculate_time(0, secs, flush_role if r == 1 else None)
        elif c1 == "T":
            try:
                n = int(cmd[1:])
            except ValueError:
                continue
            if 0 <= n <= 254:
                ambiguous.discard("tool")
            if 0 <= n <= 254 and n != filament:
                extra = (unload_time if filament >= 0 else 0.0) + load_time
                filament = n
                diameter = _tool_setting(cfg, "filament_diameter", filament, 1.75)
                fil_area = math.pi * (diameter / 2)**2
                tool_cap = _tool_setting(cfg, "filament_max_volumetric_speed", filament, 21.0)
                b = _Block()
                b.role = flush_role
                b.layer = layer_id
                b.prepare = prepare
                blocks.append(b)
                calculate_time(0, extra, flush_role)
    lines.close()
    calculate_time(0)
    if travel_arcs is not None:
        res.travel_arc_digest = travel_arcs.digest()
    if not config_done:
        load_config()
    if path_trace is not None:
        from bisect import bisect_left

        timeline = wall_trace.end_times | wait_end_times
        timed = sorted(timeline)
        res.process_events = []
        for line, kind, value in command_events:
            i = bisect_left(timed, line)
            stamp = timeline[timed[i - 1]] if i else 0.0
            res.process_events.append((stamp,kind,value))
    if measure_roads:
        for role, lengths in road_lengths.items():
            if lengths:
                lengths.sort()
                res.feature_motion[role].update(
                    straight_roads=len(lengths), median_road_mm=lengths[len(lengths) // 2],
                    p90_road_mm=lengths[int(.90 * (len(lengths) - 1))],
                )
    if not valid_object_spans or object_start is not None:
        res.object_spans.clear()
        res.object_layers.clear()
    return res
