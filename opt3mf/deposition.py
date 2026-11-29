"""Replace sections of Studio G-code and check the replay."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from collections import Counter, defaultdict

from .runtime import timed
from . import geometry, geometry_checks
from .gcode import MachineLimitError, _first, _tool_setting, bead_width, build_road_metrics, extrusion_width, road_z, validate_commands
from .quality import _point_segment, _segment_distance
from .section_scoring import BUILD, PART

LINE = re.compile(rb"G1(?:\s+[XYEF][-+]?(?:\d+(?:\.\d*)?|\.\d+))+\s*$")


@dataclass(frozen=True)
class Stroke:
    xyz: tuple
    filament: float  # Relative input, including when writing absolute E.
    speed: float  # mm/s
    height: float
    feature: str | None = None
    layer: int | None = None
    accelerations: tuple = ()
    operation: str = "move"


@dataclass(frozen=True)
class Region:
    moves: tuple
    strokes: tuple
    fan: float | None = None
    temperature: float | None = None


@dataclass(frozen=True)
class Variant:
    name: str
    regions: tuple
    parameters: dict
    equal_mass: bool = True


def _filament_area(cfg, tool):
    return math.pi * (_tool_setting(cfg, "filament_diameter", tool, 0) / 2) ** 2


def _edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def checked_road_metrics(result, a, env):
    if result.replaced_by_presets or not (a.total_s > 0 and math.isfinite(a.total_s) and result.grams > 0):
        raise ValueError("invalid slice or substituted presets")
    if any(k in result.warning.lower() for k in ("collision", "collide", "out of bounds", "outside the printable")):
        raise MachineLimitError(result.warning)
    volumes, lengths, widths, effective_widths, bounds, above, peak = build_road_metrics(
        a, BUILD, PART, env["axis_speeds"], env.get("axis_speed_z", 0), env["nominal_flow"])
    if env["feed_ceiling_mm3_s"] > 0 and peak > env["feed_ceiling_mm3_s"] * 1.001:
        raise MachineLimitError("commanded deposition exceeds the physical filament-drive speed")
    validate_commands(result.gcode_path, env)
    if not volumes:
        raise ValueError("slice contains no part deposition")
    try:
        left, right, front, back = geometry_checks.bed_limits(a, env["machine_bed"])
    except ValueError as exc:
        raise MachineLimitError(str(exc)) from exc
    if (bounds[0] < left - 0.01 or bounds[1] > right + 0.01 or bounds[2] < front - 0.01
            or bounds[3] > back + 0.01 or bounds[4] < 0 or bounds[5] > env["build_height"] + 0.01):
        raise MachineLimitError("deposition outside machine build volume")
    return volumes, lengths, widths, effective_widths, bounds, above, peak


def over_limit_roads(analysis, limit, *, stock=False):
    """Count deposited roads whose commanded flow exceeds the limit."""
    roads = Counter()
    for i, feature in enumerate(analysis.feat):
        role = analysis.features[feature]
        if role not in BUILD or analysis.flow[i] <= limit * 1.001:
            continue
        if role not in PART:
            if stock:
                continue
            raise ValueError("non-part commanded deposition exceeds Fast process flow limit")
        roads[(role, analysis.x0[i], analysis.y0[i], analysis.x1[i], analysis.y1[i],
               *road_z(analysis, i), analysis.volume[i], analysis.speed[i], analysis.flow[i])] += 1
    return roads


def distribute(groups, roads, fan):
    """Execute ordered (start, stroke) roads across slots with the original dose in each.

    Native progress, retraction and conditional firmware commands between slots keep
    their XYZ/E origins, including when the printer's absolute E origin is unknown.
    """
    roads = iter(roads)
    road = next(roads, None)
    regions = []
    for group in groups:
        remaining = sum(m.end[3] - m.start[3] for m in group)
        pos, strokes = group[0].start[:3], []
        while remaining > 1e-9:
            if road is None:
                raise ValueError("scheduled path falls short of the native filament dose")
            start, stroke = road
            if not math.isfinite(stroke.filament) or stroke.filament <= 0:
                raise ValueError("invalid scheduled extrusion")
            if math.dist(pos, start) > 1e-6:
                strokes.append(Stroke(start, 0, 100, group[0].height))
            dose = min(remaining, stroke.filament)
            f = dose / stroke.filament
            pos = tuple(p + (q - p) * f for p, q in zip(start, stroke.xyz))
            strokes.append(replace(stroke, xyz=pos, filament=dose))
            remaining -= dose
            rest = stroke.filament - dose
            road = (pos, replace(stroke, filament=rest)) if rest > 1e-9 else next(roads, None)
        if math.dist(pos, group[-1].end[:3]) > 1e-6:
            strokes.append(Stroke(group[-1].end[:3], 0, 100, group[-1].height))
        regions.append(Region(group, tuple(strokes), fan))
    if road is not None:
        raise ValueError("scheduled path exceeds the native filament dose")
    return tuple(regions)


def runs(moves, lines):
    """Group consecutive extrusions without crossing metadata or modal commands."""
    run = []
    for m in moves:
        ok = (
            m.writable and m.command == "G1" and m.start[2] == m.end[2] and m.start[:2] != m.end[:2]
            and m.end[3] > m.start[3] and LINE.fullmatch(lines[m.line]) and m.height > 0
        )
        if ok:
            if run and m.line != run[-1].line + 1:
                yield tuple(run)
                run = []
            run.append(m)
        elif run:
            yield tuple(run)
            run = []
    if run:
        yield tuple(run)


class PrintSpace:
    def __init__(self, mesh, offset, source, trace, env):
        self.mesh, self.offset, self.source, self.trace, self.env = mesh, offset, source, trace, env
        self.nozzle = _first(source.config, "nozzle_diameter")

        def polygons(key):
            for data in (source.config.get(key, ""), env["machine_bed"].get(key, "")):
                points = data if isinstance(data, list) else str(data).split(",")
                ring = [tuple(map(float, p.strip().split("x"))) for p in points if p.strip()]
                if len(ring) >= 3:
                    yield ring

        self.keepouts, self.beds = list(polygons("bed_exclude_area")), list(polygons("printable_area"))
        self.sections = lru_cache(maxsize=512)(self._section)
        self.bounds = tuple(
            (min(p[i] for t in mesh for p in t) - offset[i], max(p[i] for t in mesh for p in t) - offset[i])
            for i in range(2)
        )
        self.faces, self.by_z = defaultdict(list), defaultdict(list)
        for tri in mesh:
            spans = [(min(v[i] for v in tri), max(v[i] for v in tri)) for i in range(3)]
            cells = lambda i, step: range(math.floor(spans[i][0] / step), math.floor(spans[i][1] / step) + 1)
            for z in cells(2, 1):
                self.by_z[z].append(tri)
            for x in cells(0, 4):
                for y in cells(1, 4):
                    self.faces[x, y].append((spans, tri))
        self.obstacles, self.low_moves = defaultdict(list), defaultdict(list)
        for m in trace:
            if not m.layer or m.command == "VG1":
                continue
            if (m.center is not None or m.start[:2] != m.end[:2]) and m.end[3] > m.start[3]:
                self.obstacles[m.layer].append(m)
            self.low_moves[m.layer].append(m)
        self.ceiling = {k: max(m.z_bounds[1] for m in g) for k, g in self.obstacles.items()}
        self.floor = {k: min(m.z_bounds[0] for m in g) for k, g in self.low_moves.items()}

    def _section(self, z):
        return geometry._slice_loops(self.by_z[math.floor(z)], z)

    def footprint(self, start, end, radius, bottom, top):
        p = (start[0] + self.offset[0], start[1] + self.offset[1])
        q = (end[0] + self.offset[0], end[1] + self.offset[1])
        height = top - bottom - abs(end[2] - start[2])
        if sum(geometry._inside_ring(p, ring) for ring in self.sections(round(start[2] - height / 2, 7))) % 2 != 1:
            raise ValueError("generated bead starts outside a model section")
        # Clip each boundary triangle to the open height slab, then test its entire
        # XY projection against the swept bead. This also catches buried apertures.
        xmin, xmax = min(p[0], q[0]) - radius, max(p[0], q[0]) + radius
        ymin, ymax = min(p[1], q[1]) - radius, max(p[1], q[1]) + radius
        dz, dx, dy = end[2] - start[2], q[0] - p[0], q[1] - p[1]

        def clip(poly, distance):
            result = []
            for u, v in zip(poly, (*poly[1:], poly[0])):
                du, dv = distance(u), distance(v)
                if du >= 0:
                    result.append(u)
                if du * dv < 0:
                    result.append(tuple(a + (b - a) * du / (du - dv) for a, b in zip(u, v)))
            return result

        def test(poly, surface):
            if not poly:
                return
            poly = clip(poly, lambda v: v[2] - surface(v) + height - 1e-7)
            if poly:
                poly = clip(poly, lambda v: surface(v) - v[2] - 1e-7)
            face = [v[:2] for v in poly]
            if face and (geometry._inside_ring(p, face)
                         or any(_segment_distance(*p, *q, *u, *v) < radius - 1e-6 for u, v in _edges(face))):
                raise ValueError("modified footprint crosses a model surface or required void")

        seen = set()
        for x in range(math.floor(xmin / 4), math.floor(xmax / 4) + 1):
            for y in range(math.floor(ymin / 4), math.floor(ymax / 4) + 1):
                for ((xl, xh), (yl, yh), (zl, zh)), tri in self.faces[x, y]:
                    if (id(tri) in seen or xh < xmin or xl > xmax or yh < ymin or yl > ymax
                            or zh <= bottom + 1e-6 or zl >= top - 1e-6):
                        continue
                    seen.add(id(tri))
                    if abs(dz) < 1e-8:
                        test(tri, lambda _: end[2])
                    else:
                        along = lambda v: ((v[0] - p[0]) * dx + (v[1] - p[1]) * dy) / (dx * dx + dy * dy)
                        test(clip(tri, lambda v: -along(v)), lambda _: start[2])
                        middle = clip(tri, along)
                        if middle:
                            test(clip(middle, lambda v: 1 - along(v)), lambda v: start[2] + dz * along(v))
                        test(clip(tri, lambda v: along(v) - 1), lambda _: end[2])

    def clearance(self, first, last, paths):
        # Check clearance as if the whole head reaches down to the nozzle.
        # Native start/finish routines use the native machine coordinate system.
        low = min(min(p[2], q[2]) for p, q, _ in paths)
        high = max((max(p[2], q[2]) for p, q, e in paths if e), default=-math.inf)
        radius = self.env.get("head_radius_mm") or math.inf
        rod = self.env.get("carriage_height_mm") or 0.0

        def intersects(m, p, q, bead):
            if not m.known_xy:
                return True
            gap = (
                _point_segment(*m.center, *p[:2], *q[:2]) - math.dist(m.start[:2], m.center)
                if m.center is not None
                else _segment_distance(*m.start[:2], *m.end[:2], *p[:2], *q[:2])
            )
            return gap <= radius + bead / 2

        for layer, z in self.ceiling.items():
            if layer > first.layer or z <= low + 1e-5:
                continue
            for m in self.obstacles[layer]:
                top = m.z_bounds[1]
                if m.line >= first.line or top <= low + 1e-5:
                    continue
                width = extrusion_width(self.source, m.first_segment) if m.first_segment < len(self.source.feat) else math.inf
                if any(top > min(p[2], q[2]) + 1e-5 and (top > min(p[2], q[2]) + rod or intersects(m, p, q, width))
                       for p, q, _ in paths):
                    raise ValueError("stock head clearance: preceding material above the modified nozzle trajectory")
        for layer, z in self.floor.items():
            if layer < last.layer or z >= high - 1e-5:
                continue
            for m in self.low_moves[layer]:
                bottom = m.z_bounds[0]
                if m.line <= last.line or bottom >= high - 1e-5:
                    continue
                if any(width and bottom < max(p[2], q[2]) - 1e-5
                       and (bottom + rod < max(p[2], q[2]) or intersects(m, p, q, width))
                       for p, q, width in paths):
                    raise ValueError("stock head clearance: later native move descends below modified material")
        printed, highest = [], -math.inf
        for p, q, width in paths:
            bottom = min(p[2], q[2])
            if bottom < highest - 1e-5:
                for u, v, w in printed:
                    top = max(u[2], v[2])
                    if top > bottom + 1e-5 and (top > bottom + rod or _segment_distance(*p[:2], *q[:2], *u[:2], *v[:2]) <= radius + w / 2):
                        raise ValueError("stock head clearance: generated move descends beside raised material")
            if width:
                printed.append((p, q, width))
                highest = max(highest, p[2], q[2])


@timed("custom_sweeps_s")
def apply(data, variant, space, *, validation=None):
    lines = validation[0] if validation else data.splitlines(keepends=True)
    known = validation[1] if validation else {m.line: m for m in space.trace}
    cfg, env = space.source.config, space.env
    max_flow = min(env["feed_ceiling_mm3_s"], _first(cfg, "filament_max_volumetric_speed"))
    output, ranges, deltas = [], [], {}
    cursor = changed = generated_roads = generated_travels = 0
    volume_delta = deposited_mm = travel_mm = native_mm = 0.0
    previous_top = -math.inf

    for region in sorted(variant.regions, key=lambda r: r.moves[0].line):
        moves = region.moves
        first, last = moves[0], moves[-1]
        if (first.line < cursor or not region.strokes or any(
            known.get(m.line) != m or not m.writable or m.line != first.line + i
            or (m.tool, m.layer, m.feature) != (first.tool, first.layer, first.feature)
            or m.command != "G1" or not LINE.fullmatch(lines[m.line])
            or m.end[3] <= m.start[3] or m.start[2] != m.end[2]
            for i, m in enumerate(moves)
        )):
            raise ValueError("replacement crosses a protected command, travel or modal boundary")
        area = _filament_area(cfg, first.tool)
        if not area or first.tool < 0:
            raise ValueError("missing active filament dimensions")
        caps = tuple(min(a, b) for a, b in zip((*env["axis_speeds"], env["axis_speed_z"]), first.axis_limits))
        if any(v <= 0 for v in caps):
            raise ValueError("unresolved physical motion limits")
        if validation is None:
            output.extend(lines[cursor : first.line])
        start_line = len(output)
        pos, epos, height = first.start[:3], first.start[3], first.height
        emit = lambda line: output.append((line + "\n").encode("ascii"))
        if region.fan is not None:
            if first.fan is None or not 0 <= region.fan <= 255:
                raise ValueError("unresolved cooling fan or invalid duty")
            emit(f"M106 P1 S{region.fan:g}")
        if region.temperature is not None:
            if first.temperature is None or not env["temp_low"] <= region.temperature <= env["temp_high"]:
                raise ValueError("unresolved nozzle setpoint or target outside the material range")
            emit(f"M104 S{region.temperature:g}")
        feature, width_word, free_strand, paths = first.feature, first.width, False, []
        for stroke in region.strokes:
            transfer = stroke.operation in ("retract", "prime", "wipe")
            xyz = tuple(round(v, 6) for v in stroke.xyz)
            e, speed, h = round(stroke.filament, 10), round(stroke.speed * 60, 5) / 60, stroke.height
            if (len(xyz) != 3 or not all(map(math.isfinite, (*xyz, e, speed, h)))
                    or (e < 0 and not transfer) or speed <= 0 or h <= 0):
                raise ValueError("invalid generated motion or extrusion")
            length = math.dist(pos, xyz)
            if transfer:
                if abs(e) <= 0 or (e > 0) != (stroke.operation == "prime"):
                    raise ValueError("invalid scheduled pressure transition")
                if stroke.operation != "wipe":
                    if length > 1e-8 or speed > first.axis_limits[3] + 1e-6:
                        raise ValueError("invalid stationary extrusion drive move")
                    epos += e
                    emit(f"G1 E{e if first.relative_e else epos:.10f} F{speed * 60:.5f}")
                    continue
                if abs(e) * speed > first.axis_limits[3] * length + 1e-6:
                    raise ValueError("wipe exceeds the extrusion drive limit")
            if length < 1e-7 or min(xyz[2], pos[2]) < 0 or max(xyz[2], pos[2]) > env["build_height"]:
                raise ValueError("zero length or out-of-bed-height generated motion")
            if any(speed * abs(b - a) > cap * length + 1e-6 for a, b, cap in zip(pos, xyz, caps)):
                raise ValueError("generated move exceeds physical axis speed")
            if e * speed > first.axis_limits[3] * length + 1e-6:
                raise ValueError("generated move exceeds the active extrusion drive limit")
            if e * area * speed / length > max_flow + 1e-5:
                raise ValueError("generated extrusion exceeds selected flow envelope")
            if any(not lo - 1e-5 <= c <= hi + 1e-5 for c, (lo, hi) in zip(xyz, space.bounds)):
                raise ValueError("generated move leaves the bounded part region")
            for ring in space.beds:
                if (any(not geometry._inside_ring(v[:2], ring) for v in (pos, xyz))
                        or any(_segment_distance(*pos[:2], *xyz[:2], *u, *v) <= 1e-7 for u, v in _edges(ring))):
                    raise ValueError("modified move outside the physical bed")
            for ring in space.keepouts:
                if (geometry._inside_ring(pos[:2], ring)
                        or any(_segment_distance(*pos[:2], *xyz[:2], *u, *v) <= space.nozzle / 2 for u, v in _edges(ring))):
                    raise ValueError("modified move enters a physical bed keep-out")
            is_road = bool(e and not transfer)
            if is_road:
                role = stroke.feature or first.feature
                if role != first.feature and role not in ("Bridge", "Overhang wall"):
                    raise ValueError("invalid extrusion feature")
                if feature != role:
                    emit(f"; FEATURE: {role}")
                    feature = role
                if (role == "Bridge") != free_strand:
                    free_strand = role == "Bridge"
                    emit("; OPT3MF_FREE_STRAND_" + ("BEGIN" if free_strand else "END"))
                generated_roads += 1
                deposited_mm += length
                xy_length = math.dist(pos[:2], xyz[:2])
                if h > space.nozzle or not xy_length:
                    raise ValueError("invalid bead height or vertical extrusion")
                width = bead_width(e * area, xy_length, xyz[2] - pos[2], h, free_strand)
                if width <= 0 or (not free_strand and e * area / xy_length < math.pi * h * h / 4 - 1e-5):
                    raise ValueError("extrusion cannot form the requested bead section")
                if free_strand:
                    h = width
                space.footprint(pos, xyz, width / 2, min(pos[2], xyz[2]) - h, max(pos[2], xyz[2]))
                if abs(width - width_word) > 0.00001:
                    emit(f"; LINE_WIDTH: {width:.7f}")
                    width_word = width
                if h != height:
                    emit(f"; LAYER_HEIGHT: {h:.7f}")
                    height = h
            else:
                generated_travels += 1
                travel_mm += length
            epos += e
            word = f" E{(e if first.relative_e else epos):.10f}" if e else ""
            if stroke.operation == "wipe":
                emit("; WIPE_START")
            emit(f"G1 X{xyz[0]:.6f} Y{xyz[1]:.6f} Z{xyz[2]:.6f}{word} F{speed * 60:.5f}")
            if stroke.operation == "wipe":
                emit("; WIPE_END")
            paths.append((pos, xyz, width if is_road else 0))
            pos = xyz
        if math.dist(pos, last.end[:3]) > 1e-6:
            raise ValueError("modified path does not return to the native XYZ endpoint")
        if not any(w for _, _, w in paths):
            raise ValueError("replacement removed all deposition from the region")
        space.clearance(first, last, paths)
        if min(min(p[2], q[2]) for p, q, _ in paths) < previous_top - 1e-5:
            raise ValueError("stock head clearance between replacement regions")
        previous_top = max(previous_top, max(max(p[2], q[2]) for p, q, e in paths if e))
        if free_strand:
            emit("; OPT3MF_FREE_STRAND_END")
        if feature != last.feature:
            emit(f"; FEATURE: {last.feature}")
        if width_word != last.width:
            emit(f"; LINE_WIDTH: {last.width:.7f}")
        delta = epos - last.end[3]
        if abs(delta) > 2e-7:
            if not first.known_e:
                raise ValueError("conditional extrusion origin cannot be restored for a changed-filament region")
            emit(f"G92 E{last.end[3]:.9f}")
        if height != last.height:
            emit(f"; LAYER_HEIGHT: {last.height:.7f}")
        if region.fan is not None:
            emit(f"M106 P1 S{last.fan:g}")
        if region.temperature is not None:
            emit(f"M104 S{last.temperature:g}")
        emit(f"G1 F{last.feed * 60:.8f}")
        ranges.append((first.line, last.line + 1, start_line, len(output)))
        changed += len(moves)
        native_mm += sum(math.dist(m.start[:3], m.end[:3]) for m in moves if m.end[3] > m.start[3] and m.start[:2] != m.end[:2])
        deltas[first.tool] = deltas.get(first.tool, 0.0) + delta
        volume_delta += delta * area
        cursor = last.line + 1
    if not changed:
        raise ValueError("no eligible native regions")
    if variant.equal_mass and abs(volume_delta) > 0.001:
        raise ValueError("matched-mass variant changed deposited volume")
    if validation is None:
        output.extend(lines[cursor:])
    return b"".join(output), dict(
        regions=len(variant.regions), replaced_commands=changed, replaced_extrusion_mm=native_mm,
        generated_extrusions=generated_roads, generated_extrusion_mm=deposited_mm,
        generated_travels=generated_travels, generated_travel_mm=travel_mm,
        volume_delta_mm3=volume_delta, filament_delta_mm=deltas, line_ranges=ranges,
    )


def _motion_state(m):
    return (
        m.command, m.feature, m.layer, m.tool, m.relative_e, m.writable,
        m.center, m.fan, m.temperature, m.axis_limits, m.accelerations, m.known_e,
    )


def verify_replay(native, edited, ranges, variant=None, config=None):
    """Independently compare every protected motion, including G0, arcs, retracts and wipes."""
    from itertools import zip_longest

    if variant is not None:
        moves = iter(edited)
        m = next(moves, None)
        for r, (_, _, lo, hi) in zip(sorted(variant.regions, key=lambda r: r.moves[0].line), ranges, strict=True):
            while m is not None and m.line < lo:
                m = next(moves, None)
            r0 = r.moves[0]
            fan = float(f"{r.fan:g}") if r.fan is not None else r0.fan
            temp = float(f"{r.temperature:g}") if r.temperature is not None else r0.temperature
            area = _filament_area(config, r0.tool) if config is not None else 0.0
            for stroke in r.strokes:
                role = stroke.feature or r0.feature
                is_road = bool(stroke.filament and stroke.operation == "move")
                if (m is None or m.line >= hi or m.command != "G1"
                        or math.dist(m.end[:3], stroke.xyz) > 1e-6
                        or abs(m.end[3] - m.start[3] - stroke.filament) > 2e-7
                        or abs(m.feed - stroke.speed) > 1e-6
                        or m.tool != r0.tool
                        or m.layer != r0.layer
                        or m.relative_e != r0.relative_e
                        or (is_road and m.feature != role)
                        or m.fan != fan or m.temperature != temp):
                    raise ValueError("replayed deposition differs from the generated road")
                if is_road and config is not None:
                    width = bead_width(
                        round(stroke.filament, 10) * area, math.dist(m.end[:2], m.start[:2]),
                        m.end[2] - m.start[2], stroke.height, role == "Bridge",
                    )
                    height = width if role == "Bridge" else stroke.height
                    if abs(m.width - width) > 1.1e-5 or abs(m.height - height) > 1e-6:
                        raise ValueError("replayed bead dimensions differ from the scheduled road")
                m = next(moves, None)
            if m is not None and m.line < hi:
                raise ValueError("unplanned motion inside replacement region")

    def outside(moves, spans):
        spans = iter(spans)
        lo, hi = next(spans, (math.inf, math.inf))
        for m in moves:
            while m.line >= hi:
                lo, hi = next(spans, (math.inf, math.inf))
            if m.line < lo:
                yield m

    before = outside(native, ((a, b) for a, b, _, _ in ranges))
    after = outside(edited, ((c, d) for _, _, c, d in ranges))
    for u, v in zip_longest(before, after):
        if (u is None or v is None or _motion_state(u) != _motion_state(v)
                or max(abs(x - y) for x, y in zip(
                    (*u.start, *u.end, u.feed, u.height, u.width),
                    (*v.start, *v.end, v.feed, v.height, v.width),
                )) > 2e-6):
            raise ValueError("replacement changed protected motion, retraction or modal state")


def replay_variant(data, space, variant, path, model):
    """Replay an edited toolpath and update its time and filament estimates."""
    from . import inner_walls, sliced_package
    from .gcode import WallTrace, analyze
    raw, changes = apply(data, variant, space)
    path.write_bytes(raw)
    clock, sequence = WallTrace(), []
    a = analyze(path, track_deposition=True, wall_trace=clock, path_trace=sequence)
    verify_replay(space.trace, sequence, changes["line_ranges"], variant, a.config)
    final = inner_walls.update_estimates(raw, a, clock)
    final, measured = sliced_package.replacement_material(final, space.source, a, model, changes["filament_delta_mm"])
    path.write_bytes(final)
    return final, measured, a, sequence, changes
