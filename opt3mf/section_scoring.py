"""Relative section capacity from sliced material, in the original part frame."""

from array import array
import json
import math
from collections import defaultdict
from statistics import fmean, median

from .runtime import timed
from .gcode import extrusion_width, road_z
from .geometry import _slice_loops, mat_vec
from .quality import SOLID, _segment_distance

try:
    from ._section import integrate
except ImportError:
    integrate = None

try:
    from . import _contacts
except ImportError:
    _contacts = None

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
Z_CONTACT_MM = 0.001  # Mirrored in _contacts.cpp: absorbs adaptive G-code Z rounding.
PART = frozenset((*SOLID, "Sparse infill"))
BUILD = PART | {"Ironing", "Support", "Support interface", "Support transition", "Support ironing",
                "Skirt", "Brim", "Prime tower", "Flush", "Multiple"}
AXES = "xyz"


def load_cases(path, input_sha, spans):
    if path.exists():
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or data.get("input_sha256") != input_sha:
            raise ValueError("load declaration does not match the input SHA-256")
        cases = data.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ValueError("expected a nonempty array of declared load cases")
        source = "declared"
    else:
        axis = max(AXES, key=lambda a: spans.get(a, 0))
        cases = [{"kind": "tension", "axis": axis},
                 *({"kind": "bending", "axis": axis, "depth": d} for d in AXES if d != axis),
                 {"kind": "torsion", "axis": axis},
                 *({"kind": "bending", "axis": a, "depth": d}
                   for a in AXES if a != axis for d in AXES if d != a)]
        source = "assumed"
    for case in cases:
        if isinstance(case, dict) and "depth" in case and case.get("kind") != "bending":
            raise ValueError("only bending load cases accept depth")
        if (not isinstance(case, dict) or case.get("kind") not in ("tension", "bending", "torsion")
                or case.get("axis") not in tuple(AXES)
                or (case["kind"] == "bending" and case.get("depth") not in [d for d in AXES if d != case["axis"]])):
            raise ValueError("invalid load case (kind, axis, or bending depth)")
        if "fixture_planes_mm" in case:
            planes = case["fixture_planes_mm"]
            try:
                if not isinstance(planes, list) or len(planes) != 2 or not all(type(v) in (int, float) for v in planes):
                    raise ValueError
                first, last = map(float, planes)
                if not first < last or not math.isfinite(last - first):
                    raise ValueError
            except (ValueError, OverflowError):
                raise ValueError("fixture_planes_mm requires two finite increasing coordinates") from None
    return cases, source


def round_shaft(mesh, axis):
    """Recognize coaxial, near-circular sections for the polar modulus estimate."""
    k = AXES.index(axis)
    uv = ((k + 1) % 3, (k + 2) % 3, k)
    if not mesh:
        return False
    bounds = [(min(a[k], b[k], c[k]), max(a[k], b[k], c[k])) for a, b, c in mesh]
    lo_z = min(lo for lo, _ in bounds)
    span_z = max(hi for _, hi in bounds) - lo_z
    if span_z <= 0:
        return False
    center = None
    for fraction in (0.2, 0.4, 0.6, 0.8):
        z = lo_z + fraction * span_z
        turned = [tuple(tuple(p[j] for j in uv) for p in tri)
                  for tri, (lo, hi) in zip(mesh, bounds) if lo <= z < hi]
        rings = _slice_loops(turned, z)
        if not 1 <= len(rings) <= 2:
            return False
        for ring in rings:
            if center is None:
                x, y = zip(*ring)
                center = ((max(x) + min(x)) / 2, (max(y) + min(y)) / 2)
            radii = [math.dist(p, center) for p in ring]
            edges = list(zip(ring, ring[1:] + ring[:1]))
            perim = sum(math.dist(a, b) for a, b in edges)
            twice_area = abs(sum(a[0] * b[1] - a[1] * b[0] for a, b in edges))
            if not perim or min(radii) < 0.95 * max(radii) or 2 * math.pi * twice_area / perim**2 < 0.97:
                return False
    return True


def _contact_groups(roads):
    """Connected components of finite XY road footprints with overlapping Z intervals."""
    if _contacts is not None:
        groups = _contacts.groups(roads, _segment_distance)
        if groups is not NotImplemented:
            return groups
    roots, components = list(range(len(roads))), len(roads)

    def root(i):
        while i != roots[i]:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for i in range(1, len(roads)):
        prev, road = roads[i - 1], roads[i]
        if prev[2] == road[0] and prev[3] == road[1] and prev[4] <= road[5] + Z_CONTACT_MM and prev[5] >= road[4] - Z_CONTACT_MM:
            roots[i] = roots[i - 1]; components -= 1

    strokes, cells, bounds = roots.copy(), defaultdict(dict), []
    for i, (x, y, u, v, bottom, top, w, _) in enumerate(roads):
        if components == 1:
            break
        count = max(1, math.ceil(max(abs(u - x), abs(v - y)) / 3)) if x != u and y != v else 1
        r = w / 2
        left, right, front, back = min(x, u) - r, max(x, u) + r, min(y, v) - r, max(y, v) + r
        bounds.append((left, right, front, back))
        left, right, front, back = left - 1e-8, right + 1e-8, front - 1e-8, back + 1e-8
        z_cells = range(math.floor((bottom - Z_CONTACT_MM) / 0.4), math.floor((top + Z_CONTACT_MM) / 0.4) + 1)
        occupied = set()
        for k in range(count):
            ax, ay = x + (u - x) * k / count, y + (v - y) * k / count
            bx, by = x + (u - x) * (k + 1) / count, y + (v - y) * (k + 1) / count
            for cx in range(math.floor((min(ax, bx) - r) / 3), math.floor((max(ax, bx) + r) / 3) + 1):
                for cy in range(math.floor((min(ay, by) - r) / 3), math.floor((max(ay, by) + r) / 3) + 1):
                    occupied.update((cx, cy, cz) for cz in z_cells)
        current, stroke = root(i), strokes[i]
        for cell in occupied:
            nearby = cells[cell]
            for other_stroke, indices in nearby.items():
                other = root(other_stroke)
                if current == other:
                    continue
                for j in indices:
                    ax, ay, bx, by, low, high, width, _ = roads[j]
                    l, r_, f, b = bounds[j]
                    if (low <= top + Z_CONTACT_MM and high >= bottom - Z_CONTACT_MM
                            and l <= right and r_ >= left and f <= back and b >= front
                            and _segment_distance(x, y, u, v, ax, ay, bx, by) <= (width + w) / 2):
                        roots[current] = current = other; components -= 1
                        break
            nearby.setdefault(stroke, []).append(i)
    return [root(i) for i in range(len(roads))]


def _section_bins(spanning, axis, depths, start, step, count, inertias=None):
    """Bin areas, section moduli and second moments for every spanning group."""
    areas, moduli = array("d", [0.0]) * count, {d: [0.0] * count for d in depths}
    for group in spanning:
        if integrate:
            raw = array("d", [0, 0, 0, math.inf, -math.inf]) * (len(depths) * count)
            integrate(group, axis, *depths, start, step, areas, raw)
            it = iter(raw)
            moments = {d: [tuple(next(it) for _ in range(5)) for _ in range(count)] for d in depths}
        else:
            moments = {d: [[0.0, 0.0, 0.0, math.inf, -math.inf] for _ in range(count)] for d in depths}
            for p, q, volume, extent, inertia in group:
                if p[axis] > q[axis]:
                    p, q = q, p
                left, right = p[axis] - extent[axis], q[axis] + extent[axis]
                span = right - left
                if span <= 0 or right <= start or left >= start + step * count:
                    continue
                for j in range(max(0, math.floor((left - start) / step)), min(count, math.ceil((right - start) / step))):
                    a, b = max(0.0, (start + j * step - left) / span), min(1.0, (start + (j + 1) * step - left) / span)
                    area = volume * (b - a) / step
                    if area <= 0:
                        continue
                    areas[j] += area
                    for d in depths:
                        u, v = p[d] + a * (q[d] - p[d]), p[d] + b * (q[d] - p[d])
                        m = moments[d][j]
                        m[0] += area; m[1] += area * (u + v) / 2
                        m[2] += area * ((u * u + u * v + v * v) / 3 + inertia[d])
                        m[3] = min(m[3], u - extent[d], v - extent[d])
                        m[4] = max(m[4], u + extent[d], v + extent[d])
        for d in depths:
            for j, (area, first, second, lo, hi) in enumerate(moments[d]):
                if area > 0:
                    center = first / area
                    arm = max(hi - center, center - lo)
                    if arm > 0:
                        moment = max(0.0, second - first * center)
                        moduli[d][j] += moment / arm
                        if inertias is not None:
                            inertias[d][j] += moment
    return {("tension", None): areas, **{("bending", AXES[d]): moduli[d] for d in depths},
            ("torsion", None): [a + b for a, b in zip(*moduli.values())]}


def anchor_fixtures(cases, mesh):
    missing = [c for c in cases if "fixture_planes_mm" not in c]
    for axis in {c["axis"] for c in missing}:
        coords = [p[AXES.index(axis)] for tri in mesh for p in tri]
        lo, hi = min(coords), max(coords)
        band = (hi - lo) / 8
        for c in missing:
            if c["axis"] == axis:
                c["fixture_planes_mm"] = [lo + band, hi - band]


def prepare_load_cases(path, input_sha, spans, *, mesh=None):
    cases, source = load_cases(path, input_sha, spans)
    if mesh is not None:
        anchor_fixtures(cases, mesh)
    for c in cases:
        if c["kind"] == "torsion":
            c["round_shaft"] = mesh is not None and round_shaft(mesh, c["axis"])
    return cases, source


def _project_roads(roads, center_heights, contacts, rotation, offset):
    inverse = tuple(zip(*rotation))
    unrotated, groups = inverse == IDENTITY, defaultdict(list)
    for i, group in enumerate(contacts):
        x, y, u, v, _, _, _, volume = roads[i]
        p_z, q_z, h = center_heights[i]
        roads[i] = center_heights[i] = None
        length = math.hypot(u - x, v - y)
        w = volume / (length * h)
        p, q = (x + offset[0], y + offset[1], p_z + offset[2]), (u + offset[0], v + offset[1], q_z + offset[2])
        nx, ny = (y - v) / length * w, (u - x) / length * w
        if unrotated:
            extent, inertia = (abs(nx) / 2, abs(ny) / 2, h / 2), (nx * nx / 12, ny * ny / 12, h * h / 12)
        else:
            p, q = mat_vec(inverse, p), mat_vec(inverse, q)
            normal, vertical = mat_vec(inverse, (nx, ny, 0)), mat_vec(inverse, (0, 0, h))
            extent = tuple((abs(n) + abs(z)) / 2 for n, z in zip(normal, vertical))
            inertia = tuple((n * n + z * z) / 12 for n, z in zip(normal, vertical))
        groups[group].append((p, q, volume, extent, inertia))
    return groups


def _spans_fixtures(group, axis, start, end):
    low = high = False
    for p, q, _, extent, _ in group:
        low = low or min(p[axis], q[axis]) - extent[axis] <= start
        high = high or max(p[axis], q[axis]) + extent[axis] >= end
        if low and high:
            return True
    return False


def part_roads(gcode):
    """Deposited part roads in bed coordinates.

    Each road is ``(x, y, u, v, low_z, high_z, width, volume)``; a road that
    changes height is split into the segments the section bins integrate.
    """
    roads, center_heights = [], []
    for i, feature in enumerate(gcode.feat):
        if gcode.features[feature] not in PART:
            continue
        x, y, u, v = gcode.x0[i], gcode.y0[i], gcode.x1[i], gcode.y1[i]
        length, h, vol = math.hypot(u - x, v - y), gcode.height[i], gcode.volume[i]
        if min(h, length, vol) <= 0:
            continue
        low_z, high_z = road_z(gcode, i)
        width = extrusion_width(gcode, i)
        if low_z == high_z:
            roads.append((x, y, u, v, low_z - h, high_z, width, vol))
            center_heights.append((low_z - h / 2, high_z - h / 2, h))
            continue
        n = max(1, math.ceil(abs(high_z - low_z) / (h * 0.2)))
        for j in range(n):
            f, end = j / n, (j + 1) / n
            z0, z1 = low_z + (high_z - low_z) * f, low_z + (high_z - low_z) * end
            roads.append((x + (u - x) * f, y + (v - y) * f, x + (u - x) * end, y + (v - y) * end,
                          max(z0, z1) - h, min(z0, z1), width, vol / n))
            center_heights.append((z0 - h / 2, z1 - h / 2, h))
    return roads, center_heights


@timed("structural_sections_s")
def section_proxies(gcode, cases, rotation=IDENTITY, offset=(0, 0, 0), *, bending_compliance=None):
    """Weakest connected sections between opposing fixture bands."""
    if bending_compliance is not None:
        bending_compliance[:] = [None] * len(cases)
    roads, center_heights = part_roads(gcode)
    if not roads:
        return [None] * len(cases)

    resolution = median(high - low for _, _, _, _, low, high, _, _ in roads)
    groups = _project_roads(roads, center_heights, _contact_groups(roads), rotation, offset)
    values, compliances, fixtures = {}, {}, defaultdict(set)
    for c in cases:
        if c["kind"] != "torsion" or c.get("round_shaft"):
            fixtures[AXES.index(c["axis"]), *c["fixture_planes_mm"]].add((c["kind"], c.get("depth")))
    for (axis, start, end), requested in fixtures.items():
        if end <= start:
            continue
        count = max(1, math.ceil((end - start) / resolution))
        step, depths = (end - start) / count, [d for d in range(3) if d != axis]
        spanning = [g for g in groups.values() if _spans_fixtures(g, axis, start + 1e-7, end - 1e-7)]
        inertias = ({d: [0.0] * count for d in depths}
                    if bending_compliance is not None and len(spanning) == 1
                    and any(kind == "bending" for kind, _ in requested) else None)
        coarse, fine = _section_bins(spanning, axis, depths, start, step, count, inertias), {}
        for kind, depth in requested:
            profile = coarse[kind, depth]
            j = min(range(count), key=profile.__getitem__)
            if j not in fine:
                fine[j] = _section_bins(spanning, axis, depths, start + j * step, step / 4, 4)
            values[axis, start, end, kind, depth] = min(profile[j], *fine[j][kind, depth])
            if inertias is not None and kind == "bending":
                moments = inertias[AXES.index(depth)]
                if all(v > 0 for v in moments):
                    # Integrate M²/I for a unit transverse force at the far fixture, with E=1.
                    compliances[axis, start, end, depth] = sum(
                        ((end - start - (i + 0.5) * step) ** 2 + step ** 2 / 12) * step / value
                        for i, value in enumerate(moments))
    if bending_compliance is not None:
        for i, c in enumerate(cases):
            if c["kind"] == "bending":
                bending_compliance[i] = compliances.get((AXES.index(c["axis"]), *c["fixture_planes_mm"], c["depth"]))
    return [values.get((AXES.index(c["axis"]), *c["fixture_planes_mm"], c["kind"], c.get("depth")))
            if c["kind"] != "torsion" or c.get("round_shaft") else None for c in cases]


def check_load_paths(parent, candidate):
    def check(before, after, placement=""):
        for i, value in enumerate(before):
            if value is None or not math.isfinite(value) or value <= 0:
                continue
            measured = after[i] if i < len(after) else None
            loc = f"{placement} load case {i + 1}"
            if measured == 0:
                raise ValueError(f"modified deposition disconnected a parent fixture load path:{loc}")
            if measured is None or not math.isfinite(measured) or measured < 0:
                raise ValueError(f"modified deposition lost parent capacity evidence:{loc}")

    parents = (parent.get("deposited_capacity") or {}).get("by_object")
    if parents:
        children = (candidate.get("deposited_capacity") or {}).get("by_object", {})
        for oid, piece in parents.items():
            child = children.get(oid, {})
            check(piece["sections"], child.get("sections") or () if piece.get("load_cases") == child.get("load_cases") else (),
                  f" placement {oid},")
    else:
        check(parent["sections"], candidate.get("sections") or ())


def rank(control, candidate):
    speed = (control["replay_s"] + control.get("wasted_time_per_success_s", 0)) / (
        candidate["replay_s"] + candidate.get("wasted_time_per_success_s", 0))
    ratios = [v / b if b is not None and b > 0 and v is not None else None
              for b, v in zip(control["sections"], candidate["sections"], strict=True)]
    known = [r for r in ratios if r is not None]
    utility = lambda unk: (min(vs := [math.sqrt(speed * (unk if r is None else r)) for r in ratios]) + fmean(vs)) / 2
    return {
        "score": utility(1.0), "capacity_ratios": ratios, "weakest_capacity_ratio": min(known, default=None),
        "speedup": speed, "structural_evidence": "section proxy" if known else "UNKNOWN",
        "physical_strength": "UNKNOWN", "print_yield": "UNKNOWN",
        "unknown_cases": [i for i, r in enumerate(ratios) if r is None],
        "ranking_basis": "neutral only for unknown cases; physical capacity unmeasured",
        "unknown_capacity_sensitivity": {str(a): utility(a) for a in (0.6, 1.0, 1.4)},
        "break_even_capacity_at_equal_yield": candidate["replay_s"] / control["replay_s"],
    }
