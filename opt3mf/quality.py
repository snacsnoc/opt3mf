from __future__ import annotations

import hashlib
import json
import math
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate

from .gcode import PART_ROLES, _first, extrusion_width
from .runtime import count, run_stats

try:
    import cython
except ImportError:
    from types import SimpleNamespace
    cython = SimpleNamespace(compiled=False)

if not cython.compiled:
    from math import floor as _cell_index

VERSION = 17
CELL, SAMPLE, REACH, OVERHANG, SLOPED, TOP_DEPTH, TOP_THIN_SHARE, VERTICAL = 1.0, 2.0, 3.0, 0.25, 0.1, 3.0, 0.10, 0.005
ACROSS = (-0.4, -0.2, 0.0, 0.2, 0.4)
WALLS = ("Outer wall", "Overhang wall")
SOLID = (*WALLS, "Inner wall", "Internal solid infill", "Bridge", "Top surface", "Bottom surface",
         "Gap infill", "Floating vertical shell")
ASPECTS = ("slopes", "walls", "air", "top", "bottom")
OVERHANG_CLASSES = ("25-50", "50-75", "75-100")
LIMIT_SHARE, MAX_QUALITY_CREDIT = 0.01, 1.5


def _as_float(value, default: float) -> float:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    try:
        text = "" if value is None else str(value).strip().rstrip("%")
        return float(text) if text else default
    except (TypeError, ValueError):
        return default


def _as_int(value, default: int) -> int:
    try:
        return int(_as_float(value, float(default)))
    except (TypeError, ValueError):
        return default


def _pos(mapping: dict, key: str, default: float) -> float:
    v = _as_float(mapping.get(key), default)
    return v if v > 0 else default


def _section_inertia(settings: dict, w: float, d: float, h: float) -> float:
    outer = _pos(settings, "outer_wall_line_width", 0.42)
    inner = _pos(settings, "inner_wall_line_width", outer)
    walls = max(0, _as_int(settings.get("wall_loops"), 2))
    band = outer + (walls - 1) * inner if walls else 0.0
    lh = _pos(settings, "layer_height", 0.2)
    shells = sum(max(_as_float(settings.get(f"{s}_shell_thickness"), 0),
                     _as_int(settings.get(f"{s}_shell_layers"), 3) * lh) for s in ("top", "bottom"))
    solid_fraction = min(1.0, max(0.0, shells / h))
    infill = min(1.0, max(0.0, _as_float(settings.get("sparse_infill_density"), 20.0) / 100.0))
    return w * d**3 / 12 - (1 - solid_fraction) * (1 - infill) * max(0.0, w - 2 * band) * max(0.0, d - 2 * band)**3 / 12


def stiffness_index(settings: dict, bbox: dict | None = None) -> float:
    """Relative bending-stiffness index for print settings (weaker axis governs)."""
    w, d, h = (_pos(bbox or {}, k, 20.0) for k in ("width", "depth", "height"))
    return min(_section_inertia(settings, w, d, h), _section_inertia(settings, d, w, h))


def stiffness_ratio(cur_settings: dict, base_settings: dict, bbox: dict | None = None) -> float:
    """Stiffness of `cur_settings` relative to `base_settings`, as a percentage."""
    base = stiffness_index(base_settings, bbox)
    return 100.0 if base <= 0 else 100.0 * stiffness_index(cur_settings, bbox) / base


def structural_volumes(gcode) -> dict[str, float]:
    """Extruded volume in structural toolpaths, keyed by slicer feature."""
    volumes = dict.fromkeys(("Outer wall", "Inner wall", "Top surface", "Bottom surface",
                             "Sparse infill", "Internal solid infill", "Gap infill", "Bridge"), 0.0)
    for feature, volume in zip(gcode.feat, gcode.volume):
        name = gcode.features[feature]
        if name in volumes:
            volumes[name] += volume
    return volumes


class _Grid:
    __slots__ = ("cells", "a", "radius", "widths", "x0", "y0", "x1", "y1")

    def __init__(self, a, segs, *, deposited=False):
        self.a, self.cells, self.widths, self.radius = a, {}, ({} if deposited else None), 0.0
        self.x0, self.y0, self.x1, self.y1 = a.x0, a.y0, a.x1, a.y1
        for i in segs:
            self.add(i)

    def add(self, i: int) -> None:
        size = CELL
        a, cells = self.a, self.cells
        x0s, y0s, x1s, y1s = self.x0, self.y0, self.x1, self.y1
        width = a.width[i]
        if self.widths is not None:
            width = self.widths[i] = extrusion_width(a, i)
        self.radius = max(self.radius, width / 2)
        x0, y0, x1, y1 = x0s[i], y0s[i], x1s[i], y1s[i]
        cx0, cx1 = _cell_index(min(x0, x1) / size), _cell_index(max(x0, x1) / size)
        cy0, cy1 = _cell_index(min(y0, y1) / size), _cell_index(max(y0, y1) / size)
        if cx0 == cx1 or cy0 == cy1 or (cx1 - cx0 + 1) * (cy1 - cy0 + 1) <= 4:
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    cells.setdefault((cx, cy), []).append(i)
            return
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        slope = (y1 - y0) / (x1 - x0)
        entry_y = y0
        for cx in range(cx0, cx1 + 1):
            exit_y = y1 if cx == cx1 else y0 + ((cx + 1) * size - x0) * slope
            for cy in range(_cell_index(min(entry_y, exit_y) / size), _cell_index(max(entry_y, exit_y) / size) + 1):
                cells.setdefault((cx, cy), []).append(i)
            entry_y = exit_y

    def nearest(self, px: float, py: float, reach: float):
        size = CELL
        x0s, y0s, x1s, y1s, cells = self.x0, self.y0, self.x1, self.y1, self.cells
        cx, cy = _cell_index(px / size), _cell_index(py / size)
        edge = min(px - cx * size, (cx + 1) * size - px, py - cy * size, (cy + 1) * size - py)
        best, bx, by = math.inf, 0.0, 0.0
        for r in range(int(math.ceil(reach / size)) + 1):
            if r and best <= (r - 1) * size + edge:
                break
            for dx in range(-r, r + 1):
                for dy in ((-r, r) if abs(dx) != r else range(-r, r + 1)):
                    for i in cells.get((cx + dx, cy + dy), ()):
                        x0, y0 = x0s[i], y0s[i]
                        vx, vy = x1s[i] - x0, y1s[i] - y0
                        l2 = vx * vx + vy * vy
                        t = 0.0 if l2 == 0 else ((px - x0) * vx + (py - y0) * vy) / l2
                        t = 0.0 if t < 0 else 1.0 if t > 1 else t
                        qx, qy = x0 + t * vx, y0 + t * vy
                        d = math.hypot(px - qx, py - qy)
                        if d < best:
                            best, bx, by = d, qx, qy
        return (best, bx, by) if best <= reach else None

    def within(self, px: float, py: float, r: float) -> bool:
        size = CELL
        x0s, y0s, x1s, y1s, cells = self.x0, self.y0, self.x1, self.y1, self.cells
        r2 = r * r
        for cx in range(_cell_index((px - r) / size), _cell_index((px + r) / size) + 1):
            for cy in range(_cell_index((py - r) / size), _cell_index((py + r) / size) + 1):
                for i in cells.get((cx, cy), ()):
                    x0, y0 = x0s[i], y0s[i]
                    vx, vy = x1s[i] - x0, y1s[i] - y0
                    l2 = vx * vx + vy * vy
                    t = 0.0 if l2 == 0 else ((px - x0) * vx + (py - y0) * vy) / l2
                    t = 0.0 if t < 0 else 1.0 if t > 1 else t
                    ex, ey = px - x0 - t * vx, py - y0 - t * vy
                    if ex * ex + ey * ey <= r2:
                        return True
        return False

    def occupied(self, px: float, py: float, overlap: float = 0.0) -> bool:
        size = CELL
        a, x0s, y0s, x1s, y1s, radius = self.a, self.x0, self.y0, self.x1, self.y1, self.radius + overlap
        for cx in range(_cell_index((px - radius) / size), _cell_index((px + radius) / size) + 1):
            for cy in range(_cell_index((py - radius) / size), _cell_index((py + radius) / size) + 1):
                for i in self.cells.get((cx, cy), ()):
                    half_width = (a.width[i] if self.widths is None else self.widths[i]) / 2
                    if half_width > 0 and _point_segment(px, py, x0s[i], y0s[i], x1s[i], y1s[i]) <= half_width + overlap:
                        return True
        return False


def _road_samples(a, i):
    x0, y0 = a.x0[i], a.y0[i]
    dx, dy = a.x1[i] - x0, a.y1[i] - y0
    length = math.hypot(dx, dy)
    if not length:
        return 0.0, 0, ()
    n = max(1, math.ceil(length / SAMPLE))
    return length, n, ((x0 + dx * (s + 0.5) / n, y0 + dy * (s + 0.5) / n) for s in range(n))


def solid_backing(a, *, limits=None, failed_bridge_layer=None, split_bridge_ends=False):
    """Measure unbacked runs, stopping once a publication limit is exceeded."""
    solid = set(SOLID)
    part, supports, targets = defaultdict(list), defaultdict(list), defaultdict(list)
    gap = max(0.0, _first(a.config, "support_top_z_distance"))
    for i, feature in enumerate(a.feat):
        role = a.features[feature]
        if a.volume[i] <= 0 or abs(a.z0[i] - a.z1[i]) > 0.002:
            continue
        z = round(a.z1[i], 3)
        if role.startswith("Support"):
            supports[z].append(i)
        elif role in PART_ROLES or role in solid or role == "Brim":
            part[z].append(i)
            if role in solid:
                targets[z].append(i)

    zs, support_zs = sorted(part), sorted(supports)

    @lru_cache(maxsize=8)
    def lower_grid(bottom):
        # Support can end short of the underside by the configured air gap.
        grid = _Grid(a, [], deposited=True)
        for heights, roads, allowance in ((zs, part, 0.0), (support_zs, supports, gap)):
            start = bisect_left(heights, bottom - allowance - 0.002)
            end = bisect_right(heights, bottom + 0.002)
            for z in heights[start:end]:
                for i in roads[z]:
                    grid.add(i)
        return grid

    longest = [0.0] * (3 if split_bridge_ends else 2)
    for z, layer in targets.items():
        lateral = _Grid(a, [], deposited=True)
        j = 0
        while j < len(layer):
            start = j
            i = layer[start]
            bottom = round(z - a.height[i], 3)
            j += 1
            while j < len(layer):
                k, prev = layer[j], layer[j - 1]
                if (k != prev + 1 or a.feat[k] != a.feat[i] or abs(a.height[k] - a.height[i]) > 0.002
                        or math.hypot(a.x1[prev] - a.x0[k], a.y1[prev] - a.y0[k]) > 0.001):
                    break
                j += 1
            run = layer[start:j]
            lower = lower_grid(bottom)

            def backed(k, x, y):
                width = extrusion_width(a, k)
                return lower.occupied(x, y, width / 4) or lateral.occupied(x, y, width * 0.45)

            last = run[-1]
            span = worst = 0
            category = 0
            if bottom > 0.002:
                if a.features[a.feat[i]] == "Bridge" and backed(i, a.x0[i], a.y0[i]):
                    if backed(last, a.x1[last], a.y1[last]):
                        category = 1
                    elif split_bridge_ends:
                        category = 2
                ends = list(accumulate(math.hypot(a.x1[k] - a.x0[k], a.y1[k] - a.y0[k]) for k in run))
                if ends[-1] <= 0:
                    continue
                samples = max(1, math.ceil(ends[-1] / 0.25 - 1e-9))
                step = ends[-1] / samples
                for s in range(samples):
                    mid = (s + 0.5) * step
                    piece = bisect_left(ends, mid)
                    k = run[piece]
                    lo = ends[piece - 1] if piece else 0.0
                    t = (mid - lo) / (ends[piece] - lo)
                    x = a.x0[k] + t * (a.x1[k] - a.x0[k])
                    y = a.y0[k] + t * (a.y1[k] - a.y0[k])
                    span = 0 if backed(k, x, y) else span + 1
                    worst = max(worst, span)
                longest[category] = max(longest[category], worst * step)
                if limits is not None and longest[category] > limits[category]:
                    if (category and failed_bridge_layer is not None
                            and 0 < (height := a.layers[a.layer[i]].get("h") or 0) < math.inf):
                        failed_bridge_layer.append((z, height, i, last))
                    break
            # A road can back its neighbors only after its own backing is established.
            if category == 1 or not worst:
                for k in run:
                    lateral.add(k)
        if limits is not None and any(length > limit for length, limit in zip(longest, limits)):
            break
    return tuple(longest)


class BottomShell:
    """Sample the contiguous solid footprint above a floor at shared plate coordinates."""

    def __init__(self, a, depth, offset=(0., 0.)):
        self.a, self.depth, self.offset = a, depth, offset
        self.height = a.layer_heights()
        self.order = sorted(range(len(a.layers)), key=lambda i: a.layers[i]["z"])
        self.tops = [a.layers[i]["z"] for i in self.order]
        self.roads, self.floors, self.grids = {}, [], {}
        for i, layer in enumerate(a.layer):
            feature = a.features[a.feat[i]]
            if feature in SOLID:
                self.roads.setdefault(layer, []).append(i)
                if feature == "Bottom surface":
                    self.floors.append(i)

    def samples(self):
        a, (ox, oy) = self.a, self.offset
        for i in self.floors:
            length, _, pts = _road_samples(a, i)
            if length:
                z = round(a.layers[a.layer[i]]["z"] - self.height[a.layer[i]], 5)
                for px, py in pts:
                    yield (px + ox, py + oy, z)

    def thickness(self, x, y, bottom):
        x, y, thickness = x - self.offset[0], y - self.offset[1], 0.0
        for j in range(bisect_right(self.tops, bottom + 0.005), len(self.order)):
            layer, top = self.order[j], self.tops[j]
            if top - self.height[layer] > bottom + thickness + 0.005:
                break
            if layer not in self.grids:
                self.grids[layer] = _Grid(self.a, self.roads.get(layer, ()), deposited=True)
            if self.grids[layer].occupied(x, y):
                thickness = max(thickness, top - bottom)
                if thickness >= self.depth:
                    break
        return thickness


def bottom_shell_defect(stock, candidate, minimum, *, offsets=((0., 0.), (0., 0.)), reference=None):
    """Compare both sets of floor samples at the same coordinates and elevation."""
    if minimum <= 0:
        return None
    before = reference if reference is not None else BottomShell(stock, minimum, offsets[0])
    after = BottomShell(candidate, minimum, offsets[1])
    wall = {"Inner wall", "Outer wall"}
    for samples in (before.samples(), after.samples()):
        for x, y, z in samples:
            observed = after.thickness(x, y, z)
            if observed + 0.005 >= minimum:
                continue
            required = min(before.thickness(x, y, z), minimum)
            if observed + 0.005 >= required:
                continue
            idx, kind = bisect_right(after.tops, z + observed + 0.005), "bottom thickness"
            if idx < len(after.order) and after.tops[idx] - after.height[after.order[idx]] <= z + observed + 0.005:
                rows = after.roads.get(after.order[idx], ())
                px, py = x - after.offset[0], y - after.offset[1]
                reach = _first(candidate.config, "nozzle_diameter", 0.4)
                nw = _Grid(candidate, (i for i in rows if candidate.features[candidate.feat[i]] in wall), deposited=True)
                nf = _Grid(candidate, (i for i in rows if candidate.features[candidate.feat[i]] not in wall), deposited=True)
                if nw.nearest(px, py, reach + nw.radius) and nf.nearest(px, py, reach + nf.radius):
                    kind = "wall/infill coverage gap"
            upper = after.tops[min(bisect_right(after.tops, z + required - 0.005), len(after.tops) - 1)] if after.tops else z
            return dict(kind=kind, point_mm=(x, y, z), observed_mm=observed, required_mm=required,
                        range_mm=(max(0, z), round(upper, 4)),
                        message=f"bottom shell at ({x:.3f}, {y:.3f}, {z:.3f}) mm measures {observed:.3f} mm against {required:.3f} mm")
    return None


def _point_segment(px, py, x0, y0, x1, y1) -> float:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((px - x0) * vx + (py - y0) * vy) / l2))
    return math.hypot(px - x0 - t * vx, py - y0 - t * vy)


def _segment_distance(ax, ay, bx, by, cx, cy, dx, dy) -> float:
    side = lambda px, py, qx, qy, rx, ry: (qx - px) * (ry - py) - (qy - py) * (rx - px)
    d1, d2 = side(cx, cy, dx, dy, ax, ay), side(cx, cy, dx, dy, bx, by)
    d3, d4 = side(ax, ay, bx, by, cx, cy), side(ax, ay, bx, by, dx, dy)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 and d2 and d3 and d4:
        return 0.0
    return min(_point_segment(ax, ay, cx, cy, dx, dy), _point_segment(bx, by, cx, cy, dx, dy),
               _point_segment(cx, cy, ax, ay, bx, by), _point_segment(dx, dy, ax, ay, bx, by))


def _median(pairs: list[tuple[float, float]]):
    total = sum(w for _, w in pairs)
    if not total:
        return None
    acc = 0.0
    for v, w in sorted(pairs):
        acc += w
        if acc >= total / 2:
            return v
    return pairs[-1][0]


def _key(a, i) -> tuple:
    return (round(a.x0[i], 2), round(a.y0[i], 2), round(a.x1[i], 2), round(a.y1[i], 2))


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def measure(a, trace=None, *, shell_depth_mm: float = TOP_DEPTH, classification=None, shell_sample=None) -> dict:
    """Measure the five quality aspects of a gcode.Analysis, with surface areas (mm²)."""
    shell_depth_mm = max(TOP_DEPTH, shell_depth_mm)
    ids = {name: i for i, name in enumerate(a.features)}
    pick = lambda names: {ids[n] for n in names if n in ids}
    wall_f, ovh_f, bridge_f = pick(WALLS), pick(("Overhang wall",)), pick(("Bridge",))
    top_f, bottom_f, solid_f = pick(("Top surface",)), pick(("Bottom surface",)), pick(SOLID)

    n_layers = len(a.layers)
    by_layer: list[list[int]] = [[] for _ in range(n_layers)]
    bottom_layers = set()
    for i, layer in enumerate(a.layer):
        by_layer[layer].append(i)
        if a.feat[i] in bottom_f:
            bottom_layers.add(layer)
    z, step = [l["z"] for l in a.layers], a.layer_heights()

    if classification is not None:
        for name in ("walls", "top", "air", *OVERHANG_CLASSES, "bridges"):
            classification[name] = (array("I"), array("d"), array("d"))

    def remember(name, i, part, length):
        if classification is not None:
            idx, pts, lns = classification[name]
            idx.append(i); pts.append(part); lns.append(length)

    slope_area = slope_cusp = side_area = wall_len = wall_t = wall_area = top_len = top_t = top_area = 0.0
    air_len = air_t = air_area = air_walls = air_bridges = inner_bridges = longest_bridge = overhang_area = 0.0
    bridge_anchors = {k: {"paths": 0, "mm": 0.0} for k in ("both_ends", "unsupported_start", "unsupported_end", "neither_end", "on_bed")}
    air_kind = {c: [0.0, 0.0] for c in (*OVERHANG_CLASSES, "bridges")}
    top_solid, bottom_solid = {}, {}
    walls_below: list[_Grid | None] = [None] * n_layers
    keys_below, other_grid, solid_grid = set(), {}, {}

    def _lazy(cache, k, fset, exclude=False) -> _Grid:
        if k not in cache:
            cache[k] = _Grid(a, [i for i in by_layer[k] if (a.feat[i] not in fset if exclude else a.feat[i] in fset)])
        return cache[k]

    def sample_shell(face, layer, i, direction, target):
        length, n, pts = _road_samples(a, i)
        if not length:
            return
        area = length * a.width[i] / n
        for px, py in pts:
            thick, layers, j = step[layer], 1, layer + direction
            while 1 <= j < n_layers and thick < shell_depth_mm and _lazy(solid_grid, j, solid_f).occupied(px, py):
                thick += step[j]; layers += 1; j += direction
            key = (round(thick, 4), layers)
            target[key] = target.get(key, 0.0) + area
            if shell_sample is not None:
                shell_sample(face, px, py, z[layer], thick)

    for layer in sorted(bottom_layers):
        for i in by_layer[layer]:
            if a.feat[i] in bottom_f:
                sample_shell("bottom", layer, i, 1, bottom_solid)
        for j in [j for j in solid_grid if j <= layer]:
            del solid_grid[j]

    anchor_labels = ("neither_end", "unsupported_start", "unsupported_end", "both_ends")
    previous_printed = None
    for L in range(1, n_layers):
        segs, h = by_layer[L], step[L]
        below, below2 = (walls_below[L - 1] if L >= 3 else None), (walls_below[L - 2] if L >= 4 else None)
        keys_here, bridge_exposure = set(), {}
        if any(a.feat[i] in bridge_f for i in segs):
            earlier = _Grid(a, [], deposited=True)
            lower = previous_printed if previous_printed is not None else _Grid(a, by_layer[L - 1], deposited=True)
            anchored = lambda x, y: lower.occupied(x, y) or earlier.occupied(x, y)
            j = 0
            while j < len(segs):
                i = segs[j]; j += 1
                if a.feat[i] not in bridge_f:
                    earlier.add(i); continue
                x, y, u, v = a.x0[i], a.y0[i], a.x1[i], a.y1[i]
                length = end = math.hypot(u - x, v - y)
                pieces = [(i, end, end)] if end else []
                while j < len(segs):
                    k = segs[j]
                    if a.feat[k] not in bridge_f or math.hypot(u - a.x0[k], v - a.y0[k]) > 0.001:
                        break
                    length += math.hypot(a.x1[k] - u, a.y1[k] - v)
                    seg_len = math.hypot(a.x1[k] - a.x0[k], a.y1[k] - a.y0[k])
                    if seg_len:
                        end += seg_len; pieces.append((k, end, seg_len))
                    u, v = a.x1[k], a.y1[k]; j += 1
                # The end of a bridge bead can overlap the layer below even if its center misses.
                start_supported = lower.occupied(x, y, extrusion_width(a, i) / 2) or earlier.occupied(x, y)
                end_supported = lower.occupied(u, v, extrusion_width(a, segs[j - 1]) / 2) or earlier.occupied(u, v)
                label = "on_bed" if L == 1 else anchor_labels[start_supported * 2 + end_supported]
                bridge_anchors[label]["paths"] += 1; bridge_anchors[label]["mm"] += length
                if not length:
                    continue
                samples = max(1, math.ceil(end / 0.25 - 1e-9))
                step_mm, active, segment, span = end / samples, 0, 0, 0.0
                for s in range(samples):
                    lo, hi = s * step_mm, min(end, (s + 1) * step_mm)
                    mid = (lo + hi) / 2
                    while pieces[segment][1] < mid:
                        segment += 1
                    k, edge, seg_len = pieces[segment]
                    t_mid = (mid - edge + seg_len) / seg_len
                    if anchored(a.x0[k] + t_mid * (a.x1[k] - a.x0[k]), a.y0[k] + t_mid * (a.y1[k] - a.y0[k])):
                        span = 0.0; continue
                    span += hi - lo
                    longest_bridge = max(longest_bridge, span)
                    while pieces[active][1] <= lo:
                        active += 1
                    while lo < hi:
                        k, edge, _ = pieces[active]
                        end_of_piece = min(hi, edge)
                        bridge_exposure[k] = bridge_exposure.get(k, 0.0) + end_of_piece - lo
                        lo = end_of_piece
                        if lo < hi:
                            active += 1
            previous_printed = None
            if L + 1 < n_layers and any(a.feat[i] in bridge_f for i in by_layer[L + 1]):
                for i in segs:
                    if a.feat[i] in bridge_f:
                        earlier.add(i)
                previous_printed = earlier
        else:
            previous_printed = None

        for i in segs:
            f = a.feat[i]
            x0, y0, x1, y1 = a.x0[i], a.y0[i], a.x1[i], a.y1[i]
            ln = math.hypot(x1 - x0, y1 - y0)
            if ln == 0:
                continue
            t, w = a.time[i], a.width[i]
            if f in wall_f:
                k = _key(a, i)
                keys_here.add(k)
                if f not in ovh_f and (below is None or k in keys_below or (k[2], k[3], k[0], k[1]) in keys_below):
                    remember("walls", i, 1.0, 1.0)
                    wall_len += ln; wall_t += t; wall_area += ln * h; side_area += ln * h
                    continue
                out, side_done, spacing = None, False, w - h * (1 - math.pi / 4)
                _, n, pts = _road_samples(a, i)
                part = ln / n
                for px, py in pts:
                    hit = below.nearest(px, py, REACH) if below is not None else None
                    d = hit[0] if hit else None
                    if d is None or d < VERTICAL:
                        side_area += part * h
                    else:
                        cusp = 0.0
                        if below2 is not None:
                            hit2 = below2.nearest(hit[1], hit[2], REACH)
                            if (hit2 and 0.5 * d <= hit2[0] <= 2 * d
                                    and (hit[1] - px) * (hit2[1] - hit[1]) + (hit[2] - py) * (hit2[2] - hit[2]) > 0.5 * d * hit2[0]):
                                cusp = h * d / math.hypot(d, h)
                        area = part * (math.hypot(d, h) if cusp else h)
                        side_area += area
                        if cusp >= SLOPED * h:
                            slope_area += area; slope_cusp += cusp * area
                    if f in ovh_f:
                        hung = 1.0
                    elif d is not None and d < OVERHANG * spacing:
                        hung = 0.0
                    else:
                        lx, ly = -(y1 - y0) / ln, (x1 - x0) / ln
                        if not side_done:
                            side_done = True
                            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                            other_L = _lazy(other_grid, L, wall_f, exclude=True)
                            left = other_L.within(mx + lx * w, my + ly * w, 0.8 * w)
                            right = other_L.within(mx - lx * w, my - ly * w, 0.8 * w)
                            out = (-lx, -ly) if left and not right else (lx, ly) if right and not left else None
                        if d is not None and out is not None:
                            hung = ((px - hit[1]) * out[0] + (py - hit[2]) * out[1]) / spacing
                        else:
                            other_prev = _lazy(other_grid, L - 1, wall_f, exclude=True)
                            hung = sum(not (walls_below[L - 1].within(px + lx * o * w, py + ly * o * w, 0.5 * w)
                                            or other_prev.within(px + lx * o * w, py + ly * o * w, 0.5 * w))
                                       for o in ACROSS) / len(ACROSS)
                    if trace is not None:
                        trace(i, part, d, hung)
                    dt = t * part / ln
                    if hung >= OVERHANG:
                        air_len += part; air_t += dt; air_area += part * w; air_walls += part; overhang_area += part * w
                        name = "75-100" if hung >= 0.75 else "50-75" if hung >= 0.5 else "25-50"
                        remember(name, i, part, ln); remember("air", i, part, ln)
                        air_kind[name][0] += part; air_kind[name][1] += dt
                    else:
                        remember("walls", i, part, ln)
                        wall_len += part; wall_t += dt; wall_area += part * h
            elif f in bridge_f:
                exposed = min(ln, bridge_exposure.get(i, 0.0))
                inner_bridges += ln - exposed
                if exposed:
                    remember("bridges", i, exposed, ln); remember("air", i, exposed, ln)
                    elapsed = t * exposed / ln
                    air_len += exposed; air_t += elapsed; air_area += exposed * w; air_bridges += exposed
                    air_kind["bridges"][0] += exposed; air_kind["bridges"][1] += elapsed
            elif f in top_f:
                remember("top", i, 1.0, 1.0)
                top_len += ln; top_t += t; top_area += ln * w
                sample_shell("top", L, i, -1, top_solid)
        walls_below[L] = _Grid(a, [i for i in segs if a.feat[i] in wall_f])
        if L >= 2:
            walls_below[L - 2] = None
        other_grid.pop(L - 2, None)
        for k in [k for k in solid_grid if z[L] - z[k] > shell_depth_mm + 1.0]:
            del solid_grid[k]
        keys_below = keys_here

    def shell_summary(samples):
        weight = sum(samples.values())
        if not weight:
            return dict.fromkeys(("solid_mm", "min_solid_mm", "solid_layers", "thin_solid_mm", "solid_coverage"))
        thin_area = rem = TOP_THIN_SHARE * weight
        thin_sum = 0.0
        for (thickness, _), area in sorted(samples.items()):
            covered = min(rem, area)
            thin_sum += thickness * covered; rem -= covered
            if rem <= 0:
                break
        return {"solid_mm": _r(sum(v * wt for (v, _), wt in samples.items()) / weight),
                "min_solid_mm": _r(min(th for th, _ in samples)),
                "solid_layers": _median([(c, wt) for (_, c), wt in samples.items()]),
                "thin_solid_mm": _r(thin_sum / thin_area),
                "solid_coverage": _r(sum(wt for (_, c), wt in samples.items() if c > 1) / weight)}

    if classification is not None:
        classification["lengths"] = {"walls": wall_len, "air": air_len, "top": top_len, **{n: p[0] for n, p in air_kind.items()}}
    return {
        "v": VERSION,
        "slopes": {"step_um": _r(1000 * slope_cusp / slope_area if slope_area else None, 1),
                   "area_mm2": round(slope_area, 1), "share": _r(slope_area / side_area if side_area else None)},
        "walls": {"speed": _r(wall_len / wall_t if wall_t else None, 2), "area_mm2": round(wall_area, 1),
                  "length_mm": round(wall_len, 1),
                  "seams_per_100mm": _r(100 * len(getattr(a, "seam_x", ())) / wall_len if wall_len else 0)},
        "air": {"speed": _r(air_len / air_t if air_t else None, 2), "area_mm2": round(air_area, 1),
                "walls_mm": round(air_walls, 1), "overhang_wall_area_mm2": round(overhang_area, 1),
                "bridge_anchors": {k: {"paths": v["paths"], "mm": round(v["mm"], 1)} for k, v in bridge_anchors.items()},
                "bridges_mm": round(air_bridges, 1), "longest_bridge_mm": round(longest_bridge, 1),
                "kinds": {c: {"mm": round(ln, 1), "speed": _r(ln / t if t else None, 2)} for c, (ln, t) in air_kind.items()},
                "hidden_bridges_mm": round(inner_bridges, 1),
                "unsupported_start_mm": round(sum(bridge_anchors[k]["mm"] for k in ("unsupported_start", "neither_end")), 1)},
        "top": {"speed": _r(top_len / top_t if top_t else None, 2), "area_mm2": round(top_area, 1), **shell_summary(top_solid)},
        "bottom": {"area_mm2": round(sum(bottom_solid.values()), 1), **shell_summary(bottom_solid)},
    }


def local_shell_change(base, candidate, face, depth):
    """Compare the thinnest candidate sample with stock at the same XY position."""
    lowest = None

    def sample(kind, x, y, z, thickness):
        nonlocal lowest
        if kind == face and (lowest is None or thickness < lowest[3]):
            lowest = (x, y, z, thickness)

    measure(candidate, shell_depth_mm=depth, shell_sample=sample)
    surface = "Top surface" if face == "top" else "Bottom surface"
    if lowest is None or surface not in base.features:
        return None
    x, y, target_z, thickness = lowest
    surface_id, solid_ids = base.features.index(surface), {i for i, n in enumerate(base.features) if n in SOLID}
    by_layer, surface_layers = [[] for _ in base.layers], set()
    for i, layer in enumerate(base.layer):
        if base.feat[i] in solid_ids:
            by_layer[layer].append(i)
        if base.feat[i] == surface_id:
            surface_layers.add(layer)
    steps = base.layer_heights()
    tol = max(max(steps, default=0), max(candidate.layer_heights(), default=0)) + 0.005
    matches = sorted(
        (abs(base.layers[l]["z"] - target_z), l) for l in surface_layers
        if abs(base.layers[l]["z"] - target_z) <= tol
        and _Grid(base, [i for i in by_layer[l] if base.feat[i] == surface_id]).occupied(x, y)
    )
    if not matches or (len(matches) > 1 and abs(matches[0][0] - matches[1][0]) <= 0.005):
        return None
    layer = matches[0][1]
    stock, direction = steps[layer], (-1 if face == "top" else 1)
    layer += direction
    while 1 <= layer < len(by_layer) and stock < max(TOP_DEPTH, depth) and _Grid(base, by_layer[layer]).occupied(x, y):
        stock += steps[layer]; layer += direction
    return {"face": face, "x": round(x, 3), "y": round(y, 3), "z": round(target_z, 3),
            "stock_mm": round(stock, 4), "candidate_mm": round(thickness, 4)}


def retime_quality(geometry, classification, times):
    """Apply a new motion replay to the same ordered deposition."""
    result = {**geometry, "walls": dict(geometry["walls"]), "top": dict(geometry["top"]),
              "air": {**geometry["air"], "kinds": {k: dict(v) for k, v in geometry["air"]["kinds"].items()}}}
    for name, length in classification["lengths"].items():
        elapsed = sum(times[i] * part / seg_len for i, part, seg_len in zip(*classification[name]))
        target = result[name] if name in ("walls", "air", "top") else result["air"]["kinds"][name]
        target["speed"] = round(length / elapsed, 2) if elapsed else None
    return result


def air_regression(before: dict, after: dict, *, reoriented: bool = False) -> str | None:
    checks = [("bridges_mm", "mm of exposed bridges"), ("area_mm2", "mm² of overhang"),
              *(("longest_bridge_mm", "longest exposed bridge span in mm") for _ in range("longest_bridge_mm" in before))]
    for key, unit in checks:
        old, new = before.get(key), after.get(key)
        if old is None or new is None:
            return f"unmeasured {unit}"
        if new > old + (0.1 if reoriented else max(0.1, 0.05 * old)):
            return f"{unit} increased from {old:.1f} to {new:.1f}"
    return None


def fast_construction_regression(base, candidate, minimums):
    for face in ("top", "bottom"):
        before, after = base.get(face) or {}, candidate.get(face) or {}
        if before.get("min_solid_mm") is None:
            continue
        thickness = after.get("min_solid_mm")
        if thickness is None or thickness <= 0 or thickness + 0.005 < minimums[face]:
            return f"insufficient measured {face} shell"
        coverage, observed = before.get("solid_coverage"), after.get("solid_coverage")
        if coverage and (observed is None or observed < 0.85 * coverage):
            return f"measured {face} shell coverage below Fast floor"
    return fast_air_regression(base.get("air") or {}, candidate.get("air") or {})


def fast_air_regression(before, after):
    for key, absolute, fraction in (("bridges_mm", 0.5, 0.10), ("longest_bridge_mm", 0.5, 0.05), ("area_mm2", 1.0, 0.10)):
        old, new = before.get(key), after.get(key)
        if old is None or new is None or not (math.isfinite(old) and math.isfinite(new)):
            return f"unmeasured {key}"
        if new > old + max(absolute, fraction * old):
            return f"{key} exceeds Fast air allowance ({old:.1f} to {new:.1f})"
    old, new = (((air.get("bridge_anchors") or {}).get("neither_end") or {}).get("paths") for air in (before, after))
    return "unmeasured fully unanchored bridges" if old is None or new is None else ("new fully unanchored bridges" if new > old else None)


def shell_regression(base: dict, candidate: dict, minimums: dict) -> str | None:
    """Enforce each measurable stock/profile thickness floor in millimetres."""
    for face in ("top", "bottom"):
        before = (base.get(face) or {}).get("min_solid_mm")
        if before is None:
            continue
        floor = min(before, minimums.get(face) or before)
        after = (candidate.get(face) or {}).get("min_solid_mm")
        if after is None or after + 0.005 < floor:
            return f"measured {face} shell below {floor:.3f} mm"
    return None


def score(run: dict | None, base: dict | None, *, measured_shell=False) -> dict | None:
    if not run or not base or run.get("v") != base.get("v"):
        return None
    lower_is_better = {"slopes": ("step_um",), "walls": ("seams_per_100mm",),
                       "air": ("bridges_mm", "longest_bridge_mm", "area_mm2", "unsupported_start_mm")}
    aspects, missing, retention = {}, [], {}
    ratio = lambda b, a: 1.0 if b == a else (min(MAX_QUALITY_CREDIT, b / a) if a else MAX_QUALITY_CREDIT)

    for name in ASPECTS:
        now, then = base.get(name) or {}, run.get(name) or {}
        area = now.get("area_mm2") or then.get("area_mm2") or 0.0
        if not area:
            continue
        terms = []
        for metric in lower_is_better.get(name, ()):
            old = 0 if name == "slopes" and now.get("area_mm2") == 0 else now.get(metric)
            new = 0 if name == "slopes" and then.get("area_mm2") == 0 else then.get(metric)
            missing.append(f"{name}.{metric}") if old is None or new is None else terms.append(ratio(old, new))
        if name in ("top", "bottom"):
            shell = ["solid_mm", "thin_solid_mm"]
            if not measured_shell and not any(now.get(k) is not None for k in shell):
                shell.append("solid_layers")
            thickness = 1.0
            for m in shell:
                if now.get(m):
                    if then.get(m) is None:
                        return None
                    thickness = min(thickness, then[m] / now[m])
            retention[f"{name}_retention"] = round(100 * thickness, 2)
            old, new = now.get("solid_coverage"), then.get("solid_coverage")
            missing.append(f"{name}.solid_coverage") if old is None or new is None else terms.append(ratio(new, old))
            terms = [min(terms, default=1.0) * thickness]
        strength = math.exp(sum(map(math.log, terms)) / len(terms)) if terms and all(v > 0 for v in terms) else min(terms, default=1.0)
        aspects[name] = {"score": strength, "floor": min(terms, default=1.0), "area_mm2": area, "now": now, "then": then}

    if not aspects:
        return None
    total = sum(x["area_mm2"] for x in aspects.values())
    index = (math.exp(sum(x["area_mm2"] * math.log(x["score"]) for x in aspects.values()) / total)
             if all(x["score"] > 0 for x in aspects.values()) else 0.0)
    floor_terms = {**retention, **{n: round(100 * x["floor"], 2) for n, x in aspects.items() if x["area_mm2"] >= LIMIT_SHARE * total}}
    for x in aspects.values():
        x.update(weight=round(x["area_mm2"] / total, 4), score=round(100 * x["score"], 2), floor=round(100 * x["floor"], 2))
    return {"index": round(100 * index, 2), "worst": min(floor_terms.values()),
            "aspects": aspects, "floor_terms": floor_terms, "missing": missing}


def shell_sampling_depth(settings_by_object: dict) -> float:
    return max((_first(s, f"{f}_shell_thickness") for s in settings_by_object.values() for f in ("top", "bottom")), default=0.0)


def cached_quality(gcode, depth, deposition, *, reuse):
    stats = run_stats.get()
    if not reuse or stats is None or "geometry" not in stats:
        return measure(gcode, shell_depth_mm=depth)
    digest = hashlib.sha256(json.dumps([deposition, VERSION, depth, gcode.features, gcode.layers]).encode())
    for field in ("feat", "width", "height", "seam_x", "seam_y", "seam_layer"):
        digest.update(memoryview(getattr(gcode, field)))
    key, cache = digest.digest(), stats["geometry"]
    if key in cache:
        cache.move_to_end(key); count("geometry_hits")
        return retime_quality(*cache[key], gcode.time)
    cls = {}
    quality = measure(gcode, shell_depth_mm=depth, classification=cls)
    cache[key] = (quality, cls)
    if len(cache) > 4:
        del cache[next(k for k in cache if k != stats.get("baseline_geometry"))]
    return quality
