"""Check planar native-slicer paths against the physical bed and mesh sections."""

import hashlib
import io
import math
import zipfile
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict

from . import geometry
from .gcode import ARC_CHORD_MM, _tool_setting, bead_width, extrusion_width, road_z
from .quality import _point_segment, _segment_distance
from .runtime import cpu_pool, key, timed
from .section_scoring import BUILD, PART


class GeometryFailure(ValueError):
    def __init__(self, message, feature=None):
        super().__init__(message)
        self.feature = feature


class HoleIntrusion(GeometryFailure):
    """Deposited material obstructs the interior of a mesh opening."""


class MissingGeometry(GeometryFailure):
    """A required section or solid island has no deposited material."""


class GeometryEvidenceError(ValueError):
    """The deposition footprint could not be reconstructed safely."""


def _ring_edges(rings):
    return [(a, b) for q in rings for a, b in zip(q, q[1:] + q[:1])]


def _ring_bounds(ring):
    xs, ys = zip(*ring)
    return min(xs), max(xs), min(ys), max(ys)


def _in_opening(point, ring, islands):
    return geometry._inside_ring(point, ring) and not sum(geometry._inside_ring(point, q) for q in islands) % 2


def _seg_bounds(ax, ay, bx, by, r=0.0):
    return min(ax, bx) - r, max(ax, bx) + r, min(ay, by) - r, max(ay, by) + r


def _parse_xy_list(value):
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    return [tuple(map(float, p.strip().split("x"))) for p in items if p.strip()]


def bed_limits(a, machine=None):
    sources = (a.config, machine) if machine else (a.config,)
    beds = [_parse_xy_list(src.get("printable_area")) for src in sources]
    excluded = [_parse_xy_list(src.get("bed_exclude_area")) for src in sources]
    if any(len(bed) < 3 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in bed) for bed in beds):
        raise ValueError("invalid machine bed polygon")

    def prepare(polys):
        return [(r, _ring_bounds(r), tuple(zip(r, r[1:] + r[:1]))) for r in dict.fromkeys(map(tuple, polys))]

    exclusions = prepare(r for r in excluded if len(r) >= 3)
    boundaries = [
        (r, b, e, set(r) == {(x, y) for x in b[:2] for y in b[2:]})
        for r, b, e in prepare(beds)
    ]
    for i, feat in enumerate(a.feat):
        if a.features[feat] not in BUILD:
            continue
        p, q = (a.x0[i], a.y0[i]), (a.x1[i], a.y1[i])
        radius = extrusion_width(a, i) / 2
        xmin, xmax, ymin, ymax = _seg_bounds(*p, *q, radius)
        for ring, (left, right, front, back), edges, rectangular in boundaries:
            if rectangular:
                if xmin < left - 1e-5 or xmax > right + 1e-5 or ymin < front - 1e-5 or ymax > back + 1e-5:
                    raise ValueError("deposited footprint crosses physical bed boundary")
            else:
                if any(not geometry._inside_ring(v, ring) for v in (p, q)):
                    raise ValueError("deposition outside physical bed polygon")
                if any(_segment_distance(*p, *q, *u, *v) < radius - 1e-6 for u, v in edges):
                    raise ValueError("deposition intersects physical bed boundary")
        for hole, (left, right, front, back), edges in exclusions:
            if xmax >= left and xmin <= right and ymax >= front and ymin <= back:
                if geometry._inside_ring(p, hole) or any(_segment_distance(*p, *q, *u, *v) <= radius for u, v in edges):
                    raise ValueError("deposition collides with physical bed keep-out")
    return (
        max(b[0] for _, b, _, _ in boundaries), min(b[1] for _, b, _, _ in boundaries),
        max(b[2] for _, b, _, _ in boundaries), min(b[3] for _, b, _, _ in boundaries),
    )


def _void_intervals(x, y, ux, uy, edges, lo, hi):
    """Clip a line against the opening and any solid islands inside it."""
    cuts = []
    for (ax, ay), (bx, by) in edges:
        a = (ax - x) * uy - (ay - y) * ux
        b = (bx - x) * uy - (by - y) * ux
        if (a > 0) != (b > 0):
            t = a / (a - b)
            cuts.append((ax + (bx - ax) * t - x) * ux + (ay + (by - ay) * t - y) * uy)
    cuts.sort()
    return [(max(a, lo), min(b, hi)) for a, b in zip(cuts[::2], cuts[1::2]) if max(a, lo) < min(b, hi)]


def _empty_bead_span(active, start, end, limit):
    below = 0
    for a, b, c, slope in active:
        first = c + (max(start, a) - a) * slope
        last = c + (min(end, b) - a) * slope
        if first > limit and last > limit:
            continue
        if first < -limit and last < -limit and a <= start and b > end:
            below += 1
            continue
        return False
    return below % 2 == 0


def _overlap_strips(x, y, ux, uy, length, radius, edges, nozzle):
    """Intersect a swept bead with polygonal voids, in coordinates along the road."""
    breaks = {-radius, 0.0, length, length + radius}
    projected = []
    for (ax, ay), (bx, by) in edges:
        u = (ax - x) * ux + (ay - y) * uy
        p = (bx - x) * ux + (by - y) * uy
        reverse = p < u
        if reverse:
            u, p = p, u
        if p <= -radius or u >= length + radius or p == u:
            continue
        v = (ax - x) * -uy + (ay - y) * ux
        q = (bx - x) * -uy + (by - y) * ux
        if reverse:
            v, q = q, v
        slope = (q - v) / (p - u)
        projected.append((u, p, v, slope))
        if min(v, q) <= radius and max(v, q) >= -radius:
            events = [u, p]
            if slope:
                events.extend([u + (side - v) / slope for side in (-radius, radius)])
            dx, dy = p - u, q - v
            norm = dx * dx + dy * dy
            for center in (0.0, length):
                if u > center + radius or p < center - radius:
                    continue
                dot = (u - center) * dx + v * dy
                disc = dot**2 - norm * ((u - center)**2 + v * v - radius**2)
                if disc > 0:
                    root = math.sqrt(disc)
                    events.extend([u + dx * (-dot + d) / norm for d in (-root, root)])
            breaks.update([t for t in events if u <= t <= p and -radius < t < length + radius])
    breaks = sorted(breaks)
    step = max(nozzle / 16, (length + 2 * radius) / 1024)
    limit = math.nextafter(radius, math.inf)
    strips = []
    for start, end in zip(breaks, breaks[1:]):
        active = [(a, b, c, m) for a, b, c, m in projected if a < end and b > start]
        if _empty_bead_span(active, start, end, limit):
            continue
        n = max(1, math.ceil((end - start) / step))
        dt = (end - start) / n
        for i in range(n):
            t = start + (i + 0.5) * dt
            cap = max(0.0, -t, t - length)
            half = math.sqrt(max(0.0, radius * radius - cap * cap))
            cuts = sorted([c + (t - a) * m for a, b, c, m in active if a <= t < b])
            for lo, hi in zip(cuts[::2], cuts[1::2]):
                a, b = max(lo, -half), min(hi, half)
                if a < b:
                    strips.append((t, dt, lo, hi, a, b))
    return strips


def _opening_covered(ring, islands, edge_bounds, bounds, capsules, resolution):
    """Prove coverage with cells whose corners all lie in one convex capsule."""
    pending = [bounds]
    while pending:
        left, right, front, back = pending.pop()
        x, y = (left + right) / 2, (front + back) / 2
        if not any(l <= right and rr >= left and f <= back and bb >= front for l, rr, f, bb in edge_bounds):
            if not _in_opening((x, y), ring, islands):
                continue
        corners = ((left, front), (left, back), (right, front), (right, back))
        if any(all(_point_segment(*p, *road) <= radius for p in corners) for road, radius in capsules):
            continue
        if max(right - left, back - front) <= resolution:
            return False
        pending.extend(((left, x, front, y), (left, x, y, back), (x, right, front, y), (x, right, y, back)))
    return True


def _beads_join(a, b, c, d, reach, edges):
    """Test contact between two centerline intervals already clipped to the opening."""
    vx, vy, wx, wy = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    if (det := vx * wy - vy * wx):
        dx, dy = c[0] - a[0], c[1] - a[1]
        if 0 < (dx * wy - dy * wx) / det < 1 and 0 < (dx * vy - dy * vx) / det < 1:
            return True
    for (px, py), start, ux, uy in ((a, c, wx, wy), (b, c, wx, wy), (c, a, vx, vy), (d, a, vx, vy)):
        if not (length2 := ux * ux + uy * uy):
            continue
        t = max(0., min(1., ((px - start[0]) * ux + (py - start[1]) * uy) / length2))
        dx, dy = start[0] + t * ux - px, start[1] + t * uy - py
        gap = math.hypot(dx, dy)
        if gap == 0 or (0 < gap < reach and any(
            lo <= 1e-9 and hi >= gap - 1e-9 for lo, hi in _void_intervals(px, py, dx / gap, dy / gap, edges, 0, gap)
        )):
            return True
    return False


def _opening_roads(roads):
    prepared = []
    for ax, ay, bx, by, w, *extra in roads:
        h, role, r = extra[:3] if extra else (0.0, "unknown", w / 2)
        if r > 0:
            prepared.append((ax, ay, bx, by, w, h, role, r, *_seg_bounds(ax, ay, bx, by, r), *extra[3:]))
    return prepared


def _opening_overlap(ring, islands, roads, nozzle, diagnostics, z):
    edges = _ring_edges((ring, *islands))
    edge_bounds = [_seg_bounds(*u, *v) for u, v in edges]
    left, right, front, back = _ring_bounds(ring)
    feature = tuple(round(v, 2) for v in (left, front, right, back))
    probe = ((left + right) / 2, (front + back) / 2)
    clearance = min(_point_segment(*probe, *u, *v) for u, v in edges) if _in_opening(probe, ring, islands) else None
    nominal_clearance, core_depth = clearance, max(nozzle / 2, (clearance or 0) / 2)
    area = volume = affected = depth = 0.0
    roles, deepest, connected, spans, has_core, capsules = set(), None, defaultdict(list), [], False, []
    road_owners = set()
    for road in roads:
        ax, ay, bx, by, w, h, role, r, xmin, xmax, ymin, ymax = road[:12]
        owner = road[12] if len(road) > 12 else None
        if xmax < left or xmin > right or ymax < front or ymin > back:
            continue
        if clearance is not None and xmin - clearance <= probe[0] <= xmax + clearance and ymin - clearance <= probe[1] <= ymax + clearance:
            clearance = max(0.0, min(clearance, _point_segment(*probe, ax, ay, bx, by) - r))
        if not (length := math.hypot(bx - ax, by - ay)):
            continue
        if not any(_segment_distance(ax, ay, bx, by, *u, *v) < r for (u, v), (l, rr, f, b) in zip(edges, edge_bounds)
                   if l < xmax and rr > xmin and f < ymax and b > ymin) and not geometry._inside_ring((ax, ay), ring):
            continue
        capsules.append(((ax, ay, bx, by), r))
        ux, uy = (bx - ax) / length, (by - ay) / length
        core_limit = max(r, core_depth)
        for start, end in _void_intervals(ax, ay, ux, uy, edges, 0, length):
            a = (round(ax + ux * start, 4), round(ay + uy * start, 4))
            b = (round(ax + ux * end, 4), round(ay + uy * end, 4))
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            in_core = any(all(_point_segment(*p, *u, *v) > core_limit for u, v in edges) for p in (a, mid, b))
            if owner is not None:
                road_owners.add(owner)
            has_core |= in_core
            spans.append((*_seg_bounds(*a, *b, r), a, b, r))
            connected[a].append((b, in_core, owner))
            connected[b].append((a, in_core, owner))
        last_t = None
        for t, step, lo, hi, a, b in _overlap_strips(ax, ay, ux, uy, length, r, edges, nozzle):
            width = b - a
            area += width * step
            volume += width * step * h
            if t != last_t and 0 <= t <= length:
                affected += step
            last_t = t
            roles.add(role)
            x, y = ax + ux * t, ay + uy * t
            for v in (a, max(a, min(b, (lo + hi) / 2)), b):
                pen = min(v - lo, hi - v)
                if pen <= depth:
                    continue
                px, py = x - uy * v, y + ux * v
                for (u, q), (l, rr, f, bb) in zip(edges, edge_bounds):
                    if l - pen < px < rr + pen and f - pen < py < bb + pen:
                        if (pen := min(pen, _point_segment(px, py, *u, *q))) <= depth:
                            break
                if pen > depth:
                    depth = pen
                    deepest = dict(xyz_mm=[px, py, z], road_xy_mm=[ax, ay, bx, by], width_mm=w, height_mm=h, role=role)
        if last_t is not None and owner is not None:
            road_owners.add(owner)
    measurement = dict(
        feature_bounds_mm=feature, z_mm=z, depth_mm=depth, affected_path_mm=affected,
        overlap_area_mm2=area, layer_equivalent_volume_mm3=volume,
        nominal_probe_clearance_mm=None if nominal_clearance is None else 2 * nominal_clearance,
        probe_clearance_mm=None if clearance is None else 2 * clearance,
        roles=sorted(roles), deepest=deepest,
    )
    if has_core:
        active = []
        for span in sorted(spans):
            xmin, _, ymin, ymax, a, b, r = span
            active = [prior for prior in active if prior[1] >= xmin]
            for _, _, lo, hi, c, d, radius in active:
                if hi >= ymin and lo <= ymax and a not in (c, d) and b not in (c, d) and _beads_join(a, b, c, d, r + radius, edges):
                    connected[a].append((c, False, None))
                    connected[c].append((a, False, None))
            active.append(span)
    visited = set()
    for endpoint in connected:
        if endpoint in visited:
            continue
        pending, touches, crosses_core = [endpoint], [], False
        crosscut_owners = set()
        visited.add(endpoint)
        while pending:
            pt = pending.pop()
            if any(_point_segment(*pt, *u, *v) <= 0.0001 for u, v in edges):
                touches.append(pt)
            for nb, in_core, owner in connected[pt]:
                if owner is not None:
                    crosscut_owners.add(owner)
                crosses_core |= in_core
                if nb not in visited:
                    pending.append(nb)
                    visited.add(nb)
        if crosses_core and any(math.dist(u, v) >= nozzle for u in touches for v in touches):
            raise HoleIntrusion(f"deposition blocks the interior of a required mesh hole at {feature}",
                                {**measurement, "kind": "opening_crosscut",
                                 **({"road_object_ids": sorted(crosscut_owners)} if crosscut_owners else {})})
    if clearance in (None, 0) and area > 0:
        cross = sum(
            (-1) ** sum(geometry._inside_ring(q[0], p) for p in (ring, *islands) if p is not q)
            * abs(sum(ax * by - ay * bx for (ax, ay), (bx, by) in zip(q, q[1:] + q[:1]))) / 2
            for q in (ring, *islands)
        )
        if area >= cross * 0.9 and _opening_covered(ring, islands, edge_bounds, (left, right, front, back), capsules, nozzle / 32):
            raise HoleIntrusion(f"deposition covers the required mesh hole at {feature}",
                                {**measurement, "kind": "opening_covered",
                                 **({"road_object_ids": sorted(road_owners)} if road_owners else {})})
    if diagnostics is not None and area > 1e-8:
        diagnostics.setdefault("opening_deviations", []).append(measurement)


def _union_sections(sections):
    try:
        from pyclipper import CT_UNION, PT_SUBJECT, PFT_POSITIVE, ClipperException, Pyclipper
    except ImportError:
        return None
    scale, union = 1_000_000, Pyclipper()
    union.StrictlySimple = True
    try:
        for rings in sections:
            comp = Pyclipper()
            comp.AddPaths([[(round(x * scale), round(y * scale)) for x, y in ring] for ring in rings], PT_SUBJECT, True)
            if not (paths := comp.Execute(CT_UNION, PFT_POSITIVE)):
                raise GeometryEvidenceError("a component section has no positively wound solid")
            union.AddPaths(paths, PT_SUBJECT, True)
        return [[(x / scale, y / scale) for x, y in ring] for ring in union.Execute(CT_UNION, PFT_POSITIVE)]
    except (ClipperException, OverflowError) as exc:
        raise GeometryEvidenceError(f"cannot unite component sections: {exc}") from exc


def _baseline_opening_deviation(failure, ring, islands, radius, allowed, oid, z, diagnostics):
    measurement = failure.feature
    signature = hashlib.sha256(key([ring, islands]).encode()).hexdigest()
    match = dict(object_id=oid, z_mm=z, mesh_opening_sha256=signature)
    classification = "baseline_opening_obstruction"
    if allowed is not None:
        before = next((item for item in allowed if all(item.get(k) == v for k, v in match.items())), None)
        if before is None:
            # Layer-height changes can sample the same closed sliver on a nearby plane.
            before = next((item for item in allowed if item["object_id"] == oid
                           and item["mesh_opening_sha256"] == signature
                           and item["classification"] == "configured_slice_gap_closing"
                           and item["closing_radius_mm"] == radius
                           and abs(item["z_mm"] - z) <= item["deepest"]["height_mm"] / 2), None)
        if (before is None or not {"kind", "depth_mm", "overlap_area_mm2", "classification"} <= before.keys()
                or measurement["kind"] != before["kind"]):
            return False
        for field in ("depth_mm", "overlap_area_mm2"):
            if (not math.isfinite(measurement[field]) or
                    measurement[field] > before[field] + 1e-6):
                return False
        clearance = before.get("probe_clearance_mm")
        if clearance is not None and (measurement.get("probe_clearance_mm") is None
                                      or measurement["probe_clearance_mm"] + 1e-6 < clearance):
            return False
        classification = before["classification"]
    elif radius > 0 and math.isfinite(radius) and measurement["kind"] == "opening_covered":
        import pyclipper as pc
        offset = pc.PyclipperOffset()
        scale = 1_000_000
        try:
            for i, contour in enumerate((ring, *islands)):
                path = pc.scale_to_clipper(contour, scale)
                if pc.Orientation(path) != (i == 0):
                    path.reverse()
                offset.AddPath(path, pc.JT_ROUND, pc.ET_CLOSEDPOLYGON)
            if not offset.Execute(-radius * scale + 1):
                classification = "configured_slice_gap_closing"
        except (pc.ClipperException, OverflowError):
            pass
    if allowed is None and classification != "configured_slice_gap_closing":
        return False
    diagnostics.setdefault("baseline_opening_deviations", []).append({
        **measurement, **match, "closing_radius_mm": radius, "classification": classification,
    })
    return True


def section_integrity(rings, roads, nozzle, diagnostics=None, z=None, *, clearance_roads=None, opening_transition=None):
    """Look for absent islands or a road crossing the clear interior of a hole."""
    checked, opening_roads = 0, None
    footprints = [(*road[:4], road[7] * 2 if len(road) >= 8 else road[4]) for road in roads]
    for ring in rings:
        parents = sum(geometry._inside_ring(ring[0], r) for r in rings if r is not ring)
        children = [q for q in rings if q is not ring and geometry._inside_ring(q[0], ring)]
        if parents % 2:
            checked += 1
            if opening_roads is None:
                opening_roads = _opening_roads(roads if clearance_roads is None else clearance_roads)
            try:
                _opening_overlap(ring, children, opening_roads, nozzle, diagnostics, z)
            except HoleIntrusion as exc:
                if opening_transition is None or not opening_transition(exc, z, ring, children, opening_roads):
                    raise
            continue
        left, right, front, back = _ring_bounds(ring)
        inside = lambda pt: geometry._inside_ring(pt, ring) and not any(geometry._inside_ring(pt, q) for q in children)
        if any(left <= (mx := (ax + bx) / 2) <= right and front <= (my := (ay + by) / 2) <= back and inside((mx, my))
               for ax, ay, bx, by, _ in footprints):
            continue
        boundaries = _ring_edges((ring, *children))
        nearby = [(ax, ay, bx, by, w / 2) for ax, ay, bx, by, w in footprints
                  if max(ax, bx) + w / 2 >= left and min(ax, bx) - w / 2 <= right
                  and max(ay, by) + w / 2 >= front and min(ay, by) - w / 2 <= back]
        if any((length := math.hypot(bx - ax, by - ay))
               and _void_intervals(ax, ay, (bx - ax) / length, (by - ay) / length, boundaries, 0, length)
               for ax, ay, bx, by, _ in nearby):
            continue
        if min(right - left, back - front) >= nozzle:
            nx, ny = max(1, math.ceil((right - left) / (nozzle / 4))), max(1, math.ceil((back - front) / (nozzle / 4)))
            for ix in range(nx):
                for iy in range(ny):
                    pt = (left + (ix + 0.5) * (right - left) / nx, front + (iy + 0.5) * (back - front) / ny)
                    if (inside(pt) and all(_point_segment(*pt, *u, *v) >= nozzle / 2 - 1e-6 for u, v in boundaries)
                            and not any(_point_segment(*pt, ax, ay, bx, by) <= r for ax, ay, bx, by, r in nearby)):
                        raise MissingGeometry(
                            f"a required mesh island at ({left:.3f},{front:.3f})–({right:.3f},{back:.3f}) has no deposited paths",
                            dict(kind="missing_island", z_mm=z, feature_bounds_mm=(left, front, right, back)),
                        )
        if diagnostics is not None:
            diagnostics["unresolved_island_sections"] = diagnostics.get("unresolved_island_sections", 0) + 1
    return checked


def _plate_grid_offset(project, plate, bounds):
    if plate == 1:
        return 0.0, 0.0
    x0, x1, y0, y1 = bounds
    return geometry.plate_origin(plate, len(project.info()["plates"]), x1 - x0, y1 - y0)


def plate_offset(project, plate, a, *, grid_offset=None):
    """Map firmware XY coordinates into the placed mesh frame."""
    offsets = set(_parse_xy_list(a.config.get("extruder_offset", "0x0")))
    if len(offsets) != 1:
        raise ValueError("mesh alignment requires a common physical nozzle offset")
    (dx, dy), = offsets
    if not all(map(math.isfinite, (dx, dy))):
        raise ValueError("invalid physical nozzle offset")
    x, y = _plate_grid_offset(project, plate, bed_limits(a) if plate > 1 else None) if grid_offset is None else grid_offset
    return x + dx, y + dy


def mesh_identity(project, plate, model_ids):
    if project.sha256 not in model_ids:
        with zipfile.ZipFile(io.BytesIO(project.data)) as archive:
            model_ids[project.sha256] = tuple(
                (name, hashlib.file_digest(archive.open(name), "sha256").hexdigest())
                for name in sorted(archive.namelist()) if name.endswith(".model")
            )
    root = project._root()
    suppressed = tuple(
        (obj.get("id"), part.get("id")) for obj in (() if root is None else root.findall("object"))
        for part in obj.findall("part") if part.get("subtype") in geometry.MODIFIER_SUBTYPES
    )
    return (suppressed, model_ids[project.sha256], project.model_path, plate,
            len(project.info()["plates"]), tuple(sorted(o["id"] for o in project.objects_on_plate(plate))))


def verification_signature(project, plate, a, identity, fingerprint):
    from .piece_capacity import placement_labels

    ownership = ((tuple(sorted(placement_labels(project, plate, identity[-1]).items())), tuple(a.object_spans))
                 if a.object_spans else ())
    config = {k: a.config.get(k) for k in ("nozzle_diameter", "filament_diameter", "extruder_offset",
                                           "printable_area", "bed_exclude_area", "thick_bridges")}
    return (identity, bool(project.has_shared_objects_across_plates(plate)), fingerprint, ownership,
            tuple((o["id"], project.get_effective("slice_closing_radius", o["id"])) for o in project.objects_on_plate(plate)),
            key(getattr(a, "object_layers", {})), key(config), tuple(sorted(a.uncertain_extrusion_features)),
            tuple(sorted(a.extrusion_mm_by_feature_tool)))


def _merged_z_ranges(ranges):
    merged = []
    for lo, hi in sorted(ranges):
        if hi > lo:
            if merged and lo <= merged[-1][1] + 0.001:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
    return merged


def _check_z_coverage(required, deposits):
    layers = sorted(deposits)
    covered = _merged_z_ranges(layers)
    for lo, hi in required:
        start = lo
        for bottom, top in covered:
            if top <= lo or bottom >= hi:
                continue
            tol = 0.001 + (next(h - l for l, h in layers if abs(l - bottom) < 1e-6) / 2 if start == lo else 0)
            if bottom > start + tol:
                raise MissingGeometry(f"missing part deposition between Z {start:.3f} and {bottom:.3f} mm",
                                      dict(kind="missing_z_coverage", z_mm=start, z_end_mm=bottom))
            if (start := max(start, top)) >= hi:
                break
        end_tol = max((h - l for l, h in layers if abs(h - start) < 1e-6), default=0) / 2
        if hi > start + end_tol + 0.001:
            raise MissingGeometry(f"missing part deposition between Z {start:.3f} and {hi:.3f} mm",
                                  dict(kind="missing_z_coverage", z_mm=start, z_end_mm=hi))




def _section_rings(parts, z):
    active = [part for part in parts if part]
    # A single connected mesh can also contain overlapping solid contours.
    if active and all(directed := [geometry._slice_loops(part, z, oriented=True) for part in active]):
        if (solid := _union_sections(directed)) is not None:
            return solid
    return geometry._slice_loops([tri for part in active for tri in part], z)


def _check_placement_sections(oid, mesh, spans, roads, coverage, schedule, layers,
                              planes, nozzle, required, components, rings_by_z, foreign_clearance,
                              transitions, closing_radius=0, baseline_openings=()):
    checked = verified_sections = 0
    diagnostics = {"unresolved_island_sections": 0, "unresolved_mesh_sections": 0}
    top = max((hi for _, hi in spans), default=0)
    layer = min((hi - lo for lo, hi in spans if hi == top), default=0)
    if layer and required:
        lo, hi = required[-1]
        gap = hi - top
        # A taper can end between layers without leaving a printable island on the next one.
        next_h = min((row["h"] for row in layers if row["h"] > 0
                      and abs(row["z"] - row["h"] - top) < 0.001), default=0)
        if lo < top and layer / 2 + 0.001 < gap < min(layer, next_h) and gap > next_h / 2:
            rings = _section_rings(components, top + next_h / 2)
            if rings:
                section_integrity(rings, [], nozzle, z=top + next_h / 2)
                # A shelf below the layer midpoint can disappear from that section.
                ledges = {a[2] for a, b, c in mesh if top + .001 < a[2] <= hi and a[2] == b[2] == c[2]}
                for height in sorted(ledges):
                    z = height - .001
                    section_integrity(_section_rings(components, z), [], nozzle, z=z)
                required = [*required[:-1], (lo, top)]
    _check_z_coverage(required, spans)
    if schedule:
        # Native feature markers survive missing extrusion. The slabs must also span the
        # mesh continuously so dropping a complete intermediate layer cannot hide it.
        _check_z_coverage(required, {(layers[k]["z"] - h, layers[k]["z"])
                                            for k, h in schedule.items()})
    object_z = {z for z, _ in planes}
    current = {z: rings_by_z[z] for z in object_z.intersection(rings_by_z)}
    missing = sorted(object_z.difference(current))
    component_slices = []
    if missing:
        for part in components:
            bounds = [(min(a[2], b[2], c[2]), max(a[2], b[2], c[2])) for a, b, c in part]
            component_slices.append(dict(zip(missing, geometry.triangles_by_plane(missing, part, bounds))))

    def opening_transition(failure, z, ring, islands, opening_roads):
        if _baseline_opening_deviation(failure, ring, islands, closing_radius, baseline_openings, oid, z, diagnostics):
            return True
        deepest = (failure.feature or {}).get("deepest")
        if not deepest or deepest["role"] != "Top surface":
            return False
        if "faces" not in transitions:
            faces = defaultdict(list)
            for a, b, c in mesh:
                if a[2] == b[2] == c[2]:
                    faces[a[2]].append([a[:2], b[:2], c[:2]])
            transitions["faces"] = faces
            transitions["heights"] = sorted(faces)
        heights = transitions["heights"]
        point = tuple(deepest["xyz_mm"][:2])
        for face_z in heights[bisect_left(heights, z - 1e-6):bisect_right(heights, z + 1e-6)]:
            if not any(geometry._inside_ring(point, face) for face in transitions["faces"][face_z]):
                continue
            # Sample clear of the coincident face and reuse that contour at this height.
            if face_z not in transitions:
                below = face_z - .001
                transitions[face_z] = _section_rings(
                    ([tri for tri in part if min(v[2] for v in tri) <= below < max(v[2] for v in tri)]
                     for part in components), below)
            lower = transitions[face_z]
            if not sum(geometry._inside_ring(point, contour) for contour in lower) % 2:
                continue
            # The floor can cover only part of this opening (e.g. a counterbore).
            import pyclipper as pc
            scale = 1_000_000
            clip = pc.Pyclipper()
            try:
                for contours, kind in (((ring, *islands), pc.PT_SUBJECT), (lower, pc.PT_CLIP)):
                    clip.AddPaths(pc.scale_to_clipper(contours, scale), kind, True)
                voids = clip.Execute2(pc.CT_DIFFERENCE, pc.PFT_EVENODD, pc.PFT_EVENODD).Childs
            except (pc.ClipperException, OverflowError):
                return False
            while voids:
                void = voids.pop()
                holes = [child.Contour for child in void.Childs]
                _opening_overlap(pc.scale_from_clipper(void.Contour, scale),
                                 pc.scale_from_clipper(holes, scale), opening_roads, nozzle, diagnostics, z)
                voids.extend(inner for child in void.Childs for inner in child.Childs)
            return True
        return False

    for z, layer in planes:
        if z in current:
            rings, has_tris = current[z]
        else:
            active = [by_z[z] for by_z in component_slices if by_z[z]]
            rings, has_tris = _section_rings(active, z), bool(active)
            if len(rings_by_z) >= 2048:
                del rings_by_z[next(iter(rings_by_z))]
            current[z] = rings_by_z[z] = rings, has_tris
        verified_sections += bool(rings)
        diagnostics["unresolved_mesh_sections"] += has_tris and not rings
        try:
            checked += section_integrity(rings, coverage[z, layer], nozzle, diagnostics, z,
                                         clearance_roads=roads[z, layer] if foreign_clearance else None,
                                         opening_transition=opening_transition)
        except GeometryFailure as exc:
            feature = dict(exc.feature or {})
            if foreign_clearance and isinstance(exc, HoleIntrusion):
                feature.setdefault("road_object_ids", [])
            raise type(exc)(f"layer {layer} at Z {z:.3f} mm: {exc}",
                            {**feature, "baseline_opening_deviations": diagnostics.get("baseline_opening_deviations", [])}) from exc
    return checked, verified_sections, diagnostics, rings_by_z, transitions

@timed("mesh_verification_s")
def check_geometry(project, plate, a, *, mesh_cache=None, baseline_openings=()):
    mesh_cache = {} if mesh_cache is None else mesh_cache
    ids = {o["id"] for o in project.objects_on_plate(plate)}
    if "placements" not in mesh_cache:
        with timed("mesh_loading_s"):
            parts = [(oid, ms) for oid, ms in geometry.iter_placement_triangles(io.BytesIO(project.data), split_components=True) if oid in ids]
            mesh_cache["placements"] = [(oid, ms[0] if len(ms) == 1 else [t for m in ms for t in m]) for oid, ms in parts]
            mesh_cache["components"] = [ms for _, ms in parts]
    placements = mesh_cache["placements"]
    meshes = [m for _, m in placements]
    native_only = {"source": "native Bambu placement checks", "sampled_layers": 0}
    if not meshes or project.has_shared_objects_across_plates(plate):
        return {**native_only, "reason": "mesh instances cannot be attributed to this plate"}
    if "boxes" not in mesh_cache:
        mesh_cache["boxes"] = [geometry.compute_footprint(m) for m in meshes]
    boxes = mesh_cache["boxes"]
    overlapping = any(not (x1 < u0 or u1 < x0 or y1 < v0 or v1 < y0)
                      for i, (x0, x1, y0, y1) in enumerate(boxes) for u0, u1, v0, v1 in boxes[:i])
    nozzle = float(a.config["nozzle_diameter"].split(",")[0])
    if not math.isfinite(nozzle) or nozzle <= 0:
        raise ValueError("invalid physical nozzle diameter")
    bounds = bed_limits(a) if plate > 1 else None
    grid_x, grid_y = _plate_grid_offset(project, plate, bounds)
    dx, dy = plate_offset(project, plate, a, grid_offset=(grid_x, grid_y))
    if plate > 1:
        x0, x1, y0, y1 = bounds
        if any(l - grid_x < x0 - nozzle or r - grid_x > x1 + nozzle or f - grid_y < y0 - nozzle or b - grid_y > y1 + nozzle
               for l, r, f, b in boxes):
            return {**native_only, "reason": "mesh placement disagrees with native plate grid"}
    owners, schedules = None, {}
    if overlapping or getattr(a, "object_layers", None):
        from .piece_capacity import SUPPORT, placement_labels, split_roads

        by_object = dict(zip((oid for oid, _ in placements), boxes, strict=True))
        try:
            if len(by_object) != len(placements):
                raise ValueError("placement IDs are not unique")
            labels = placement_labels(project, plate, by_object) if a.object_spans else {}
            if overlapping or labels:
                groups = split_roads(a, by_object, (dx, dy), labels, relevant=PART | SUPPORT if overlapping else PART)
                if overlapping:
                    owners = {road: idx for idx, (oid, _) in enumerate(placements) for road in groups[oid]}
                native = getattr(a, "object_layers", {})
                for label, oid in labels.items():
                    schedule = native.get(label, {})
                    if schedule and all(a.layer[i] in schedule for i in groups[oid] if a.features[a.feat[i]] in PART):
                        schedules[oid] = schedule
        except ValueError as exc:
            if overlapping:
                return {**native_only, "reason": f"overlapping object footprints cannot be attributed: {exc}"}
    if any(a.features[f] in PART for f in a.uncertain_extrusion_features):
        raise GeometryEvidenceError("missing footprint evidence: conditional part deposition, unresolved coordinates, extrusion units or flow override")
    if any(a.features[f] in PART and _tool_setting(a.config, "filament_diameter", tool, 0) <= 0
           for f, tool in a.extrusion_mm_by_feature_tool):
        raise GeometryEvidenceError("missing footprint evidence: filament diameter for part deposition")

    part_layers = {k for k, f in zip(a.layer, a.feat) if a.features[f] in PART}
    plate_planes = sorted((a.layers[k]["z"] - a.layers[k]["h"] / 2, k)
                          for k in part_layers if a.layers[k]["h"] > 0)
    placement_planes = [
        sorted((a.layers[k]["z"] - h / 2, k) for k, h in schedules[oid].items())
        if oid in schedules else plate_planes for oid, _ in placements
    ]
    samples = sorted({sample for section in placement_planes for sample in section})
    planes = [z for z, _ in samples]
    roads_by_object = [defaultdict(list) for _ in meshes]
    coverage_roads = [defaultdict(list) for _ in meshes] if overlapping else roads_by_object
    section_boxes = [(l - 1e-6, r + 1e-6, f - 1e-6, b + 1e-6) for l, r, f, b in boxes]
    deposits, thick_bridges = [set() for _ in meshes], a.config.get("thick_bridges") == "1"
    packed_layer_z = array("f", (layer["z"] for layer in a.layers))
    for i, k in enumerate(a.layer):
        if (role := a.features[a.feat[i]]) not in PART:
            continue
        if not math.isfinite(a.layers[k]["h"]) or a.layers[k]["h"] <= 0:
            raise ValueError(f"layer {k}: missing layer height for footprint verification")
        radius = extrusion_width(a, i) / 2
        x, y = (a.x0[i] + a.x1[i]) / 2 + dx, (a.y0[i] + a.y1[i]) / 2 + dy
        z0, z1 = road_z(a, i)
        if z0 == z1 == packed_layer_z[k]:
            z0 = z1 = a.layers[k]["z"]
        zlo, zhi = min(z0, z1), max(z0, z1)
        free = i in getattr(a, "free_strands", ())
        if role == "Bridge" and thick_bridges and not free:
            radius, free = bead_width(a.volume[i], a.path_length_xy[i], z1 - z0, a.height[i], True) / 2, True
        height = 2 * radius if free else a.height[i]
        for idx, (spans, (left, right, front, back)) in enumerate(zip(deposits, boxes)):
            if (owners is None or owners[i] == idx) and left - radius <= x <= right + radius and front - radius <= y <= back + radius:
                spans.add((zlo - height, zhi))
        for j in range(bisect_right(planes, zlo - height + 1e-7), bisect_right(planes, zhi + 1e-7)):
            plane, ax, ay, bx, by, top = planes[j], a.x0[i], a.y0[i], a.x1[i], a.y1[i], z0
            if z1 != z0:
                lo, hi = sorted(((plane - z0) / (z1 - z0), (plane + height - z0) / (z1 - z0)))
                lo, hi = max(0, lo), min(1, hi)
                top = z0 + (z1 - z0) * (lo + hi) / 2
                vx, vy = bx - ax, by - ay
                ax, ay, bx, by = ax + lo * vx, ay + lo * vy, ax + hi * vx, ay + hi * vy
            vertical, corner = abs(plane - (top - height / 2)), min(radius, height / 2)
            sec_r = radius - corner + math.sqrt(max(0, corner**2 - vertical**2))
            ax, ay, bx, by = ax + dx, ay + dy, bx + dx, by + dy
            xmin, xmax, ymin, ymax = _seg_bounds(ax, ay, bx, by, sec_r)
            road = (ax, ay, bx, by, radius * 2, height, role, sec_r)
            if owners is not None:
                road += (placements[owners[i]][0],)
            for idx, (roads, (left, right, front, back)) in enumerate(zip(roads_by_object, section_boxes)):
                if xmax >= left and xmin <= right and ymax >= front and ymin <= back:
                    roads[samples[j]].append(road)
                    if owners is not None and owners[i] == idx:
                        coverage_roads[idx][samples[j]].append(road)

    checked = verified_sections = 0
    verified_by_object, diagnostics = {}, {"unresolved_island_sections": 0, "unresolved_mesh_sections": 0}
    if "required_z" not in mesh_cache:
        mesh_cache["required_z"] = [
            _merged_z_ranges((max(0, min(p[2] for p in t)), max(p[2] for p in t)) for t in m) for m in meshes
        ]
    required_z = mesh_cache["required_z"]
    sections = mesh_cache.setdefault("sections", {})
    transitions = mesh_cache.setdefault("opening_transitions", {})
    tasks = [
        (oid, mesh, spans, roads, coverage_roads[idx], schedules.get(oid), a.layers,
         placement_planes[idx], nozzle, required_z[idx], mesh_cache["components"][idx],
         sections.setdefault(idx, {}), owners is not None, transitions.setdefault(idx, {}),
         float(project.get_effective("slice_closing_radius", oid) or 0), baseline_openings)
        for idx, ((oid, mesh), spans, roads) in enumerate(zip(placements, deposits, roads_by_object))
    ]
    pool = cpu_pool.get()
    futures = [pool.submit(_check_placement_sections, *task) for task in tasks] if pool is not None and len(tasks) > 1 else None
    all_placements_sampled = True
    for idx, task in enumerate(tasks):
        try:
            holes, count, evidence, sections[idx], transitions[idx] = (
                futures[idx].result() if futures is not None else _check_placement_sections(*task))
        except GeometryFailure as exc:
            raise type(exc)(str(exc), {**(exc.feature or {}), "object_id": task[0],
                "baseline_opening_deviations": [*diagnostics.get("baseline_opening_deviations", []),
                                           *(exc.feature or {}).get("baseline_opening_deviations", [])]}) from exc
        checked += holes
        verified_sections += count
        all_placements_sampled &= count > 0
        verified_by_object[task[0]] = verified_by_object.get(task[0], 0) + count
        for name in ("unresolved_island_sections", "unresolved_mesh_sections"):
            diagnostics[name] += evidence[name]
        diagnostics.setdefault("opening_deviations", []).extend(evidence.get("opening_deviations", []))
        diagnostics.setdefault("baseline_opening_deviations", []).extend(evidence.get("baseline_opening_deviations", []))
    deviations = diagnostics.get("opening_deviations", [])
    diagnostics["opening_deviation_sections"] = len(deviations)
    diagnostics["opening_deviation_totals"] = {
        m: sum(d[m] for d in deviations) for m in ("affected_path_mm", "overlap_area_mm2", "layer_equivalent_volume_mm3")
    }
    diagnostics["opening_deviations"] = sorted(deviations, key=lambda d: -d["depth_mm"])[:8]
    return {
        "source": "native Bambu placement and sampled mesh sections", "sampled_layers": len(samples),
        "closed_mesh_sections": verified_sections, "closed_sections_by_object": verified_by_object, **diagnostics,
        "all_placements_sampled": all_placements_sampled,
        "footprint_basis": "commanded volume and local height at native layer midplanes, rounded beads and circular free strands",
        "arc_chord_error_bound_mm": ARC_CHORD_MM,
        "overlap_limit": "per-road areas include overlapping beads, volumes are layer-equivalent",
        "deviations_approximate": True, "checked_hole_sections": checked,
    }
