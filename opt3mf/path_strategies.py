"""Propose toolpath edits from Studio's extrusion paths and the placed mesh."""

import math
from functools import cache

from .deposition import Region, Stroke, Variant
from .gcode import _tool_setting
from .quality import _point_segment


PROJECTED_SURFACE = "projected top surface"
REGIONAL_STRATEGIES = ("principal-direction infill", "stress-graded infill", "stress-directed roads", PROJECTED_SURFACE)


def experimental_proposals(groups, space, field, stress_voxels, transform):
    base = space.source
    principal, graded, directed, projected = REGIONAL_STRATEGIES

    @cache
    def sampler():
        if stress_voxels:
            return _stress_lookup(stress_voxels, transform)

    if field:
        yield principal, lambda: principal_chords(groups, field, sampler(), transform, base.config)
        yield graded, lambda: graded_infill(groups, field, sampler(), base.config)
        yield directed, lambda: stress_paths(groups, field, transform, base.config)
    yield projected, lambda: projected_surface(groups, space)


def placement_proposals(state, plate, base, paths, groups, env, stress, *, hole_infill=False):
    from collections import defaultdict
    from . import deposition, geometry, regions
    from .geometry_checks import plate_offset
    from .piece_capacity import placement_labels, placements, split_roads
    from .section_scoring import PART

    meshes = placements(state, plate)
    offset = plate_offset(state, plate, base)
    single = len(state.objects_on_plate(plate)) == 1
    if not single:
        boxes = {oid: geometry.compute_footprint(part) for oid, part in meshes.items()}
        owned = split_roads(base, boxes, offset, placement_labels(state, plate, meshes), relevant=PART)
    targets = state.editable_objects(plate)
    indices = state.object_indices()
    _, _, protected_regions = regions.existing_regions(state)
    if not single:
        owners = {i: oid for oid, roads in owned.items() for i in roads}
        by_placement = defaultdict(list)
        for group in groups:
            oid = owners.get(group[0].first_segment)
            if oid is not None and all(owners.get(move.first_segment) == oid for move in group):
                by_placement[oid].append(group)
    for oid, mesh in meshes.items():
        if oid not in targets or indices.get(oid) in protected_regions:
            continue
        local_groups = groups if single else by_placement.get(oid)
        if not local_groups:
            continue
        local_field, voxels, rotation, transform_offset = stress(oid, mesh, offset, local_groups)

        def transform(center, direction):
            return (tuple(v - o for v, o in zip(geometry.mat_vec(rotation, center), transform_offset)),
                    geometry.mat_vec(rotation, direction))

        # Keep the full motion trace so clearance includes neighboring placements.
        space = deposition.PrintSpace(mesh, offset, base, paths, env)
        for name, propose in experimental_proposals(local_groups, space, local_field, voxels, transform):
            yield oid, space, name, propose

        if hole_infill:
            yield oid, space, HOLE_INFILL, lambda g=local_groups, s=space: hole_flanks(g, s)


HOLE_INFILL = "hole flank infill"


def hole_flanks(groups, space):
    """Move filament along backed sparse roads beside an opening, keeping each strand continuous."""
    from .geometry import _inside_ring

    @cache
    def holes(z):
        rings = space.sections(z)
        dx, dy = space.offset
        return [[(x - dx, y - dy) for x, y in ring] for ring in rings
                if sum(_inside_ring(ring[0], other) for other in rings if other is not ring) % 2]

    roads = [m for group in groups for m in group if m.feature == "Sparse infill"]

    def lane(m):
        return m.tool, tuple(sorted((m.start[:2], m.end[:2])))

    tops = {(lane(m), round(m.end[2], 6)) for m in roads}
    bottoms = {(lane(m), round(m.end[2] - m.height, 6)) for m in roads}
    regions = []
    for m in roads:
        key, z = lane(m), m.end[2]
        if (key, round(z - m.height, 6)) not in tops or (key, round(z, 6)) not in bottoms:
            continue
        x, y = m.start[:2]
        dx, dy = m.end[0] - x, m.end[1] - y
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        intervals = []
        for ring in holes(round(z - m.height / 2, 7)):
            rel = [(px - x, py - y) for px, py in ring]
            across = [px * uy - py * ux for px, py in rel]
            gap = max(min(across), -max(across))
            if not m.width / 2 < gap <= max(across) - min(across):
                continue
            along = [px * ux + py * uy for px, py in rel]
            lo, hi = min(along), max(along)
            if 0 < lo < hi < length:
                intervals.append((gap, lo, hi))
        if not intervals:
            continue
        _, lo, hi = min(intervals)
        # Thicken the portion alongside the hole, paid for by the rest of this road.
        weights = (0.95, 1.10, 0.95)
        spans = (lo, hi - lo, length - hi)
        dose = (m.end[3] - m.start[3]) / sum(d * w for d, w in zip(spans, weights))
        area, flow = _tool_flow(space.source.config, m.tool)
        if min(area, flow) <= 0:
            raise ValueError("unresolved hole flank flow envelope")
        ends = ((x + ux * lo, y + uy * lo, z), (x + ux * hi, y + uy * hi, z), m.end[:3])
        strokes = tuple(Stroke(end, d * dose * w, min(m.feed, 0.999 * flow / (area * dose * w)), m.height)
                        for end, d, w in zip(ends, spans, weights))
        regions.append(Region((m,), strokes))
    if not regions:
        raise ValueError("no stacked sparse roads flank a mesh opening")
    return Variant(HOLE_INFILL, tuple(regions), {})


def _native(m, *, scale=1.0, speed=None, z=None, height=None):
    return Stroke((*m.end[:2], m.end[2] if z is None else z), (m.end[3] - m.start[3]) * scale,
                  m.feed if speed is None else speed, m.height if height is None else height)


def _tool_flow(config, tool):
    area = math.pi * (_tool_setting(config, "filament_diameter", tool, 0) / 2) ** 2
    return area, _tool_setting(config, "filament_max_volumetric_speed", tool, 0)


def stress_paths(groups, field, transform, config):
    if not field:
        raise ValueError("stress direction unavailable for this load fixture")
    hot, direction = transform(field["hot"], field["direction"])
    n = math.hypot(*direction[:2])
    if n < 0.05:
        raise ValueError("principal direction is normal to the deposition plane")
    axis = tuple(v / n for v in direction[:2])
    candidates = sorted((g for g in groups if g[0].feature == "Sparse infill" and len(g) >= 3),
                        key=lambda g: min(math.dist(m.end[:3], hot) for m in g))
    regions = []
    for group in candidates[:16]:
        if min(math.dist(m.end[:3], hot) for m in group) > field["half_mm"] * 3:
            continue
        e = [m.end[3] - m.start[3] for m in group]
        pts = [group[0].start[:2], *(m.end[:2] for m in group)]
        for i in range(1, len(pts) - 1):
            p = pts[i]
            offset = sum((v - u) * k for u, v, k in zip(pts[i - 1], pts[i + 1], axis))
            shift = min(0.18, math.dist(pts[i - 1], p) / 5, math.dist(pts[i + 1], p) / 5)
            pts[i] = tuple(v + k * math.tanh(offset) * shift for v, k in zip(p, axis))
        weights = []
        for original, p, q in zip(e, pts, pts[1:]):
            length = math.dist(p, q)
            if not length:
                break
            alignment = abs(sum((b - a) * k for a, b, k in zip(p, q, axis))) / length
            weights.append(original * (0.85 + 0.35 * alignment))
        if len(weights) != len(group) or not sum(weights):
            continue
        ratio = sum(e) / sum(weights)
        fil_area, flow = _tool_flow(config, group[0].tool)
        strokes = tuple(
            Stroke((*q, m.end[2]), w * ratio,
                   min(m.feed, flow * math.dist(p, q) / (w * ratio * fil_area)) * 0.999, m.height)
            for m, p, q, w in zip(group, pts, pts[1:], weights)
        )
        regions.append(Region(group, strokes))
    if not regions:
        raise ValueError("no connected sparse road chain in the high-stress region")
    return Variant("stress-directed roads", tuple(regions), dict(principal_xy=axis, hot_xyz=hot))


def _stress_lookup(voxels, transform):
    from scipy.spatial import cKDTree

    samples = [(center, stress, axis) for point, stress, direction in voxels
               for center, axis in (transform(point, direction),)]
    tree = cKDTree([center for center, _, _ in samples])

    def nearest(point, radius):
        indices = tree.query_ball_point(point, math.nextafter(radius, math.inf), p=math.inf, return_sorted=True)
        index = min(indices, key=lambda i: math.dist(samples[i][0], point), default=None)
        if index is not None and math.dist(samples[index][0], point) <= radius:
            return samples[index]

    return nearest


def principal_chords(groups, field, nearest, transform, config):
    """Replace the inside of an infill bend with a strut parallel to its local principal stress."""
    if not field or nearest is None:
        raise ValueError("no resolved voxel stress directions")
    hot, _ = transform(field["hot"], field["direction"])
    groups = sorted((g for g in groups if len(g) >= 2 and g[0].feature == "Sparse infill"),
                    key=lambda g: min(math.dist(m.end[:3], hot) for m in g[:-1]))
    regions, struts = [], []
    for group in groups[:32]:
        for left, right in zip(group, group[1:]):
            corner = left.end[:3]
            if math.dist(corner, hot) > 3 * field["half_mm"]:
                continue
            hit = nearest(corner, field["voxel_mm"])
            if hit is None:
                continue
            center, stress, direction = hit
            if stress < 0.25 or math.hypot(*direction[:2]) < 0.25:
                continue
            u = [b - a for a, b in zip(left.start[:2], corner)]
            v = [b - a for a, b in zip(corner, right.end[:2])]
            ux = u[0] * direction[1] - u[1] * direction[0]
            vx = v[0] * direction[1] - v[1] * direction[0]
            if ux * vx >= 0:
                continue
            ratio = -ux / vx
            width = min(left.width, right.width)
            trim = min(0.75, 0.75 / ratio, 3 * width / max(math.hypot(*u), ratio * math.hypot(*v)))
            f, g = trim * stress, trim * stress * ratio
            p = tuple(c - f * d for c, d in zip(corner, u)) + (corner[2],)
            q = tuple(c + g * d for c, d in zip(corner, v)) + (corner[2],)
            length = math.dist(p, q)
            if length < width or _point_segment(*corner[:2], *p[:2], *q[:2]) < width / 6:
                continue
            e1, e2 = left.end[3] - left.start[3], right.end[3] - right.start[3]
            e = f * e1 + g * e2
            area, flow = _tool_flow(config, left.tool)
            if area <= 0 or flow <= 0:
                raise ValueError("no resolved infill flow limit")
            if e * area / (length * left.height) > 1.5 * width:
                continue
            speed = min(left.feed, right.feed, 0.999 * flow * length / (e * area))
            strokes = (Stroke(p, (1 - f) * e1, left.feed, left.height),
                       Stroke(q, e, speed, left.height), _native(right, scale=1 - g))
            regions.append(Region((left, right), strokes))
            struts.append(dict(start=p, end=q, voxel=center, normalized_stress=stress, principal_direction=direction))
            break
    if not regions:
        raise ValueError("no sparse bend admits a resolved local principal-direction strut")
    return Variant("principal-direction infill", tuple(regions), dict(struts=struts))


def graded_infill(groups, field, nearest, config):
    """Exchange filament along continuous sparse roads according to local voxel stress."""
    if not field or nearest is None:
        raise ValueError("no resolved voxel stress field")
    cell = field["voxel_mm"]
    radius = cell * math.sqrt(3) / 2
    offers = []
    for group in groups:
        if group[0].feature != "Sparse infill":
            continue
        for m in group:
            start, end = m.start[:3], m.end[:3]
            length = math.dist(start, end)
            if length < max(cell, 5 * m.width):
                continue

            def point(f):
                return tuple(p + (q - p) * f for p, q in zip(start, end))

            choices = [(s, j) for j in (1, 2, 3) if (s := nearest(point((j + 0.5) / 5), radius)) is not None]
            if len(choices) < 2:
                continue
            donor, lo = min(choices, key=lambda pair: pair[0][1])
            receiver, hi = max(choices, key=lambda pair: pair[0][1])
            contrast = receiver[1] - donor[1]
            alignment = abs(sum((q - p) * d for p, q, d in zip(start, end, receiver[2]))) / length
            if contrast < 0.15 or alignment < 0.5:
                continue
            dose = (m.end[3] - m.start[3]) / 5
            area, flow = _tool_flow(config, m.tool)
            if min(area, flow) <= 0:
                raise ValueError("unresolved graded infill extrusion envelope")
            minimum = math.pi * m.height**2 / 4 * length / (5 * area)
            moved = min(dose * 0.3 * contrast * alignment, dose - minimum)
            if moved <= 1e-5:
                continue
            strokes = tuple(
                Stroke(point((j + 1) / 5), e, min(m.feed, 0.999 * flow * length / (5 * e * area)), m.height)
                for j in range(5) for e in (dose + (moved if j == hi else -moved if j == lo else 0.0),)
            )
            offers.append((Region((m,), strokes), dict(
                moved_mm3=moved * area, donor_xyz=point((lo + 0.5) / 5), receiver_xyz=point((hi + 0.5) / 5),
                donor_stress=donor[1], receiver_stress=receiver[1], alignment=alignment, line=m.line,
            )))
    offers.sort(key=lambda pair: -pair[1]["moved_mm3"])
    selected = offers[:32]
    if not selected:
        raise ValueError("no continuous sparse road crosses a resolved stress gradient")
    return Variant("stress-graded infill", tuple(r for r, _ in selected),
                   dict(transfers=[t for _, t in selected],
                        redistributed_mm3=sum(t["moved_mm3"] for _, t in selected)))


def projected_surface(groups, space):
    from .fea import _ray_z_hit

    if not all(math.isfinite(space.env.get(k) or 0) and (space.env.get(k) or 0) > 0
               for k in ("head_radius_mm", "carriage_height_mm")):
        raise ValueError("stock printhead clearance dimensions unavailable")
    dx, dy = space.offset
    for g in groups:
        if g[0].feature != "Top surface":
            continue
        strokes, surface_heights = [], []
        start = last = g[0].start[:3]
        for point, m in [(start, g[0]), *((m.end[:3], m) for m in g)]:
            x, y, z = point
            surfaces = []
            for _, tri in space.faces[math.floor((x + dx) / 4), math.floor((y + dy) / 4)]:
                hit = _ray_z_hit(*tri, x + dx, y + dy)
                if hit is not None:
                    u, v, w = tri
                    ux, uy, uz = (b - a for a, b in zip(u, v))
                    vx, vy, vz = (b - a for a, b in zip(u, w))
                    nz = ux * vy - uy * vx
                    if abs(nz) > 1e-10:
                        surfaces.append((hit, math.hypot(uy * vz - uz * vy, uz * vx - ux * vz) / abs(nz)))
            if not surfaces:
                break
            hit, slope = max(surfaces)
            surface = hit - slope * max(m.width, space.nozzle) / 2 - 1e-5
            if abs(surface - z) > m.height or slope > 0.25:
                break
            end = (x, y, surface)
            surface_heights.append(surface)
            if point is start:
                if abs(surface - z) > 1e-6:
                    strokes.append(Stroke(end, 0, 8, m.height))
            else:
                factor = math.dist(last, end) / math.dist(m.start[:3], m.end[:3])
                strokes.append(Stroke(end, (m.end[3] - m.start[3]) * factor, m.feed, m.height))
            last = end
        else:
            relief = max(surface_heights) - min(surface_heights)
            if relief <= 0.015:
                continue
            if last != g[-1].end[:3]:
                strokes.append(Stroke(g[-1].end[:3], 0, 8, g[-1].height))
            ratio = sum(m.end[3] - m.start[3] for m in g) / sum(s.filament for s in strokes)
            matched = tuple(Stroke(s.xyz, s.filament * ratio, s.speed, s.height) for s in strokes)
            return Variant(PROJECTED_SURFACE, (Region(g, matched),),
                           dict(relief_mm=relief, projection="upper mesh intersection", head="stock conservative lower plane"))
    raise ValueError("no accessible shallow top raster with measurable mesh relief")


def rewrite_envelope(state, plate, config, filaments):
    from .gcode import envelope
    from .routing import resolve_machine_preset
    from .sliced_package import _plate

    if _plate(state._root(), "plater_id", plate).find("metadata[@key='locked'][@value='true']") is not None:
        raise ValueError("plate is locked")
    if config.get("print_sequence") != "by layer":
        raise ValueError("requires by-layer slicing")
    if filaments != 1 or len(str(config.get("nozzle_diameter", "")).split(",")) != 1:
        raise ValueError("requires one resolved nozzle and filament")
    machine, _, _ = resolve_machine_preset(state.info()["printer"], config)
    return envelope(config, machine, 0)
