"""3MF/STL mesh transforms, printability checks, and orientation math."""

from __future__ import annotations

import math
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from xml.etree import ElementTree as ET

from .project import MODEL_SETTINGS, MODIFIER_SUBTYPES, checked_zip_names, component_path, primary_model_path

try:
    from ._contacts import inside_ring as _native_inside_ring
except ImportError:
    _native_inside_ring = None

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]
Triangle = tuple[Vec3, Vec3, Vec3]
_IDENT: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def parse_transform(text: str | None) -> tuple[Mat3, Vec3]:
    """Parse a 12-number 3MF row-major affine transform (`p' = p @ M + t`)."""
    if text is None:
        return _IDENT, (0.0, 0.0, 0.0)
    a = [float(x) for x in text.split()]
    if len(a) != 12:
        raise ValueError(f"expected 12 numbers in 3MF transform, got {len(a)}")
    return (tuple(a[:3]), tuple(a[3:6]), tuple(a[6:9])), tuple(a[9:])


def _unit(v: Vec3) -> Vec3:
    if not (n := math.hypot(*v)):
        raise ValueError("zero vector")
    return tuple(x / n for x in v)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def plate_origin(plate, count, width, depth):
    row, col = divmod(plate - 1, math.ceil(math.sqrt(max(1, count))))
    return 1.2 * width * col, -1.2 * depth * row


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return tuple(r[0] * v[0] + r[1] * v[1] + r[2] * v[2] for r in m)


def rot_to(src: Vec3, dst: Vec3) -> Mat3:
    """Proper 3x3 rotation matrix taking direction `src` onto `dst`."""
    a, b = _unit(src), _unit(dst)
    v, c = _cross(a, b), min(1.0, max(-1.0, sum(x * y for x, y in zip(a, b))))
    if (sine := math.hypot(*v)) < 1e-12:
        if c > 0.0:
            return _IDENT
        axis = _cross(a, (1.0, 0.0, 0.0))
        x, y, z = _unit(axis if math.hypot(*axis) >= 1e-6 else _cross(a, (0.0, 1.0, 0.0)))
        return ((2*x*x - 1, 2*x*y, 2*x*z), (2*y*x, 2*y*y - 1, 2*y*z), (2*z*x, 2*z*y, 2*z*z - 1))
    axis = tuple(u / sine for u in v)
    skew = ((0.0, -v[2], v[1]), (v[2], 0.0, -v[0]), (-v[1], v[0], 0.0))
    return tuple(tuple((c if i == j else 0.0) + (1.0 - c) * axis[i] * axis[j] + skew[i][j] for j in range(3)) for i in range(3))


def _compose_transforms(mat1: Mat3, trans1: Vec3, mat2: Mat3, trans2: Vec3) -> tuple[Mat3, Vec3]:
    cols = tuple(zip(*mat2))
    return (tuple(tuple(sum(a * b for a, b in zip(row, col)) for col in cols) for row in mat1),
            tuple(sum(a * b for a, b in zip(trans1, col)) + t for col, t in zip(cols, trans2)))


def _transform_vertex(v: Vec3, mat: Mat3, trans: Vec3) -> Vec3:
    return tuple(sum(v[i] * mat[i][axis] for i in range(3)) + trans[axis] for axis in range(3))


def extract_triangles(project_path) -> dict[str, list[Triangle]]:
    triangles: dict[str, list[Triangle]] = {}
    for oid, mesh in iter_placement_triangles(project_path):
        triangles.setdefault(oid, []).extend(mesh)
    return triangles


def iter_placement_triangles(project_path, *, split_components=False):
    """Yield world-space triangles by build item, optionally grouped by component."""
    with zipfile.ZipFile(project_path) as archive:
        names = checked_zip_names(archive)
        if (model_path := primary_model_path(archive, names)) is None:
            return
        suppressed = {
            obj.get("id"): {p.get("id") for p in obj.findall("part") if p.get("subtype") in MODIFIER_SUBTYPES}
            for obj in ET.fromstring(archive.read(MODEL_SETTINGS)).findall("object")
        } if MODEL_SETTINGS in names else {}

        @cache
        def load_model(path):
            root = ET.fromstring(archive.read(path))
            if (unit := root.get("unit", "millimeter")) != "millimeter":
                raise ValueError(f"unsupported geometry unit {unit!r} in {path}; use millimeters")
            return root, {obj.get("id"): obj for obj in root.findall("./{*}resources/{*}object")}

        def collect(path, oid, affine, ancestors, skip):
            node = (path, oid)
            if oid is not None and oid in skip:
                return []
            if node in ancestors:
                raise ValueError(f"cyclic 3MF component reference to object {oid} in {path}")
            if path not in names:
                raise ValueError(f"missing 3MF model file {path} for object {oid}")
            if oid is None or (obj := load_model(path)[1].get(oid)) is None:
                raise ValueError(f"missing 3MF object {oid} in {path}")
            if (mesh := obj.find("{*}mesh")) is not None:
                verts = [_transform_vertex(tuple(float(v.attrib[k]) for k in "xyz"), *affine)
                         for v in mesh.findall("./{*}vertices/{*}vertex")]
                mat = affine[0]
                order = ("v1", "v3", "v2") if sum(a * b for a, b in zip(_cross(mat[0], mat[1]), mat[2])) < 0 else ("v1", "v2", "v3")
                if not (faces := mesh.findall("./{*}triangles/{*}triangle") or mesh.findall("{*}triangle")):
                    raise ValueError(f"empty 3MF mesh for object {oid} in {path}")
                tris = []
                for face in faces:
                    idx = tuple(int(face.attrib[k]) for k in order)
                    if min(idx) < 0 or max(idx) >= len(verts):
                        raise ValueError(f"invalid 3MF triangle index for object {oid} in {path}")
                    tris.append(tuple(verts[i] for i in idx))
                return [tris]
            if not (components := obj.findall("./{*}components/{*}component")):
                raise ValueError(f"3MF object {oid} has no mesh or components in {path}")
            return [m for c in components for m in collect(
                component_path(path, c), c.get("objectid"),
                _compose_transforms(*parse_transform(c.get("transform")), *affine), ancestors | {node}, skip)]

        for item in load_model(model_path)[0].findall("./{*}build/{*}item"):
            if item.get("printable") == "0":
                continue
            oid = item.get("objectid")
            if meshes := collect(component_path(model_path, item), oid, parse_transform(item.get("transform")),
                                 set(), suppressed.get(oid, set())):
                yield oid, (meshes if split_components else
                            meshes[0] if len(meshes) == 1 else [t for m in meshes for t in m])


def compute_footprint(triangles: list[Triangle]) -> tuple[float, float, float, float]:
    """Compute min_x, max_x, min_y, max_y of triangles projected to XY plane."""
    if not triangles:
        return float("inf"), float("-inf"), float("inf"), float("-inf")
    xs, ys = zip(*((v[0], v[1]) for t in triangles for v in t))
    return min(xs), max(xs), min(ys), max(ys)


def compute_slenderness(triangles: list[Triangle]) -> float:
    """Return the height-to-footprint ratio H/sqrt(A)."""
    x0, x1, y0, y1 = compute_footprint(triangles)
    zs = [v[2] for t in triangles for v in t]
    area = (x1 - x0) * (y1 - y0)
    return (max(zs) - min(zs)) / math.sqrt(area) if area > 0 else float("inf")


def _edge_components(triangles: list[Triangle], digits: int = 4) -> list[list[Triangle]]:
    parents, edge_faces = list(range(len(triangles))), {}
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, tri in enumerate(triangles):
        a, b, c = (tuple(round(x, digits) for x in v) for v in tri)
        for u, v in ((a, b), (b, c), (c, a)):
            parents[root(i)] = root(edge_faces.setdefault((u, v) if u < v else (v, u), i))
    groups: dict[int, list[Triangle]] = defaultdict(list)
    for i, tri in enumerate(triangles):
        groups[root(i)].append(tri)
    return list(groups.values())


def support_risk(triangles: list[Triangle], bed_tolerance: float = 0.05) -> bool:
    """Check for elevated downward faces or mesh components clear of the bed."""
    if not triangles or any(max(v[2] for v in t) > bed_tolerance and _triangle_area_nz(*t)[1] < -0.5 for t in triangles):
        return True
    return any(min(v[2] for t in comp for v in t) > bed_tolerance for comp in _edge_components(triangles, 5))


def disconnected_bodies(triangles: list[Triangle]) -> list[list[Triangle]]:
    """Partition triangles into structural bodies by welded edges, sorted by min (z, x, y)."""
    return sorted(_edge_components(triangles, 4), key=lambda b: tuple(min(v[k] for t in b for v in t) for k in (2, 0, 1)))


def _triangle_normal(v1: Vec3, v2: Vec3, v3: Vec3) -> tuple[Vec3, float]:
    n = _cross((v2[0] - v1[0], v2[1] - v1[1], v2[2] - v1[2]), (v3[0] - v1[0], v3[1] - v1[1], v3[2] - v1[2]))
    return n, math.hypot(*n)


def _triangle_area_nz(v1: Vec3, v2: Vec3, v3: Vec3) -> tuple[float, float]:
    (_, _, nz), norm = _triangle_normal(v1, v2, v3)
    return (norm * 0.5, nz / norm) if norm else (0.0, 1.0)


def compute_adaptive_layers(triangles: list[Triangle], base_h: float = 0.2, max_h: float = 0.32,
                            *, min_h: float = 0.08, surface_error_mm: float | None = None,
                            first_h: float | None = None, fine_surfaces: bool = False) -> list[tuple[float, float]]:
    """Return a local layer-height profile bounded by each face's cusp, h * |n_z|."""
    if surface_error_mm is not None and (not math.isfinite(surface_error_mm) or surface_error_mm <= 0):
        raise ValueError("surface error must be positive and finite")
    if not triangles or not all(map(math.isfinite, (base_h, min_h, max_h))) or not (0 < min_h <= max_h and 0 < base_h):
        return []
    zs = [v[2] for t in triangles for v in t]
    min_z, height = min(zs), max(zs) - min(zs)
    if height < min_h:
        return []
    bins = math.ceil(height / min(0.25, max_h))
    step, limits = height / bins, [min(base_h, max_h) if fine_surfaces else max_h] * bins
    for tri in triangles:
        area, signed_nz = _triangle_area_nz(*tri)
        if not (nz := abs(signed_nz)) or not area:
            continue
        lo, hi = min(v[2] for v in tri) - min_z, max(v[2] for v in tri) - min_z
        bed_face = hi <= 1e-8
        limit = base_h if surface_error_mm is None or bed_face else surface_error_mm / nz
        if hi - lo <= base_h:
            limit = min(limit, base_h)
        if fine_surfaces and nz >= 0.25 and not bed_face:
            limit = min(limit, max(min_h, 0.8 * base_h))
        if limit < min_h - 1e-8 or (surface_error_mm is not None and first_h and not bed_face
                                    and lo < first_h - 1e-8 and first_h * nz > surface_error_mm + 1e-8):
            return []
        for i in range(max(0, math.floor((lo - max_h) / step)), min(bins - 1, math.floor((hi + max_h) / step)) + 1):
            limits[i] = min(limits[i], max(min_h, limit))
    heights, delta = [limits[0], *(min(a, b) for a, b in zip(limits, limits[1:])), limits[-1]], 0.04 * step / max_h
    for i in range(1, len(heights)):
        heights[i] = min(heights[i], heights[i - 1] + delta)
    for i in range(len(heights) - 2, -1, -1):
        heights[i] = min(heights[i], heights[i + 1] + delta)
    heights = [max(min_h, math.floor(h * 1e6 + 1e-8) / 1e6) for h in heights]
    profile = [(height if i == bins else i * step, h) for i, h in enumerate(heights)
               if i in (0, bins) or h != heights[i - 1] or h != heights[i + 1]]
    return profile if len(profile) != 2 else [profile[0], (height / 2, heights[0]), profile[1]]


@dataclass(frozen=True)
class Section:
    z0: float
    z1: float
    width: float
    depth: float
    area: float
    components: int
    holes: int
    inertia_x: float
    inertia_y: float


def _slice_loops(triangles: list[Triangle], z: float, *, oriented=False) -> list[list[tuple[float, float]]]:
    edges = Counter()
    for a, b, c in triangles:
        points, start = set(), None
        for u, v in ((a, b), (b, c), (c, a)):
            if descending := u[2] > v[2]:
                u, v = v, u
            if u[2] <= z < v[2]:
                t = (z - u[2]) / (v[2] - u[2])
                pt = (round(u[0] + t * (v[0] - u[0]), 6), round(u[1] + t * (v[1] - u[1]), 6))
                points.add(pt)
                if oriented and descending:
                    start = pt
        if len(points) == 2:
            p, q = points
            edge = (p, q) if p < q else (q, p)
            edges[edge] += -1 if oriented and start == edge[1] else 1
    neighbors = defaultdict(list)
    for (a, b), count in sorted(edges.items()):
        if oriented and abs(count) > 1:
            return []
        if count % 2:
            neighbors[a].append(b); neighbors[b].append(a)
    if any(len(adj) != 2 for adj in neighbors.values()):
        return []
    loops = []
    while neighbors:
        start = next(iter(neighbors))
        ring, pt = [start], neighbors.pop(start)[0]
        while pt != start:
            prev = ring[-1]
            ring.append(pt)
            p, q = neighbors.pop(pt)
            pt = q if p == prev else p
        if len(ring) > 2:
            if oriented:
                dirs = {edges[(a, b)] if a < b else -edges[(b, a)] for a, b in zip(ring, ring[1:] + ring[:1])}
                if len(dirs) != 1:
                    return []
                if -1 in dirs:
                    ring.reverse()
            loops.append(ring)
    return loops


def _inside_ring(point, ring):
    if _native_inside_ring is not None and (inside := _native_inside_ring(point, ring)) is not NotImplemented:
        return inside
    x, y = point
    return sum((ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay)
               for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1])) % 2 == 1


def _section(z0, z1, loops) -> Section | None:
    if not loops:
        return None
    xs, ys = zip(*(pt for loop in loops for pt in loop))
    low_x, low_y = min(xs), min(ys)
    totals, components, holes = [0.0] * 5, 0, 0
    for ring in loops:
        depth = sum(_inside_ring(ring[0], other) for other in loops if other is not ring)
        local = [(x - low_x, y - low_y) for x, y in ring]
        w = [sum(vals) for vals in zip(*((
            c / 2, (x + u) * c / 6, (y + v) * c / 6, (y*y + y*v + v*v) * c / 12, (x*x + x*u + u*u) * c / 12,
        ) for (x, y), (u, v) in zip(local, local[1:] + local[:1]) for c in (x * v - u * y,)))]
        if abs(w[0]) <= 1e-10:
            continue
        sign = (-1 if w[0] < 0 else 1) * (-1 if depth % 2 else 1)
        totals = [t + sign * v for t, v in zip(totals, w)]
        holes += depth % 2
        components += 1 - depth % 2
    area, mx, my, ix, iy = totals
    return Section(z0, z1, max(xs) - low_x, max(ys) - low_y, area, components, holes,
                   max(0, ix - my**2 / area), max(0, iy - mx**2 / area)) if area > 0 else None


def triangles_by_plane(planes, triangles, bounds):
    """Bucket triangles at sorted heights in the interval lo <= z < hi."""
    slices = [[] for _ in planes]
    for tri, (lo, hi) in zip(triangles, bounds):
        for i in range(bisect_left(planes, lo), bisect_left(planes, hi)):
            slices[i].append(tri)
    return slices


def section_bands(triangles: list[Triangle]) -> list[Section]:
    """Sample closed horizontal contours, respecting planar height landmarks."""
    if not triangles:
        return []
    bounds = [(min(v[2] for v in t), max(v[2] for v in t)) for t in triangles]
    low = min(a for a, _ in bounds)
    if (height := max(b for _, b in bounds) - low) <= 0:
        return []
    count = max(1, math.ceil(height / max(1.0, height / 20)))
    landmarks = Counter()
    for tri, (lo, hi) in zip(triangles, bounds):
        if hi == lo and low < lo < low + height:
            landmarks[lo - low] += _triangle_normal(*tri)[1] * 0.5
    planes = sorted({height * i / count for i in range(count + 1)}
                    | {z for z, _ in sorted(landmarks.items(), key=lambda p: (-p[1], p[0]))[:20]})
    bands = [(a, b) for a, b in zip(planes, planes[1:]) if b - a > 1e-6]
    heights = [low + (a + b) / 2 for a, b in bands]
    return [sec for (a, b), z, tris in zip(bands, heights, triangles_by_plane(heights, triangles, bounds))
            if (sec := _section(a, b, _slice_loops(tris, z)))]


def reinforcement_bands(sections: list[Section], layer_height: float, wall_loops: int, *, experimental=False) -> list:
    """Add a wall at interior sections with low material area or a weak axis."""
    if not sections or (not experimental and wall_loops >= 4):
        return []
    height = sections[-1].z1
    if not (interior := [s for s in sections if 0.1 * height <= (s.z0 + s.z1) / 2 <= 0.85 * height]):
        return []
    max_area, max_weak = max(s.area for s in interior), max(min(s.inertia_x, s.inertia_y) for s in interior)
    return [(s.z0, s.z1, layer_height, {"wall_loops": str(wall_loops + 1)})
            for s in interior if s.area <= 0.65 * max_area or (max_weak > 0 and min(s.inertia_x, s.inertia_y) <= 0.4 * max_weak)]


def compute_z_bands(triangles: list[Triangle], *, profile: list[tuple[float, float]], object_id: int = 1
                    ) -> dict[int, list[tuple[float, float, float, dict[str, str]]]]:
    """Overlay overhang speeds with heights from the same bounded layer profile."""
    if not profile:
        return {object_id: []}
    min_z, height = min(v[2] for t in triangles for v in t), profile[-1][0]
    band_h, spans, bands = max(5.0, height / 10), list(zip(profile, profile[1:])), []
    overhang_speeds = {"overhang_2_4_speed": "40", "overhang_3_4_speed": "25",
                       "overhang_4_4_speed": "15", "bridge_speed": "40"}
    for i in range(math.ceil(height / band_h)):
        start, end, total, overhang = i * band_h, min(height, (i + 1) * band_h), 0.0, 0.0
        for tri in triangles:
            if max(v[2] for v in tri) > min_z + start and min(v[2] for v in tri) < min_z + end:
                area, nz = _triangle_area_nz(*tri)
                total += area
                overhang += area * (nz < -0.5)
        speeds = overhang_speeds if overhang > 0.2 * total else {}
        bands.extend((lower, upper, min(h0, h1), dict(speeds)) for (lo, h0), (hi, h1) in spans
                     if (lower := round(max(start, lo), 4)) < (upper := round(min(end, hi), 4)))
    return {object_id: bands}


def propose_orientations(triangles: list[Triangle], bed: float | Vec3 = 180.0, limit: int = 5) -> list[Mat3]:
    """Propose part orientations worth slicing, best first."""
    if not triangles:
        return []
    bed_x, bed_y, bed_z = bed if isinstance(bed, tuple) else (bed,) * 3
    points, faces, clusters = tuple({v for t in triangles for v in t}), [], []
    for tri in triangles:
        (nx, ny, nz), norm = _triangle_normal(*tri)
        if not norm:
            continue
        n, area = (nx / norm, ny / norm, nz / norm), norm * 0.5
        faces.append((n, area, tri))
        for i, (cn, cw) in enumerate(clusters):
            if n[0] * cn[0] + n[1] * cn[1] + n[2] * cn[2] > 0.95:
                clusters[i] = (cn, cw + area); break
        else:
            clusters.append((n, area))
    clusters.sort(key=lambda c: -c[1])
    down = (0.0, 0.0, -1.0)
    axes = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), down)
    candidates = [rot_to(v, down) for v in (*axes, *(n for n, _ in clusters[:3]))]
    seen, scored, total_area = {((1, 0, 0), (0, 1, 0), (0, 0, 1))}, [], sum(a for _, a, _ in faces) or 1.0
    for tilt in candidates:
        turned, (zx, zy, zz) = [mat_vec(tilt, pt) for pt in points], tilt[2]
        zs = [p[2] for p in turned]
        z0, height = min(zs), max(zs) - min(zs)
        contact = support = surface = 0.0
        for (nx, ny, nz), area, face in faces:
            nz = zx * nx + zy * ny + zz * nz
            if all(abs(zx * x + zy * y + zz * z - z0) <= 0.05 for x, y, z in face):
                contact += area
            elif nz < -0.5:
                support += area * -nz
            if 0 < abs(nz) < 0.999:
                surface += area * abs(nz)
        score = height / bed_z + (0.4 * support + 0.1 * surface - 0.15 * contact) / total_area
        variants = []
        for deg in (0, 30, -30, 45, 90):
            c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            x, y = zip(*((px * c - py * s, px * s + py * c) for px, py, _ in turned))
            w, d = max(x) - min(x), max(y) - min(y)
            if w > bed_x + 1e-6 or d > bed_y + 1e-6 or height > bed_z + 1e-6:
                continue
            r = (tuple(c * a - s * b for a, b in zip(tilt[0], tilt[1])),
                 tuple(s * a + c * b for a, b in zip(tilt[0], tilt[1])), tilt[2])
            key = tuple(tuple(round(v, 6) for v in row) for row in r)
            if key not in seen:
                variants.append((max(w, d), abs(deg), w * d, key, r))
        if variants:
            width, yaw, _, key, rot = min(variants)
            seen.add(key)
            scored.append((round(score, 6), round(height, 6), width, yaw, rot))
    return [entry[-1] for entry in sorted(scored)[:limit]]
