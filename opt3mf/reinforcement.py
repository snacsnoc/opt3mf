import io
import math
import re
import uuid
import zipfile
from xml.etree import ElementTree as ET

from . import fea, geometry
from .gcode import road_z
from .project import MODEL_SETTINGS, Project
from .runtime import timed
from .section_scoring import PART

_CUBE_VERTS = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
_CUBE_FACES = (
    (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
    (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5),
)
_PROD_NS = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}"


def principal(tensor):
    sx, sy, sz, xy, yz, zx = tensor
    a = [[sx, xy, zx], [xy, sy, yz], [zx, yz, sz]]
    vecs = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    scale = max(map(abs, tensor))
    for _ in range(24):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[p][q]) <= scale * 1e-12:
            break
        angle = math.atan2(2 * a[p][q], a[q][q] - a[p][p]) / 2
        c, s = math.cos(angle), math.sin(angle)
        for m in (a, vecs):
            for row in m:
                row[p], row[q] = c * row[p] - s * row[q], s * row[p] + c * row[q]
        for j in range(3):
            a[p][j], a[q][j] = c * a[p][j] - s * a[q][j], s * a[p][j] + c * a[q][j]
    axis = max(range(3), key=lambda j: abs(a[j][j]))
    return tuple(row[axis] for row in vecs)


@timed("voxel_stress_field_s")
def targets(mesh, cases):
    verts = [p for t in mesh for p in t]
    spans = [max(p[j] for p in verts) - min(p[j] for p in verts) for j in range(3)]
    grid = fea.voxelize(mesh, min(min(spans) / 2, max(spans) / 10), max_voxels=384)
    if grid.unavailable_reason:
        raise ValueError(grid.unavailable_reason)
    field, solved, unavailable = {}, [], set()
    for case in cases:
        result = fea.solve(grid, {"E": 1.0, "rho": 1.0, "nu": 0.3}, section_case=case)
        if reason := result.get("unavailable_reason"):
            if result.get("n_islands"):
                raise ValueError(reason)
            unavailable.add(reason)
            continue
        values = result.get("field", [])
        scale = max((vm for _, vm, _ in values), default=0)
        if scale <= 0:
            continue
        solved.append(case)
        for center, vm, sig in values:
            p = tuple(center)
            if p not in field or vm / scale > field[p][0]:
                field[p] = (vm / scale, sig)
    if len(field) < 2:
        raise ValueError("; ".join(sorted(unavailable)) or "no resolved stress contrast between connected fixture bands")
    hot, half = max(field, key=lambda p: field[p][0]), grid.voxel_mm * 1.05
    cold = min((p for p in field if max(abs(x - y) for x, y in zip(p, hot)) > 2 * half),
               key=lambda p: field[p][0], default=None)
    if cold is None or field[cold][0] >= field[hot][0] - 0.001:
        raise ValueError("stress field has no disjoint donor and reinforcement volumes")
    return dict(
        hot=hot, cold=cold, half_mm=half, direction=principal(field[hot][1]),
        original_vertex=mesh[0][0], normalized_stress=[field[hot][0], field[cold][0]],
        voxel_mm=grid.voxel_mm, resolved_cases=solved, unavailable_cases=sorted(unavailable),
        voxels=[(p, stress, principal(tensor)) for p, (stress, tensor) in field.items()],
    )


def match_mass(allocation, ratio, native_density, nozzle, measured, *, digits: int):
    """Propose one refinement from deposited part volume, including the native walls."""
    densities, error = allocation["densities"], abs(ratio - 1)
    if "cold" not in densities or error <= 0.01:
        return None
    if allocation.get("wall_loops"):
        half = allocation["half_mm"]
        smaller = max(nozzle, round(half * (0.008 / error) ** (1 / 3), 2))
        return {**allocation, "half_mm": smaller} if smaller < half else None

    hot = densities["hot"]
    target = native_density if ratio > 1 else 100
    for row in measured:
        other_ratio = row.get("mass_control", {}).get("part_volume_ratio")
        if other_ratio is None:
            continue
        other = row["recipe"]["allocation"]
        if (other.get("wall_loops") or other["densities"].get("cold") != densities["cold"]
                or any(other.get(k) != allocation.get(k) for k in ("hot", "cold", "half_mm", "direction"))):
            continue
        bound = other["densities"]["hot"]
        if (ratio - 1) * (other_ratio - 1) < 0 and min(hot, target) < bound < max(hot, target):
            target = bound
    mid = round((hot + target) / 2, digits or None)
    return {**allocation, "densities": {**densities, "hot": mid}} if mid != hot else None


def add_modifiers(state, plate, field, rotation):
    objects = state.objects_on_plate(plate)
    if len(objects) != 1 or state.has_shared_objects_across_plates(plate):
        raise ValueError("modifier requires a unique object placement")
    oid = objects[0]["id"]
    mesh = next(m for i, m in geometry.iter_placement_triangles(io.BytesIO(state.data)) if i == oid)
    shift = tuple(a - b for a, b in zip(mesh[0][0], geometry.mat_vec(rotation, field["original_vertex"])))
    with zipfile.ZipFile(io.BytesIO(state.data)) as z:
        xml = z.read(state.model_path)
        all_ids = {
            int(o.attrib["id"]) for f in z.namelist() if f.endswith(".model")
            for o in ET.fromstring(z.read(f)).findall("./{*}resources/*") if "id" in o.attrib
        }
    root = ET.fromstring(xml)
    core, res = root.tag.removesuffix("model"), root.find("{*}resources")
    wrapper = res.find(f"{{*}}object[@id='{oid}']/{{*}}components")
    items = root.findall(f"./{{*}}build/{{*}}item[@objectid='{oid}']")
    if wrapper is None or len(items) != 1:
        raise ValueError("cannot attribute modifier coordinates to one editable component")
    mat, trans = geometry.parse_transform(items[0].get("transform"))
    if any(abs(sum(x * y for x, y in zip(mat[i], mat[j])) - (i == j)) > 1e-5
           for i in range(3) for j in range(3)):
        raise ValueError("modifier placement has scale or shear")
    meta = ET.fromstring(state.model_xml)
    obj = meta.find(f"object[@id='{oid}']")
    if obj is None:
        raise ValueError("missing Bambu modifier owner")

    direction = geometry.mat_vec(rotation, field["direction"])
    angle = round(math.degrees(math.atan2(direction[1], direction[0]))) % 180
    half = field["half_mm"]
    for name, density in field["densities"].items():
        idx = str(max(all_ids) + 1)
        all_ids.add(int(idx))
        uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{state.sha256}/{idx}/{name}"))
        volume = ET.SubElement(ET.SubElement(res, core + "object", id=idx, type="model"), core + "mesh")
        verts = ET.SubElement(volume, core + "vertices")
        for delta in _CUBE_VERTS:
            loc = geometry.mat_vec(rotation, tuple(c + half * d for c, d in zip(field[name], delta)))
            pt = geometry.mat_vec(mat, tuple(x + s - t for x, s, t in zip(loc, shift, trans)))
            ET.SubElement(verts, core + "vertex", {k: f"{v:.8f}" for k, v in zip("xyz", pt)})
        tris = ET.SubElement(volume, core + "triangles")
        for tri in _CUBE_FACES:
            ET.SubElement(tris, core + "triangle", {f"v{i + 1}": str(n) for i, n in enumerate(tri)})
        ET.SubElement(wrapper, core + "component", {"objectid": idx, _PROD_NS + "UUID": uid})
        part = ET.SubElement(obj, "part", id=idx, subtype="modifier_part")
        if name in field.get("wall_loops", {}):
            ET.SubElement(part, "metadata", key="wall_loops", value=str(field["wall_loops"][name]))
        for k, v in (("name", "opt3mf " + name), ("sparse_infill_density", f"{density:g}%"),
                     ("sparse_infill_pattern", "alignedrectilinear"), ("infill_direction", str(angle))):
            ET.SubElement(part, "metadata", key=k, value=v)
    return Project(state.path, data=state.repack(
        {state.model_path: serialize_model(root, xml), MODEL_SETTINGS: ET.tostring(meta, encoding="utf-8")},
        strip_plate=plate,
    ))


def serialize_model(root, source):
    refs = lambda n: [a for a in n.attrib if a.rsplit("}", 1)[-1].lower()
                      in ("requiredextensions", "recommendedextensions")]
    scopes, declarations, aliases, used = [{}], {}, {}, set()

    def fresh(alias):
        while alias in used:
            alias = (alias or "ext") + "_"
        used.add(alias)
        return alias

    targets = ((node, attr) for node in root.iter() for attr in refs(node))
    for event, value in ET.iterparse(io.BytesIO(source), events=["start-ns", "start", "end"]):
        if event == "start-ns":
            prefix, uri = value
            declarations[prefix] = uri
            if uri not in aliases and prefix != "xml":
                aliases[uri] = fresh("ext_" + prefix if re.fullmatch(r"ns[0-9]+", prefix) else prefix)
        elif event == "start":
            scopes.append(scopes[-1] | declarations if declarations else scopes[-1])
            declarations.clear()
            for attr in refs(value):
                node, target_attr = next(targets)
                tokens = []
                for prefix in value.get(attr).split():
                    if prefix not in scopes[-1]:
                        raise ValueError(f"undeclared 3MF extension prefix {prefix!r}")
                    uri = scopes[-1][prefix]
                    if not aliases[uri]:
                        aliases[uri] = fresh("ext")
                    tokens.append(aliases[uri])
                node.set(target_attr, " ".join(tokens))
        else:
            scopes.pop()

    for uri, alias in aliases.items():
        ET.register_namespace(alias, uri)
    emitted = dict(pair for _, pair in ET.iterparse(
        io.BytesIO(ET.tostring(root, encoding="utf-8")), events=["start-ns"]))
    for uri, alias in aliases.items():
        if alias and alias not in emitted:
            root.set("xmlns:" + alias, uri)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def local_volume(a, center, half, offset):
    """Volume fraction of tessellated part centerlines inside the original-frame box."""
    totals = {}
    for i, feature in enumerate(a.feat):
        role = a.features[feature]
        if role not in PART:
            continue
        lo, hi = 0.0, 1.0
        z0, z1 = road_z(a, i)
        for p, q, c, shift in zip((a.x0[i], a.y0[i], z0), (a.x1[i], a.y1[i], z1), center, offset):
            lower, upper, delta = c - shift - half - p, c - shift + half - p, q - p
            if delta:
                t0, t1 = sorted((lower / delta, upper / delta))
                lo, hi = max(lo, t0), min(hi, t1)
            elif not lower <= 0 <= upper:
                hi = lo
                break
        if hi > lo:
            totals[role] = totals.get(role, 0.0) + (hi - lo) * a.volume[i]
    return totals


def redistribution(baseline, candidate, allocation, offset):
    half = allocation["half_mm"]
    ev = {r: {"control_mm3": sum(local_volume(baseline, allocation[r], half, offset).values()),
              "candidate_mm3": sum(local_volume(candidate, allocation[r], half, offset).values())}
          for r in ("hot", "cold")}
    ev["matched"] = (ev["hot"]["candidate_mm3"] > ev["hot"]["control_mm3"] + 1e-6
                     and ev["cold"]["candidate_mm3"] < ev["cold"]["control_mm3"] - 1e-6)
    return ev


def alternate_donor(allocation, voxels, tried, available):
    """Prefer low-stress regions with measured material the modifier can remove."""
    hot, hot_stress, half = allocation["hot"], allocation["normalized_stress"][0], allocation["half_mm"]
    excluded = tried | {tuple(allocation["cold"])}
    candidates = [
        (center, stress) for center, stress, _ in sorted(voxels, key=lambda v: v[1])
        if tuple(center) not in excluded and stress < hot_stress - 0.001
        and max(abs(x - y) for x, y in zip(center, hot)) > 2 * half
    ][:12]
    best = None
    for center, stress in candidates:
        mat = available(center, half)
        removable = mat.get("Sparse infill", 0) + (mat.get("Inner wall", 0) if "cold" in allocation.get("wall_loops", {}) else 0)
        value = removable * (hot_stress - stress)
        if value > 0 and (best is None or value > best[0]):
            best = value, center, stress
    if best is None:
        return None
    _, center, stress = best
    return {"allocation": {**allocation, "cold": center, "normalized_stress": [hot_stress, stress]}}
