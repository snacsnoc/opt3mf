"""Rotate a placed mesh while preserving the rest of its 3MF project."""

import io
import math
import re
import zipfile
from xml.etree import ElementTree as ET

from . import geometry
from .project import NS_CORE, PLAIN_MODEL, Project, component_path


def _rotate_vertices(vertices: list[tuple[float, float, float]], rot_matrix: tuple,
                     center: tuple[float, float, float]) -> list[tuple[float, float, float]]:
    """Apply row-vector rotation about *center* (v' = R·(v-c) + c)."""
    cx, cy, cz = center
    return [tuple(a + c for a, c in zip(geometry.mat_vec(rot_matrix, (x - cx, y - cy, z - cz)), center))
            for x, y, z in vertices]


def _build_bbox(vertices: list[tuple[float, float, float]]) -> tuple[float, float, float, float, float, float]:
    """Return (min_x, max_x, min_y, max_y, min_z, max_z)."""
    xs, ys, zs = zip(*vertices)
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _find_object_end(content: str, start: int) -> int:
    """Index just past the ``</object>`` tag closing the element at *start*."""
    if (open_end := content.find(">", start)) == -1:
        return len(content)
    pos, depth = open_end + 1, 1
    while pos < len(content):
        next_open = content.find("<object", pos)
        next_close = content.find("</object>", pos)
        if next_close == -1:
            return len(content)
        if next_open != -1 and next_open < next_close:
            tag_end = content.find(">", next_open)
            if tag_end != -1 and content[tag_end - 1] == "/":
                pos = tag_end + 1
                continue
            depth += 1
            pos = next_open + 7
        else:
            depth -= 1
            pos = next_close + 9
            if depth == 0:
                return pos
    return len(content)


def _object_span(content: str, obj_id: str) -> tuple[int, int] | None:
    """(start, end) character span of the ``<object id="obj_id">`` element."""
    m = re.search(r'<object\b[^>]*?\bid="' + re.escape(obj_id) + r'"[^>]*?>', content)
    return (m.start(), _find_object_end(content, m.start())) if m else None


def _rotation_targets(root: ET.Element, obj_id: str, model_path: str = PLAIN_MODEL) -> list[tuple[str, str]]:
    """Return the object or its immediate component references for a mesh rewrite."""
    for obj in root.findall("./{*}resources/{*}object"):
        if obj.get("id") == obj_id:
            if obj.find("{*}mesh") is not None:
                return [(model_path, obj_id)]
            return [(component_path(model_path, c), c.attrib["objectid"])
                    for c in obj.findall("./{*}components/{*}component") if c.get("objectid")]
    return []


def _mesh_used_elsewhere(archive: zipfile.ZipFile, scene: ET.Element,
                         obj_id: str, target: tuple[str, str], model_path: str) -> bool:
    """Treat unresolved build references as unsafe for a shared-mesh rewrite."""
    objects, resolved = {}, {}

    def uses_target(path, oid, ancestors):
        node = (path, oid)
        if node in ancestors or oid is None:
            raise ValueError("invalid component reference")
        if node in resolved:
            return resolved[node]
        if path not in objects:
            root = scene if path == model_path else ET.fromstring(archive.read(path))
            entries = root.findall("./{*}resources/{*}object")
            objects[path] = {obj.get("id"): obj for obj in entries}
            if len(objects[path]) != len(entries):
                raise ValueError("duplicate object ID")
        obj = objects[path][oid]
        comps, mesh = obj.findall("./{*}components/{*}component"), obj.find("{*}mesh")
        if mesh is not None and not comps:
            result = node == target
        elif comps and mesh is None:
            result = any([uses_target(component_path(path, c), c.get("objectid"), ancestors | {node}) for c in comps])
        else:
            raise ValueError("object has no unambiguous geometry")
        resolved[node] = result
        return result

    selected = 0
    try:
        for item in scene.findall("./{*}build/{*}item"):
            path, oid = component_path(model_path, item), item.get("objectid")
            used = uses_target(path, oid, set())
            if (path, oid) == (model_path, obj_id):
                selected += 1
                if not used:
                    return True
            elif used:
                return True
    except (KeyError, ValueError, ET.ParseError, zipfile.BadZipFile, RecursionError):
        return True
    return selected != 1


def _uniform_scale(m: geometry.Mat3) -> float | None:
    """Return the scale of a proper rotation times a positive scalar."""
    lengths = tuple(math.hypot(*row) for row in m)
    scale = lengths[0]
    if not math.isfinite(scale) or scale <= 0 or any(not math.isclose(l, scale, rel_tol=1e-6) for l in lengths):
        return None
    rows = tuple(tuple(v / scale for v in row) for row in m)
    if any(abs(sum(x * y for x, y in zip(r, o))) > 1e-6 for i, r in enumerate(rows) for o in rows[:i]):
        return None
    return scale if sum(x * y for x, y in zip(geometry._cross(rows[0], rows[1]), rows[2])) > 0 else None


def _centre(bbox) -> tuple[float, float, float]:
    return ((bbox[0] + bbox[1]) / 2.0, (bbox[2] + bbox[3]) / 2.0, (bbox[4] + bbox[5]) / 2.0)


def _placement(settings: ET.Element | None, scene: ET.Element, obj_id: str, model_path=PLAIN_MODEL):
    """Resolve placement only when both representations are supported."""
    items = [it for it in scene.findall("./{*}build/{*}item")
             if it.get("objectid") == obj_id and component_path(model_path, it) == model_path]
    if settings is not None:
        items.extend(it for it in settings.iterfind(".//{*}assemble_item") if it.get("object_id") == obj_id)
    placement = None
    for item in items:
        if (text := item.get("transform")) is None:
            continue
        try:
            linear, trans = geometry.parse_transform(text)
        except ValueError:
            return None
        if _uniform_scale(linear) is None or not all(map(math.isfinite, trans)):
            return None
        if placement is None:
            placement = linear, trans
    return placement or geometry.parse_transform(None)


def rotation_bed(project: Project, plate: int) -> tuple[float, float, float, float, float] | None:
    try:
        corners = {tuple(map(float, p.split("x"))) for p in project.print_settings["printable_area"]}
        xs, ys = zip(*corners)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        height = float(project.get_effective("printable_height"))
    except (KeyError, ValueError, AttributeError, TypeError):
        return None
    if (not all(map(math.isfinite, (x0, x1, y0, y1, height))) or x0 >= x1 or y0 >= y1 or height <= 0
            or corners != {(x0, y0), (x1, y0), (x1, y1), (x0, y1)}):
        return None
    dx, dy = geometry.plate_origin(plate, len(project.info()["plates"]), x1 - x0, y1 - y0)
    return x0 + dx, x1 + dx, y0 + dy, y1 + dy, height


def create_rotated_3mf(project: Project, obj_id: str, rot_matrix: tuple, plate: int = 1, *, diagnose=False) -> bytes | None:
    """Create a new .3mf with *obj_id*'s mesh rotated by *rot_matrix*, keeping it on its plate."""
    def reject(reason="unresolved placement or mesh"):
        if diagnose:
            raise ValueError(f"pose rejected: {reason}")
        return None

    data, model_path = project.data, project.model_path
    if not data or not model_path:
        return reject()
    assigned = [p["plate"] for p in project.info()["plates"] if obj_id in p["objects"]]
    if assigned and assigned != [plate]:
        return reject()
    with zipfile.ZipFile(io.BytesIO(data), "r") as zin:
        try:
            scene = zin.read(model_path)
            model_xml = scene.decode("utf-8")
            root = ET.fromstring(scene)
        except (KeyError, ValueError, ET.ParseError):
            return reject()
        targets = _rotation_targets(root, obj_id, model_path)
        if len(targets) != 1 or _mesh_used_elsewhere(zin, root, obj_id, targets[0], model_path):
            return reject()
        path, mesh_id = targets[0]
        text = model_xml if path == model_path else (zin.read(path).decode("utf-8") if path in zin.namelist() else "")
    if (placement := _placement(project._root(), root, obj_id, model_path)) is None:
        return reject("unsupported build or assembly transform")
    world, trans = placement
    wrapper = next((o for o in root.findall("./{*}resources/{*}object") if o.get("id") == obj_id), None)
    if wrapper is not None and (comps := wrapper.findall("./{*}components/{*}component")):
        try:
            local, offset = geometry.parse_transform(comps[0].get("transform"))
        except ValueError:
            return reject("unsupported component transform")
        if _uniform_scale(local) is None or not all(map(math.isfinite, offset)):
            return reject("unsupported component transform")
        world, trans = geometry._compose_transforms(local, offset, world, trans)
    if (span := _object_span(text, mesh_id)) is None:
        return reject()
    mesh_root = root if path == model_path else ET.fromstring(text)
    mesh = next((o for o in mesh_root.findall("./{*}resources/{*}object") if o.get("id") == mesh_id), None)
    vertex_block = mesh.find("./{*}mesh/{*}vertices") if mesh is not None else None
    if vertex_block is None:
        return reject()
    nodes = vertex_block.findall("{*}vertex")
    try:
        vertices = [tuple(float(n.attrib[k]) for k in "xyz") for n in nodes]
    except (KeyError, ValueError):
        return reject()
    if not vertices or not all(math.isfinite(v) for pt in vertices for v in pt):
        return reject()
    world_verts = [geometry._transform_vertex(v, world, trans) for v in vertices]
    center = _centre(_build_bbox(world_verts))
    turned = _rotate_vertices(world_verts, rot_matrix, center)
    rot_bbox = _build_bbox(turned)
    rc = _centre(rot_bbox)
    sx, sy = center[0] - rc[0], center[1] - rc[1]
    xmin, xmax, ymin, ymax, zmin, zmax = (
        rot_bbox[0] + sx, rot_bbox[1] + sx, rot_bbox[2] + sy, rot_bbox[3] + sy, rot_bbox[4], rot_bbox[5]
    )
    if (bed := rotation_bed(project, plate)) is None:
        return reject("unavailable bed geometry")
    x0, x1, y0, y1, height = bed
    if xmax - xmin > x1 - x0 + 0.0005 or ymax - ymin > y1 - y0 + 0.0005 or zmax - zmin > height + 0.0005:
        return reject("exceeds bed clearance")
    dx, dy = min(max(0, x0 - xmin), x1 - xmax), min(max(0, y0 - ymin), y1 - ymax)
    if (scale := _uniform_scale(world)) is None:
        return reject("unsupported composed transform")
    rows = tuple(tuple(v / scale for v in row) for row in world)
    cofactors = tuple(geometry._cross(rows[(i + 1) % 3], rows[(i + 2) % 3]) for i in range(3))
    inv = scale * sum(x * y for x, y in zip(rows[0], cofactors[0]))
    ox, oy, oz = sx + dx - trans[0], sy + dy - trans[1], -zmin - trans[2]
    moved = [geometry.mat_vec(cofactors, ((x + ox) / inv, (y + oy) / inv, (z + oz) / inv)) for x, y, z in turned]
    if not all(math.isfinite(v) for pt in moved for v in pt):
        return reject("unsupported composed transform")
    for node, point in zip(nodes, moved):
        for axis, value in zip("xyz", point):
            node.set(axis, f"{value:.6f}")
    ET.register_namespace("", NS_CORE)
    replacement = ET.tostring(vertex_block, encoding="unicode")
    new_body, count = re.subn(r"<(?:[\w.-]+:)?vertices(?:\s[^>]*)?>.*?</(?:[\w.-]+:)?vertices>",
                              lambda _: replacement, text[span[0]:span[1]], count=1, flags=re.DOTALL)
    if not count:
        return reject()
    return project.repack({model_path: scene, path: (text[:span[0]] + new_body + text[span[1]:]).encode("utf-8")}, strip_gcode=False)
