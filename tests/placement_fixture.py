from xml.etree import ElementTree as ET
from zipfile import ZipFile

from opt3mf.project import A1_MINI_DEFAULTS, MODEL_SETTINGS, PLAIN_MODEL, Project


def box_mesh(x, y, z):
    vertices = [(0, 0, 0), (x, 0, 0), (x, y, 0), (0, y, 0),
                (0, 0, z), (x, 0, z), (x, y, z), (0, y, z)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return vertices, faces


def box_triangles(x, y, z):
    vertices, faces = box_mesh(x, y, z)
    return [(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]


def asymmetric(folder, *, sizes=((55, 35, 8), (14, 14, 40)), spacing=80):
    from examples.generate import extrude_polygon_xy, write_plain_3mf

    roots = []
    for name, (w, d, h) in zip(("pad", "post"), sizes, strict=True):
        path = folder / f"{name}.3mf"
        write_plain_3mf(path, name, *extrude_polygon_xy([(0, 0), (w, 0), (w, d), (0, d)], h))
        with ZipFile(path) as archive:
            roots.append(ET.fromstring(archive.read(PLAIN_MODEL)))
    root, other = roots
    mesh = other.find("./{*}resources/{*}object")
    mesh.set("id", "2")
    root.find("./{*}resources").append(mesh)
    item = other.find("./{*}build/{*}item")
    item.set("objectid", "2")
    item.set("transform", f"1 0 0 0 1 0 0 0 1 {spacing:g} 0 0")
    root.find("./{*}build").append(item)
    path = folder / "pad-post.3mf"
    path.write_bytes(Project(folder / "pad.3mf").repack({PLAIN_MODEL: ET.tostring(root)}))
    return path


def native_asymmetric(folder, **layout):
    path = asymmetric(folder, **layout)
    plain = Project(path)
    project = Project(path, data=plain.bootstrap_3mf(**A1_MINI_DEFAULTS))
    metadata = project._root()
    for instance, identify in zip(metadata.findall("./plate/model_instance"), ("8", "12"), strict=True):
        instance.find("metadata[@key='identify_id']").set("value", identify)
    result = folder / "pad-post-native.3mf"
    result.write_bytes(project.repack({MODEL_SETTINGS: ET.tostring(metadata)}))
    return result
