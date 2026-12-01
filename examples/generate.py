#!/usr/bin/env python3
"""Generate the benchmark 3MFs from closed meshes at Z=0."""

from __future__ import annotations

import io
import math
import sys
import zipfile
from pathlib import Path

CASES_DIR = Path(__file__).parent / "cases"

NS = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'


def _ccw(points):
    """Ensure *points* are in CCW order (signed area > 0)."""
    area = 0.0
    n = len(points)
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1] - points[j][0] * points[i][1]
    if area < 0:
        points = list(reversed(points))
    return points


def _verts_key(v):
    return (round(v[0], 4), round(v[1], 4), round(v[2], 4))


def _dedup(verts, tris):
    """Remove duplicate vertices and remap triangles."""
    seen: dict[tuple, int] = {}
    new_verts = []
    new_tris = []
    for v in verts:
        k = _verts_key(v)
        if k not in seen:
            seen[k] = len(new_verts)
            new_verts.append(v)
    for t in tris:
        new_tris.append((seen[_verts_key(verts[t[0]])],
                         seen[_verts_key(verts[t[1]])],
                         seen[_verts_key(verts[t[2]])]))
    return new_verts, new_tris


def _fan_triangles(n):
    return [(0, i, i + 1) for i in range(1, n - 1)]


def extrude_polygon_xy(points, height):
    """Extrude a 2D polygon (XY) from Z=0 to Z=height.

    Returns (vertices, triangles) where each triangle is (i1, i2, i3).
    Vertices:  0..n-1 = bottom, n..2n-1 = top.
    """
    pts = _ccw(points)
    n = len(pts)
    if n < 3:
        return [], []
    verts = [(x, y, 0.0) for x, y in pts] + [(x, y, height) for x, y in pts]

    tris = []
    for i in range(n):
        j = (i + 1) % n
        b0, b1 = i, j
        t0, t1 = n + i, n + j
        # CCW from outside: b0 -> b1 -> t1 -> b0 -> t1 -> t0
        tris.extend([(b0, b1, t1), (b0, t1, t0)])

    cap = _fan_triangles(n)
    for i1, i2, i3 in cap:
        tris.append((i1, i3, i2))  # flip to CCW when viewed from below

    for i1, i2, i3 in cap:
        tris.append((n + i1, n + i2, n + i3))

    return verts, tris


def extrude_polygon_xz(points, width):
    """Extrude a 2D polygon (XZ) along the Y axis by *width*.

    Vertices:  0..n-1 = back (Y=0), n..2n-1 = front (Y=width).
    """
    pts = _ccw(points)
    n = len(pts)
    if n < 3:
        return [], []
    verts = [(x, 0.0, z) for x, z in pts] + [(x, width, z) for x, z in pts]

    tris = []
    for i in range(n):
        j = (i + 1) % n
        b0, b1 = i, j
        f0, f1 = n + i, n + j
        tris.extend([(b0, b1, f1), (b0, f1, f0)])

    cap = _fan_triangles(n)
    for i1, i2, i3 in cap:
        tris.append((i1, i3, i2))

    for i1, i2, i3 in cap:
        tris.append((n + i1, n + i2, n + i3))

    return verts, tris


def lathe(profile, segments):
    """Revolve a (radius, z) profile, treating zero-radius rings as poles."""
    if len(profile) < 2:
        return [], []

    rings = []
    for r, z in profile:
        if r == 0.0:
            rings.append([(0.0, 0.0, z)])
        else:
            ring = []
            for s in range(segments):
                angle = 2.0 * math.pi * s / segments
                ring.append((r * math.cos(angle), r * math.sin(angle), z))
            rings.append(ring)

    verts = []
    tris = []

    for ri in range(len(rings) - 1):
        inner = rings[ri]
        outer = rings[ri + 1]
        ni = len(inner)
        no = len(outer)

        if ni == 1 and no == 1:
            continue

        if ni == 1:
            pole = len(verts)
            base = pole + 1
            verts.extend(outer)
            for s in range(no):
                s1 = (s + 1) % no
                tris.append((pole, base + s1, base + s))
            continue

        if no == 1:
            pole = len(verts)
            verts.extend(inner)
            for s in range(ni):
                s1 = (s + 1) % ni
                tris.append((pole, pole + 1 + s1, pole + 1 + s))
            continue

        for s in range(ni):
            s1 = (s + 1) % ni
            base = len(verts)
            verts.extend([inner[s], inner[s1], outer[s], outer[s1]])
            tris.extend([(base, base + 2, base + 1),
                         (base + 1, base + 2, base + 3)])

    return verts, tris


def combine(shells):
    """Concatenate vertex and triangle lists from multiple shells.

    *shells*: list of (vertices, triangles).
    Returns (vertices, triangles) with proper index offsets.
    """
    all_verts = []
    all_tris = []
    offset = 0
    for verts, tris in shells:
        all_verts.extend(verts)
        for t in tris:
            all_tris.append((t[0] + offset, t[1] + offset, t[2] + offset))
        offset += len(verts)
    return all_verts, all_tris


def gen_l_bracket():
    profile = [(0, 0), (60, 0), (60, 6), (6, 6), (6, 40), (0, 40)]
    return extrude_polygon_xy(profile, 30.0)


def gen_dome():
    rings = 8
    segs = 32
    profile = [(25.0, 0.0), (25.0, 20.0)]
    for i in range(1, rings + 1):
        angle = math.pi / 2.0 * i / rings
        r = 25.0 * math.cos(angle)
        z = 20.0 + 25.0 * math.sin(angle)
        profile.append((r, z))
    return lathe(profile, segs)


def gen_shelf():
    """Horizontal 12 mm cantilever and 4 mm root for support and weld comparisons."""
    poly = [(0,0),(4,0),(4,6),(16,6),(16,8),(4,8),(0,8),(0,6)]
    n = len(poly)
    verts = [(x,y,z) for y in (0,8) for x,z in poly]
    caps = [(0,1,2),(0,2,7),(7,2,5),(7,5,6),(2,3,4),(2,4,5)]
    tris = caps + [(c+n,b+n,a+n) for a,b,c in caps]
    for a in range(n):
        b = (a+1)%n
        tris.extend([(a,a+n,b+n),(a,b+n,b)])
    return verts,tris


def gen_bond_coupon():
    """40 by 8 by 3 mm rectangular coupon for matched bending and heat-history tests."""
    return extrude_polygon_xy([(0,0),(40,0),(40,8),(0,8)],3)


def gen_tapered_coupon():
    """Shift one end of the bending coupon by 0.04 mm per 0.2 mm layer."""
    verts, tris = gen_bond_coupon()
    return [(x - .2*z if x == 40 else x, y, z) for x,y,z in verts], tris


def gen_shallow_ramp():
    return extrude_polygon_xz([(0,0),(20,0),(20,3.8),(0,3)],8)


def gen_duct_65():
    profile = [(0, 0), (60, 0), (60, 10), (10, 10), (0, 55)]
    return extrude_polygon_xz(profile, 25.0)


def gen_grille():
    shells = []
    rib_w, rib_d, rib_h = 9.0, 8.0, 60.0
    n = 7
    gap = (80.0 - n * rib_w) / (n - 1)
    for i in range(n):
        x0 = i * (rib_w + gap)
        profile = [(x0, 0), (x0 + rib_w, 0), (x0 + rib_w, rib_d), (x0, rib_d)]
        v, t = extrude_polygon_xy(profile, rib_h)
        shells.append((v, t))
    return combine(shells)


def gen_tall_post():
    profile = [(0, 0), (14, 0), (14, 14), (0, 14)]
    return extrude_polygon_xy(profile, 160.0)


def gen_hook():
    profile = [(0, 0), (30, 0), (30, 10), (10, 10), (10, 30), (30, 30), (30, 40), (0, 40)]
    n = len(profile)
    verts = [(x, y, z) for y in (0, 15) for x, z in profile]
    caps = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 7), (7, 4, 5), (7, 5, 6)]
    tris = caps + [(c + n, b + n, a + n) for a, b, c in caps]
    for a in range(n):
        b = (a + 1) % n
        tris.extend([(a, a + n, b + n), (a, b + n, b)])
    return verts, tris


def gen_multiplate():
    return None  # generated by write_multiplate_3mf


def signed_volume(verts, tris):
    """Signed volume of a closed triangle mesh (divergence theorem)."""
    total = 0.0
    for a, b, c in tris:
        p, q, r = verts[a], verts[b], verts[c]
        total += (
            p[0] * (q[1] * r[2] - q[2] * r[1])
            - p[1] * (q[0] * r[2] - q[2] * r[0])
            + p[2] * (q[0] * r[1] - q[1] * r[0])
        )
    return total / 6.0


def fix_winding(verts, tris):
    """Flip every triangle when the mesh has a negative signed volume.

    Slicers tolerate some inverted faces, but an inverted shell can produce an
    empty slice (Bambu returns -100 "Failed slicing the model").
    """
    if signed_volume(verts, tris) < 0:
        return [(a, c, b) for a, b, c in tris]
    return tris


def write_plain_3mf(path, name, verts, tris):
    """Write a plain 3MF file with a single mesh object."""
    tris = fix_winding(verts, tris)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '</Types>')
        # Bambu/lib3mf requires the 2013 3dmodel relationship with an absolute
        # target; the "core/2015/02/relationships/Application" form is rejected
        # as an unparsable model.
        zf.writestr("_rels/.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>'
            '</Relationships>')
        ns = f'xmlns="{NS}"'
        lines = ['<?xml version="1.0" encoding="utf-8"?>']
        lines.append(f'<model {ns} unit="millimeter">')
        lines.append(f' <metadata name="Title">{name}</metadata>')
        lines.append(' <resources>')
        lines.append(f'  <object id="1" name="{name}" type="model">')
        lines.append('   <mesh>')
        lines.append('    <vertices>')
        for x, y, z in verts:
            lines.append(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>')
        lines.append('    </vertices>')
        lines.append('    <triangles>')
        for i1, i2, i3 in tris:
            lines.append(f'     <triangle v1="{i1}" v2="{i2}" v3="{i3}"/>')
        lines.append('    </triangles>')
        lines.append('   </mesh>')
        lines.append('  </object>')
        lines.append(' </resources>')
        lines.append(' <build>')
        lines.append('  <item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        lines.append(' </build>')
        lines.append('</model>')
        zf.writestr("3D/3dmodel.model", "\n".join(lines))
    path.write_bytes(buf.getvalue())


def _bbox(verts):
    if not verts:
        return (0, 0, 0, 0, 0, 0)
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    zs = [v[2] for v in verts]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def write_multiplate_3mf(path):
    import json
    from opt3mf.project import build_project_settings, A1_MINI_DEFAULTS

    ns = f'xmlns="{NS}"'

    p1 = [(0, 0), (40, 0), (40, 30), (0, 30)]
    v1, t1 = extrude_polygon_xy(p1, 10.0)
    p2 = [(0, 0), (25, 0), (25, 25), (0, 25)]
    v2, t2 = extrude_polygon_xy(p2, 25.0)

    # Bed placement per plate: centre on the 180 mm bed, bottom at Z=0. Plate 2
    # is shifted one bed width along +X because plates tile in world space.
    bbox1 = _bbox(v1)
    bbox2 = _bbox(v2)
    tx1 = 90.0 - (bbox1[0] + bbox1[1]) / 2.0
    ty1 = 90.0 - (bbox1[2] + bbox1[3]) / 2.0
    tz1 = -bbox1[4]
    tx2 = 180.0 + 90.0 - (bbox2[0] + bbox2[1]) / 2.0
    ty2 = 90.0 - (bbox2[2] + bbox2[3]) / 2.0
    tz2 = -bbox2[4]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Override PartName="/3D/3dmodel.model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Override PartName="/3D/Objects/object_2.model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Override PartName="/3D/Objects/object_3.model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Override PartName="/Metadata/project_settings.config" ContentType="application/json"/>'
            '<Override PartName="/Metadata/model_settings.config" ContentType="application/json"/>'
            '</Types>')
        zf.writestr("_rels/.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>'
            '</Relationships>')

        cfg = build_project_settings(
            A1_MINI_DEFAULTS["printer"],
            A1_MINI_DEFAULTS["process"],
            A1_MINI_DEFAULTS["filament"],
            A1_MINI_DEFAULTS["bed_type"],
        )
        cfg["filament_settings_id"] = [A1_MINI_DEFAULTS["filament"]] * 4
        cfg["nozzle_diameter"] = ["0.4"]
        zf.writestr("Metadata/project_settings.config",
            json.dumps(cfg, indent=4, ensure_ascii=False) + "\n")

        model_lines = ['<?xml version="1.0" encoding="utf-8"?>', '<config>']

        # Object 2: clip_A on plate 1, mesh id 10
        model_lines.append(' <object id="2">')
        model_lines.append('  <metadata key="name" value="clip_A"/>')
        model_lines.append('  <metadata key="extruder" value="1"/>')
        model_lines.append('  <part id="10" subtype="normal_part">')
        model_lines.append('   <metadata key="name" value="clip_A"/>')
        model_lines.append('   <metadata key="matrix" value="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        model_lines.append('  </part>')
        # Modifier part (part 99)
        model_lines.append('  <part id="99" subtype="modifier_part">')
        model_lines.append('   <metadata key="name" value="clip_A_modifier"/>')
        model_lines.append('   <metadata key="matrix" value="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        model_lines.append('  </part>')
        model_lines.append(' </object>')

        # Object 3: block_B on plate 2, mesh id 20
        model_lines.append(' <object id="3">')
        model_lines.append('  <metadata key="name" value="block_B"/>')
        model_lines.append('  <metadata key="extruder" value="1"/>')
        model_lines.append('  <part id="20" subtype="normal_part">')
        model_lines.append('   <metadata key="name" value="block_B"/>')
        model_lines.append('   <metadata key="matrix" value="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        model_lines.append('  </part>')
        model_lines.append(' </object>')

        # Plate 1
        model_lines.append(' <plate>')
        model_lines.append('  <metadata key="plater_id" value="1"/>')
        model_lines.append('  <metadata key="plater_name" value=""/>')
        model_lines.append('  <metadata key="locked" value="false"/>')
        model_lines.append('  <metadata key="filament_map_mode" value="Auto For Flush"/>')
        model_lines.append('  <metadata key="filament_maps" value="1"/>')
        model_lines.append('  <metadata key="filament_volume_maps" value="0"/>')
        model_lines.append('  <metadata key="gcode_file" value=""/>')
        model_lines.append('  <model_instance>')
        model_lines.append('   <metadata key="object_id" value="2"/>')
        model_lines.append('   <metadata key="instance_id" value="0"/>')
        model_lines.append('   <metadata key="identify_id" value="0"/>')
        model_lines.append('  </model_instance>')
        model_lines.append(' </plate>')

        # Plate 2
        model_lines.append(' <plate>')
        model_lines.append('  <metadata key="plater_id" value="2"/>')
        model_lines.append('  <metadata key="plater_name" value=""/>')
        model_lines.append('  <metadata key="locked" value="false"/>')
        model_lines.append('  <metadata key="filament_map_mode" value="Auto For Flush"/>')
        model_lines.append('  <metadata key="filament_maps" value="1"/>')
        model_lines.append('  <metadata key="filament_volume_maps" value="0"/>')
        model_lines.append('  <metadata key="gcode_file" value=""/>')
        model_lines.append('  <model_instance>')
        model_lines.append('   <metadata key="object_id" value="3"/>')
        model_lines.append('   <metadata key="instance_id" value="0"/>')
        model_lines.append('   <metadata key="identify_id" value="0"/>')
        model_lines.append('  </model_instance>')
        model_lines.append(' </plate>')

        # Assemble
        model_lines.append(' <assemble>')
        model_lines.append(f'  <assemble_item object_id="2" instance_id="0" transform="1 0 0 0 1 0 0 0 1 {tx1:.6f} {ty1:.6f} {tz1:.6f}" offset="0 0 0"/>')
        model_lines.append(f'  <assemble_item object_id="3" instance_id="0" transform="1 0 0 0 1 0 0 0 1 {tx2:.6f} {ty2:.6f} {tz2:.6f}" offset="0 0 0"/>')
        model_lines.append(' </assemble>')
        model_lines.append('</config>')
        zf.writestr("Metadata/model_settings.config", "\n".join(model_lines))

        model_xml_lines = ['<?xml version="1.0" encoding="utf-8"?>']
        model_xml_lines.append(f'<model {ns} unit="millimeter">')

        # Metadata
        model_xml_lines.append(' <metadata name="BambuStudio:3mfVersion">1</metadata>')
        model_xml_lines.append(' <metadata name="Application">BambuStudio-02.09.01.70</metadata>')

        model_xml_lines.append(' <resources>')

        # Mesh object 10 (plate 1 geometry: 40x30x10 box)
        model_xml_lines.append('  <object id="10" name="clip_A" type="model">')
        model_xml_lines.append('   <mesh>')
        model_xml_lines.append('    <vertices>')
        for x, y, z in v1:
            model_xml_lines.append(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>')
        model_xml_lines.append('    </vertices>')
        model_xml_lines.append('    <triangles>')
        for i1, i2, i3 in t1:
            model_xml_lines.append(f'     <triangle v1="{i1}" v2="{i2}" v3="{i3}"/>')
        model_xml_lines.append('    </triangles>')
        model_xml_lines.append('   </mesh>')
        model_xml_lines.append('  </object>')

        # Mesh object 20 (plate 2 geometry: 25x25x25 box)
        model_xml_lines.append('  <object id="20" name="block_B" type="model">')
        model_xml_lines.append('   <mesh>')
        model_xml_lines.append('    <vertices>')
        for x, y, z in v2:
            model_xml_lines.append(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>')
        model_xml_lines.append('    </vertices>')
        model_xml_lines.append('    <triangles>')
        for i1, i2, i3 in t2:
            model_xml_lines.append(f'     <triangle v1="{i1}" v2="{i2}" v3="{i3}"/>')
        model_xml_lines.append('    </triangles>')
        model_xml_lines.append('   </mesh>')
        model_xml_lines.append('  </object>')

        # Wrapper object 2 (references mesh 10)
        model_xml_lines.append('  <object id="2" type="model">')
        model_xml_lines.append('   <components>')
        model_xml_lines.append('    <component objectid="10" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        model_xml_lines.append('   </components>')
        model_xml_lines.append('  </object>')

        # Wrapper object 3 (references mesh 20)
        model_xml_lines.append('  <object id="3" type="model">')
        model_xml_lines.append('   <components>')
        model_xml_lines.append('    <component objectid="20" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>')
        model_xml_lines.append('   </components>')
        model_xml_lines.append('  </object>')

        model_xml_lines.append(' </resources>')

        # The 3MF transform stores translation in the last three entries.
        model_xml_lines.append(' <build>')
        model_xml_lines.append(f'  <item objectid="2" transform="1 0 0 0 1 0 0 0 1 {tx1:.6f} {ty1:.6f} {tz1:.6f}"/>')
        model_xml_lines.append(f'  <item objectid="3" transform="1 0 0 0 1 0 0 0 1 {tx2:.6f} {ty2:.6f} {tz2:.6f}"/>')
        model_xml_lines.append(' </build>')
        model_xml_lines.append('</model>')
        zf.writestr("3D/3dmodel.model", "\n".join(model_xml_lines))

    path.write_bytes(buf.getvalue())


CASES = {
    "l_bracket": gen_l_bracket,
    "dome": gen_dome,
    "duct_65": gen_duct_65,
    "shelf": gen_shelf,
    "bond_coupon": gen_bond_coupon,
    "tapered_coupon": gen_tapered_coupon,
    "shallow_ramp": gen_shallow_ramp,
    "grille": gen_grille,
    "tall_post": gen_tall_post,
    "hook": gen_hook,
    "multiplate": gen_multiplate,
}


def main():
    CASES_DIR.mkdir(exist_ok=True)
    cases = CASES
    if len(sys.argv) > 1 and sys.argv[1] == "--only":
        name = sys.argv[2] if len(sys.argv) > 2 else ""
        if name:
            cases = {k: v for k, v in CASES.items() if name in k}

    for name, gen_fn in sorted(cases.items()):
        out = CASES_DIR / f"{name}.3mf"
        result = gen_fn()
        if result is None:
            write_multiplate_3mf(out)
            print(f"{name:15s}  tris=0  bbox=Bambu-layout 3MF")
            continue

        verts, tris = result
        if len(tris) == 0:
            print(f"ERROR: {name} has zero triangles", file=sys.stderr)
            sys.exit(1)

        verts, tris = _dedup(verts, tris)

        min_z = min(v[2] for v in verts)
        if min_z != 0.0:
            verts = [(x, y, z - min_z) for x, y, z in verts]

        write_plain_3mf(out, name, verts, tris)

        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        bbox = f"{max(xs)-min(xs):.0f}x{max(ys)-min(ys):.0f}x{max(zs)-min(zs):.0f}"
        print(f"{name:15s}  tris={len(tris):>5d}  bbox={bbox}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    main()
