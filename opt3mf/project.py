"""Read and write Bambu Studio .3mf projects, flatten presets, and write Z-ranges."""

from __future__ import annotations

from copy import copy
import hashlib
import io
import json
import math
import posixpath
import re
import shutil
import struct
import uuid
import zipfile
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

PROJECT_SETTINGS = "Metadata/project_settings.config"
MODEL_SETTINGS = "Metadata/model_settings.config"
SLICE_INFO = "Metadata/slice_info.config"
LAYER_RANGES = "Metadata/layer_config_ranges.xml"
LAYER_HEIGHTS = "Metadata/layer_heights_profile.txt"
MAX_PROJECT_SIZE = 500 * 1024 * 1024  # 500 MB
PLAIN_MODEL = "3D/3dmodel.model"
START_PART = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
NS_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
NS_PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
NS_BAMBU = "http://schemas.bambulab.com/package/2021"
EXTRA_3MF_NS = (
    ("b", "http://schemas.microsoft.com/3dmanufacturing/beamlattice/2017/02"),
    ("m", "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"),
    ("s", "http://schemas.microsoft.com/3dmanufacturing/slice/2015/07"),
    ("sc", "http://schemas.microsoft.com/3dmanufacturing/securecontent/2019/04"),
)
IDENTITY_TRANSFORM = "1 0 0 0 1 0 0 0 1 0 0 0"

A1_MINI_DEFAULTS = {
    "printer": "Bambu Lab A1 mini 0.4 nozzle",
    "process": "0.20mm Standard @BBL A1M",
    "filament": "Bambu PLA Basic @BBL A1M",
    "bed_type": "Textured PEI Plate",
}

PAINT_ATTRS = ("paint_supports", "paint_seam", "paint_color", "paint_fuzzy_skin", "paint_modifier", "paint_texture_")
MODIFIER_SUBTYPES = frozenset({"modifier_part", "negative_part", "support_enforcer", "support_blocker"})
PROFILE_META = frozenset({
    "name", "type", "from", "instantiation", "inherits", "include",
    "setting_id", "filament_id", "description", "renamed_from", "version",
})
OVERRIDE_IGNORED = PROFILE_META | {
    "different_settings_to_system", "print_settings_id", "printer_settings_id",
    "filament_settings_id", "compatible_printers", "compatible_prints",
    "compatible_printers_condition", "compatible_prints_condition",
}

# PrintObjectConfig / PrintRegionConfig keys Bambu Studio honours on <object> (from bambu-3mf).
OBJECT_KEYS = frozenset("""
    adaptive_layer_height alternate_extra_wall bottom_shell_layers bottom_shell_thickness
    bottom_surface_pattern bridge_flow bridge_no_support bridge_speed brim_object_gap brim_type
    brim_width detect_floating_vertical_shell detect_overhang_wall detect_thin_wall
    elefant_foot_compensation enable_height_slowdown enable_overhang_speed enable_support
    enforce_support_layers ensure_vertical_shell_thickness flush_into_infill flush_into_objects
    flush_into_support fuzzy_skin gap_infill_speed independent_support_layer_height
    infill_combination infill_direction infill_wall_overlap inner_wall_line_width
    inner_wall_speed interface_shells internal_solid_infill_line_width
    internal_solid_infill_pattern internal_solid_infill_speed ironing_flow ironing_spacing
    ironing_speed ironing_type layer_height line_width max_bridge_length minimum_sparse_infill_area
    only_one_wall_first_layer outer_wall_line_width outer_wall_speed overhang_1_4_speed
    overhang_2_4_speed overhang_3_4_speed overhang_4_4_speed raft_layers seam_position
    seam_slope_type slowdown_end_acc slowdown_end_height slowdown_end_speed slowdown_start_acc
    slowdown_start_height slowdown_start_speed small_perimeter_speed smooth_coefficient
    smooth_speed_discontinuity_area sparse_infill_density sparse_infill_line_width
    sparse_infill_pattern sparse_infill_speed support_angle support_base_pattern
    support_base_pattern_spacing support_bottom_z_distance support_critical_regions_only
    support_interface_bottom_layers support_interface_pattern support_interface_spacing
    support_interface_speed support_interface_top_layers support_line_width
    support_object_xy_distance support_on_build_plate_only support_remove_small_overhang
    support_speed support_style support_threshold_angle support_top_z_distance support_type
    thick_bridges top_shell_layers top_shell_thickness top_surface_line_width
    top_surface_pattern top_surface_speed tree_support_branch_angle tree_support_branch_diameter
    tree_support_wall_count wall_generator wall_loops wall_sequence xy_contour_compensation
    xy_hole_compensation
""".split())


@dataclass(frozen=True)
class Change:
    key: str
    value: str | list[str] | None
    object_id: str | None = None


def _xml_bytes(root: ET.Element) -> bytes:
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _json_bytes(cfg: dict) -> bytes:
    return json.dumps(cfg, indent=4, ensure_ascii=False).encode("utf-8") + b"\n"


def _add_meta(parent: ET.Element, items) -> None:
    for k, v in items:
        ET.SubElement(parent, "metadata", key=k, value=str(v))


def write_zip_entry(zf: zipfile.ZipFile, name: str, data: str | bytes) -> None:
    """Give generated entries a stable timestamp for byte-identical archives."""
    zf.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)


def _copy_member(source, target, info, data, validated):
    with source.open(info) as member:
        if (info.flag_bits & ~0x800 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or info.extract_version >= 45):
            with target.open(copy(info), "w") as output:
                shutil.copyfileobj(member, output)
            return
        start = source.fp.tell()
        if info.filename not in validated:
            while member.read(1024 * 1024):
                pass
            validated.add(info.filename)

    # zipfile has no public operation for writing an already compressed member.
    entry = copy(info)
    entry.header_offset = target.fp.tell()
    target.fp.write(entry.FileHeader())
    target.fp.write(memoryview(data)[start:start + entry.compress_size])
    target.start_dir = target.fp.tell()
    target.filelist.append(entry)
    target.NameToInfo[entry.filename] = entry
    target._didModify = True


def component_path(model_path: str, component: ET.Element) -> str:
    path = next((value for attr, value in component.attrib.items()
                 if attr.rsplit("}", 1)[-1] == "path"), None)
    if not path:
        return model_path
    return posixpath.normpath(path.lstrip("/") if path.startswith("/")
                              else posixpath.join(posixpath.dirname(model_path), path))


def checked_zip_names(archive: zipfile.ZipFile) -> set[str]:
    entries = archive.infolist()
    if sum(entry.file_size for entry in entries) > MAX_PROJECT_SIZE:
        raise ValueError(f"Expanded 3MF exceeds {MAX_PROJECT_SIZE} bytes")
    names = set()
    for entry in entries:
        name = entry.filename
        if name in names:
            raise ValueError(f"duplicate member in archive: {name!r}")
        names.add(name)
        if name.startswith(("/", "\\")) or ":" in name.split("/")[0] or ".." in Path(name).parts:
            raise ValueError(f"unsafe path in archive: {name!r}")
    return names


def flatten_preset(profiles_dir: Path, kind: str, name: str) -> dict:
    """Fold `inherits` parents and `include` templates into one standalone preset dict."""
    path = profiles_dir / kind / f"{name}.json"
    own = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {}
    if parent := own.get("inherits"):
        out.update(flatten_preset(profiles_dir, kind, parent))
    for inc in own.get("include") or []:
        tpl = flatten_preset(profiles_dir, kind, inc)
        out.update({k: v for k, v in tpl.items() if k not in PROFILE_META})
    out.update(own)
    out.pop("inherits", None)
    out.pop("include", None)
    return out


def layer_config_ranges_xml(ranges: dict[int, list[tuple[float, float, float, dict[str, str]]]]) -> bytes:
    """Build Metadata/layer_config_ranges.xml.

    `ranges` maps 1-based object index -> [(min_z, max_z, layer_height, options)].
    Always writes `layer_height` because Bambu Studio Slicing.cpp:187 crashes without it.
    """
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<objects>"]
    for obj_idx in sorted(ranges):
        lines.append(f' <object id="{obj_idx}">')
        for min_z, max_z, lh, opts in sorted(ranges[obj_idx], key=lambda r: (r[0], r[1], r[2])):
            if obj_idx < 1 or max_z <= min_z or min_z < 0 or lh <= 0:
                raise ValueError(f"invalid height range on object {obj_idx}: ({min_z}, {max_z}, h={lh})")
            lines.append(f'  <range min_z="{min_z:.4f}" max_z="{max_z:.4f}">')
            merged = {"layer_height": f"{lh:g}", **opts}
            for k, v in sorted(merged.items()):
                lines.append(f'   <option opt_key="{escape(k, {chr(34): "&quot;"})}">{escape(str(v))}</option>')
            lines.append("  </range>")
        lines.append(" </object>")
    lines.append("</objects>\n")
    return "\n".join(lines).encode("utf-8")


def layer_heights_profile_txt(profiles: dict[int, list[tuple[float, float]]]) -> bytes:
    lines = [
        f"object_id={obj_idx}|" + ";".join(f"{z:.6f};{h:.6f}" for z, h in pts)
        for obj_idx, pts in sorted(profiles.items())
        if len(pts) >= 2
    ]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def primary_model_path(archive: zipfile.ZipFile, names: set[str]) -> str | None:
    if "_rels/.rels" in names:
        root = ET.fromstring(archive.read("_rels/.rels"))
        parts = [rel for rel in root.findall("{*}Relationship") if rel.get("Type") == START_PART]
        if parts:
            if len(parts) != 1 or parts[0].get("TargetMode", "Internal") != "Internal":
                raise ValueError("3MF requires one internal StartPart relationship")
            target = urlsplit(parts[0].get("Target", ""))
            path = target.path.removeprefix("/")
            if target.scheme or target.netloc or target.query or target.fragment or not path:
                raise ValueError("invalid 3MF StartPart target")
            if path not in names:
                path = unquote(path)
            if path not in names:
                raise ValueError(f"3MF StartPart target is missing: {path}")
            return path
    return PLAIN_MODEL if PLAIN_MODEL in names else None


BAMBU_PROFILE_DIRS = [
    Path("/Applications/BambuStudio.app/Contents/Resources/profiles/BBL"),
    Path("/Applications/Bambu Studio.app/Contents/Resources/profiles/BBL"),
    Path.home() / "Library" / "Application Support" / "BambuStudio" / "profiles" / "BBL",
]


def find_bambu_profiles() -> Path | None:
    return next((d for d in BAMBU_PROFILE_DIRS if (d / "filament").is_dir()), None)


@lru_cache(maxsize=128)
def _system_preset(root: Path, kind: str, name: str) -> dict:
    try:
        return flatten_preset(root, kind, name)
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


def _same_preset_value(value, stock) -> bool:
    if isinstance(value, list) or isinstance(stock, list):
        actual = value if isinstance(value, list) else [value]
        expected = stock if isinstance(stock, list) else [stock]
        return len(actual) == len(expected) and all(_same_preset_value(a, b) for a, b in zip(actual, expected))
    if value == stock:
        return True
    try:
        return float(value) == float(stock)
    except (TypeError, ValueError, OverflowError):
        return False


def register_preset_overrides(config: dict, changed=()) -> dict:
    """Keep the project values and register overrides in Studio's preset slots."""
    filaments, colours = config.get("filament_settings_id"), config.get("filament_colour")
    count = len(colours) if isinstance(colours, list) and colours else (
        len(filaments) if isinstance(filaments, list) else 0)
    existing = config.get("different_settings_to_system", [])
    if not count or not isinstance(existing, list) or not all(isinstance(s, str) for s in existing):
        return config
    inherited = config.get("inherits_group")
    inherited = inherited if isinstance(inherited, list) else []
    ids = filaments if isinstance(filaments, list) else []
    kinds = ["process", *(["filament"] * count), "machine"]
    names = [config.get("print_settings_id"), *(ids + [None] * count)[:count], config.get("printer_settings_id")]
    roots = [Path.home() / "Library/Application Support/BambuStudio/system/BBL", find_bambu_profiles()]
    profiles = []
    for i, (kind, name) in enumerate(zip(kinds, names)):
        if i < len(inherited) and inherited[i]:
            name = inherited[i]
        profile = (next((p for r in roots if r is not None and (p := _system_preset(r, kind, name))), {})
                   if isinstance(name, str) and name and Path(name).name == name else {})
        profiles.append(profile)
    slots = [set(filter(None, existing[i].split(";"))) if i < len(existing) else set() for i in range(count + 2)]
    indices = config.get("filament_self_index")
    for i, (kind, profile) in enumerate(zip(kinds, profiles)):
        for key in (config.keys() & profile.keys()) - OVERRIDE_IGNORED:
            value = config[key]
            if kind == "filament" and isinstance(value, list):
                if len(value) == count:
                    value = [value[i - 1]]
                elif count > 1 and isinstance(indices, list) and len(value) == len(indices):
                    value = [v for v, owner in zip(value, indices) if str(owner) == str(i)]
                    if not value:
                        continue
            if not _same_preset_value(value, profile[key]):
                slots[i].add(key)
    for key in set(changed) - OVERRIDE_IGNORED:
        if not any(key in profile for profile in profiles):
            if key.startswith("filament_") or key == "slow_down_layer_time":
                for i in range(1, count + 1):
                    slots[i].add(key)
            elif key.startswith("machine_"):
                slots[-1].add(key)
            elif key in OBJECT_KEYS or key.endswith(("_speed", "_acceleration")):
                slots[0].add(key)
    return {**config, "different_settings_to_system": [";".join(sorted(s)) for s in slots] + existing[count + 2:]}


def build_project_settings(printer: str, process: str, filament: str, bed_type: str) -> dict:
    """Build `Metadata/project_settings.config` from machine <- process <- filament presets."""
    root = find_bambu_profiles()
    cfg: dict = {}
    fid = None
    if root is not None:
        for kind, name in (("machine", printer), ("process", process), ("filament", filament)):
            if not (root / kind / f"{name}.json").exists():
                continue
            try:
                preset = flatten_preset(root, kind, name)
            except (OSError, ValueError, KeyError):
                continue
            if kind == "filament":
                fid = preset.get("filament_id")
            cfg.update((k, v) for k, v in preset.items() if k not in PROFILE_META)

    cfg.update(
        printer_settings_id=printer, print_settings_id=process,
        filament_settings_id=[filament], curr_bed_type=bed_type,
    )
    if isinstance(fid, (list, tuple)):
        fid = fid[0] if fid else None
    if fid:
        cfg["filament_ids"] = [str(fid)]
    for key in ("filament_map", "filament_nozzle_map", "filament_self_index"):
        cfg.setdefault(key, ["1"])
    for key in ("filament_density", "filament_type", "filament_vendor",
                "filament_flow_ratio", "filament_diameter", "filament_cost"):
        if (val := cfg.get(key)) is not None and not isinstance(val, (list, tuple)):
            cfg[key] = [val]
    return register_preset_overrides(cfg)


def parse_plain_3mf(model_xml: str) -> tuple[list[dict], list[dict]]:
    """Parse objects and a single plate from a plain (non-Bambu) 3MF model XML."""
    root = ET.fromstring(model_xml)
    ns = {"m": NS_CORE}
    objects: list[dict] = []
    for obj in root.iter():
        if obj.tag.rsplit("}", 1)[-1] != "object" or (oid := obj.get("id")) is None:
            continue
        name = (obj.get("name") or "").strip() or next(
            (v for m in obj.findall("m:metadata", ns)
             if m.get("name") in ("Title", "Name") and (v := (m.get("value") or "").strip())),
            "",
        )
        objects.append({"id": oid, "name": name or oid, "extruder": "1", "has_modifiers": False})

    build = root.find("m:build", ns)
    ids = ([oid for item in build.findall("m:item", ns)
            if (oid := item.get("objectid")) and item.get("printable") != "0"]
           if build is not None else [o["id"] for o in objects])
    return objects, ([{"plate": 1, "objects": ids}] if ids else [])


def _bambu_application_tag() -> str:
    """Versioned `Application` tag so Bambu Studio honors project_settings.config."""
    try:
        from .slicer import studio_version
        version = studio_version()
    except OSError:
        version = None
    return f"BambuStudio-{version}" if version and version != "unknown" else "BambuStudio"


def _stable_uuid(seed: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"opt3mf:{seed}"))


def _bbox_of(points) -> tuple[float, float, float, float, float, float]:
    xs, ys, zs = zip(*points)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _make_transform(transform: str, tx: float, ty: float, tz: float) -> str:
    """Same rotation as `transform`, with a new translation."""
    parts = (transform or "").split()
    parts = list(parts[:12]) if len(parts) >= 12 else IDENTITY_TRANSFORM.split()
    parts[9:12] = [f"{tx:.6f}", f"{ty:.6f}", f"{tz:.6f}"]
    return " ".join(parts)


def parse_stl(data: bytes) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Parse a binary or ASCII STL into (vertices, triangles) with welded vertices."""
    if len(data) >= 84 and 84 + 50 * (n := struct.unpack("<I", data[80:84])[0]) == len(data):
        raw_verts = [
            (pts[3 + 3 * k], pts[4 + 3 * k], pts[5 + 3 * k])
            for i in range(n)
            for pts in (struct.unpack("<12f", data[84 + 50 * i:132 + 50 * i]),)
            for k in range(3)
        ]
    else:
        text = data.decode("utf-8", "replace")
        raw_verts = [
            (float(m[1]), float(m[2]), float(m[3]))
            for m in re.finditer(r"vertex\s+(-?[\d.eE+]+)\s+(-?[\d.eE+]+)\s+(-?[\d.eE+]+)", text)
        ]

    index: dict[tuple[float, float, float], int] = {}
    out_v: list[tuple[float, float, float]] = []
    out_t: list[tuple[int, int, int]] = []
    for i in range(0, len(raw_verts) - 2, 3):
        remapped = []
        for pt in raw_verts[i:i + 3]:
            key = (round(pt[0], 5), round(pt[1], 5), round(pt[2], 5))
            if (vi := index.get(key)) is None:
                vi = index[key] = len(out_v)
                out_v.append(pt)
            remapped.append(vi)
        out_t.append((remapped[0], remapped[1], remapped[2]))
    return out_v, out_t


def plain_3mf_bytes(name: str, verts, tris, bed: tuple[float, float] = (180.0, 180.0)) -> bytes:
    """Write a minimal single-mesh 3MF centred on the bed."""
    x0, x1, y0, y1, z0, _ = _bbox_of(verts)
    sx, sy, sz = bed[0] / 2 - (x0 + x1) / 2, bed[1] / 2 - (y0 + y1) / 2, -z0
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<model xmlns="{NS_CORE}" xmlns:p="{NS_PROD}" unit="millimeter">',
        f' <metadata name="Title">{escape(name)}</metadata>',
        ' <resources>',
        f'  <object id="1" name={quoteattr(name)} type="model">',
        '   <mesh>',
        '    <vertices>',
        *(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in verts),
        '    </vertices>',
        '    <triangles>',
        *(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris),
        '    </triangles>',
        '   </mesh>',
        '  </object>',
        ' </resources>',
        ' <build>',
        f'  <item objectid="1" transform="1 0 0 0 1 0 0 0 1 {sx:.6f} {sy:.6f} {sz:.6f}"/>',
        ' </build>',
        '</model>',
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        write_zip_entry(
            zf, "[Content_Types].xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '</Types>',
        )
        write_zip_entry(
            zf, "_rels/.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rel0" Type="{START_PART}" Target="/{PLAIN_MODEL}"/>'
            '</Relationships>',
        )
        write_zip_entry(zf, PLAIN_MODEL, "\n".join(lines))
    return buf.getvalue()


def convert_plain_3dmodel(model_xml: str, *, bed_center_mm=(90.0, 90.0), normalize_units=False,
                          model_path=PLAIN_MODEL) -> tuple[bytes, list[dict]]:
    """Restructure a plain 3MF model into Bambu Studio's printable wrapper layout."""
    from .geometry import _compose_transforms, _cross, _transform_vertex, parse_transform

    for prefix, uri in (("", NS_CORE), ("p", NS_PROD), *EXTRA_3MF_NS, ("BambuStudio", NS_BAMBU)):
        ET.register_namespace(prefix, uri)

    root = ET.fromstring(model_xml)
    mm_per_unit = {"micron": 0.001, "millimeter": 1, "centimeter": 10, "inch": 25.4,
                   "foot": 304.8, "meter": 1000}.get(root.get("unit", "millimeter"))
    if mm_per_unit is None:
        raise ValueError(f"unsupported 3MF unit {root.get('unit')!r}")
    if normalize_units and mm_per_unit != 1:
        # Bambu scales non-mm mesh coordinates but treats build translations as mm.
        for vertex in root.iter(f"{{{NS_CORE}}}vertex"):
            for axis in "xyz":
                vertex.set(axis, f"{float(vertex.attrib[axis]) * mm_per_unit:.12g}")
        for tag in ("component", "item"):
            for element in root.iter(f"{{{NS_CORE}}}{tag}"):
                if transform := element.get("transform"):
                    _, trans = parse_transform(transform)
                    element.set("transform", _make_transform(transform, *(v * mm_per_unit for v in trans)))
        root.set("unit", "millimeter")
        mm_per_unit = 1
    resources = root.find(f"{{{NS_CORE}}}resources")
    build = root.find(f"{{{NS_CORE}}}build")
    if resources is None or build is None:
        raise ValueError("3dmodel.model has no <resources> or <build>")

    # Bambu Studio requires BambuStudio:3mfVersion and a versioned Application tag.
    metas = {m.get("name"): m for m in root.findall(f"{{{NS_CORE}}}metadata")}
    if "BambuStudio:3mfVersion" not in metas:
        meta = ET.Element(f"{{{NS_CORE}}}metadata", name="BambuStudio:3mfVersion")
        meta.text = "1"
        root.insert(0, meta)
    app_meta = metas.get("Application")
    if app_meta is None:
        app_meta = ET.Element(f"{{{NS_CORE}}}metadata", name="Application")
        root.insert(0, app_meta)
    app_meta.text = _bambu_application_tag()

    objs = resources.findall(f"{{{NS_CORE}}}object")
    mesh_objs = {o.get("id"): o for o in objs if o.find(f"{{{NS_CORE}}}mesh") is not None}
    comp_objs = {o.get("id"): o for o in objs if o.find(f"{{{NS_CORE}}}components") is not None}
    if not mesh_objs:
        raise ValueError("3dmodel.model has no mesh objects")
    next_id = max((int(o.get("id")) for o in objs if (o.get("id") or "").isdigit()), default=0) + 1

    points = {oid: [tuple(float(v.attrib[k]) for k in "xyz") for v in obj.iter(f"{{{NS_CORE}}}vertex")]
              for oid, obj in mesh_objs.items()}
    names = {oid: obj.get("name") or "" for oid, obj in mesh_objs.items()}

    def flatten(obj_id, transform):
        verts, tris = [], []
        active = set()
        stack = [(obj_id, transform)]
        while stack:
            oid, affine = stack.pop()
            if affine is None:
                active.remove(oid)
                continue
            if oid in active:
                raise ValueError(f"cyclic 3MF component reference to object {oid}")
            if oid in mesh_objs:
                mesh = mesh_objs[oid].find(f"{{{NS_CORE}}}mesh")
                start = len(verts)
                verts.extend(_transform_vertex(point, *affine) for point in points[oid])
                mat = affine[0]
                keys = ("v1", "v3", "v2") if sum(a * b for a, b in zip(_cross(mat[0], mat[1]), mat[2])) < 0 else ("v1", "v2", "v3")
                for triangle in mesh.iter(f"{{{NS_CORE}}}triangle"):
                    indices = tuple(int(triangle.attrib[k]) for k in keys)
                    if not all(0 <= i < len(points[oid]) for i in indices):
                        raise ValueError(f"invalid triangle reference in 3MF object {oid}")
                    tris.append(tuple(start + i for i in indices))
                continue
            assembly = comp_objs.get(oid)
            if assembly is None:
                raise ValueError(f"missing 3MF component object {oid}")
            active.add(oid)
            stack.append((oid, None))
            children = assembly.findall(f"{{{NS_CORE}}}components/{{{NS_CORE}}}component")
            if not children:
                raise ValueError(f"empty 3MF assembly {oid}")
            for child in reversed(children):
                if component_path(model_path, child) != model_path:
                    raise ValueError("plain 3MF import does not support external assembly members")
                stack.append((child.get("objectid"), _compose_transforms(*parse_transform(child.get("transform")), *affine)))
        return verts, tris

    wrappers: list[dict] = []
    for item in build.findall(f"{{{NS_CORE}}}item"):
        if item.get("printable") == "0":
            continue
        mesh_id = item.get("objectid")
        if component_path(model_path, item) != model_path:
            raise ValueError("plain 3MF import does not support external build members")
        if mesh_id in comp_objs:
            verts, tris = flatten(mesh_id, parse_transform(item.get("transform")))
            if not tris:
                raise ValueError(f"3MF assembly {mesh_id} contains no triangles")
            new_id = str(next_id)
            next_id += 1
            merged = ET.SubElement(resources, f"{{{NS_CORE}}}object", id=new_id, type="model",
                                   name=comp_objs[mesh_id].get("name") or f"Object {mesh_id}")
            mesh_el = ET.SubElement(merged, f"{{{NS_CORE}}}mesh")
            vs_el = ET.SubElement(mesh_el, f"{{{NS_CORE}}}vertices")
            for x, y, z in verts:
                ET.SubElement(vs_el, f"{{{NS_CORE}}}vertex", x=f"{x:.6f}", y=f"{y:.6f}", z=f"{z:.6f}")
            ts_el = ET.SubElement(mesh_el, f"{{{NS_CORE}}}triangles")
            for a, b, c in tris:
                ET.SubElement(ts_el, f"{{{NS_CORE}}}triangle", v1=str(a), v2=str(b), v3=str(c))
            mesh_objs[new_id] = merged
            names[new_id] = merged.get("name") or ""
            points[new_id] = verts
            item.set("transform", IDENTITY_TRANSFORM)
            mesh_id = new_id
        if mesh_id not in mesh_objs or not points[mesh_id]:
            raise ValueError(f"missing or empty 3MF build object {mesh_id}")
        wrapper_id = str(next_id)
        next_id += 1
        transform = item.get("transform") or IDENTITY_TRANSFORM
        linear, trans = parse_transform(transform)
        bx = _bbox_of([_transform_vertex(point, linear, trans) for point in points[mesh_id]])

        wrapper = ET.SubElement(resources, f"{{{NS_CORE}}}object", id=wrapper_id, type="model",
                                **{f"{{{NS_PROD}}}UUID": _stable_uuid(f"wrapper:{mesh_id}:{wrapper_id}")})
        components = ET.SubElement(wrapper, f"{{{NS_CORE}}}components")
        ET.SubElement(components, f"{{{NS_CORE}}}component", objectid=mesh_id, transform=IDENTITY_TRANSFORM,
                      **{f"{{{NS_PROD}}}UUID": _stable_uuid(f"component:{mesh_id}:{wrapper_id}")})

        item.attrib.update({
            "objectid": wrapper_id, "transform": transform, "printable": "1",
            f"{{{NS_PROD}}}UUID": _stable_uuid(f"item:{mesh_id}:{wrapper_id}"),
        })
        wrappers.append({
            "id": wrapper_id, "mesh_id": mesh_id,
            "name": names.get(mesh_id) or f"Object {mesh_id}",
            "transform": transform, "item": item, "bbox": bx,
        })

    if not wrappers:
        raise ValueError("no printable build items found in 3dmodel.model")

    cx, cy = (value / mm_per_unit for value in bed_center_mm)
    boxes = [w["bbox"] for w in wrappers]
    dx = cx - (min(b[0] for b in boxes) + max(b[1] for b in boxes)) / 2
    dy = cy - (min(b[2] for b in boxes) + max(b[3] for b in boxes)) / 2
    dz = -min(b[4] for b in boxes)
    for w in wrappers:
        _, (x, y, z) = parse_transform(w["transform"])
        w["transform"] = _make_transform(w["transform"], x + dx, y + dy, z + dz)
        w["item"].set("transform", w["transform"])

    # Bambu Studio requires all standard 3MF namespace declarations on <model>.
    namespaces = {name[1:].split("}", 1)[0] for node in root.iter()
                  for name in (node.tag, *node.attrib) if name.startswith("{")}
    for prefix, uri in EXTRA_3MF_NS:
        if uri not in namespaces:
            root.set(f"xmlns:{prefix}", uri)

    return _xml_bytes(root), wrappers


def build_model_settings(objects: list[dict]) -> bytes:
    """Generate `Metadata/model_settings.config` for a plain 3MF."""
    root = ET.Element("config")
    for obj in objects:
        oid = str(obj["id"])
        name = str(obj.get("name") or oid)
        o = ET.SubElement(root, "object", id=oid)
        _add_meta(o, (("name", name), ("extruder", obj.get("extruder") or "1")))
        part = ET.SubElement(o, "part", id=str(obj.get("mesh_id") or oid), subtype="normal_part")
        _add_meta(part, (("name", name), ("matrix", IDENTITY_TRANSFORM)))

    plate = ET.SubElement(root, "plate")
    _add_meta(plate, (
        ("plater_id", "1"), ("plater_name", ""), ("locked", "false"),
        ("filament_map_mode", "Auto For Flush"), ("filament_maps", "1"),
        ("filament_volume_maps", "0"), ("gcode_file", ""),
    ))
    for idx, obj in enumerate(objects):
        mi = ET.SubElement(plate, "model_instance")
        _add_meta(mi, (("object_id", obj["id"]), ("instance_id", idx), ("identify_id", idx)))

    assemble = ET.SubElement(root, "assemble")
    for idx, obj in enumerate(objects):
        ET.SubElement(assemble, "assemble_item", object_id=str(obj["id"]), instance_id=str(idx),
                      transform=str(obj.get("transform") or IDENTITY_TRANSFORM), offset="0 0 0")
    return _xml_bytes(root)


def _edit_object_metadata(obj, changes):
    for metadata in obj.findall("metadata"):
        if metadata.get("key") in changes:
            obj.remove(metadata)
    _add_meta(obj, ((k, v) for k, v in changes.items() if v is not None))


class Project:
    def __init__(self, path: str | Path, data: bytes | None = None, *, _settings_parent=None) -> None:
        self.path = Path(path)
        size = len(data) if data is not None else self.path.stat().st_size
        if size > MAX_PROJECT_SIZE:
            raise ValueError(f"Project file too large: {size} bytes (max {MAX_PROJECT_SIZE})")
        self.data = self.path.read_bytes() if data is None else data

        self._validated_members: set[str] = set()
        self.kind = "stl"
        self.print_settings: dict = {}
        self.model_xml = ""
        self.plain_model_xml = ""
        self.plain_objects: list[dict] = []
        self.plain_plates: list[dict] = []
        self.has_gcode = False
        self.has_paint = False
        self.locked_objects: set[str] = set()
        self.scene_xml = ""
        self.model_path: str | None = None
        self._root_cache: ET.Element | None = None

        if self.data.startswith(b"PK"):
            try:
                with zipfile.ZipFile(io.BytesIO(self.data), "r") as zf:
                    names = checked_zip_names(zf)
                    self.has_gcode = any(n.startswith("Metadata/plate_") and n.endswith(".gcode") for n in names)
                    self.model_path = primary_model_path(zf, names)
                    if _settings_parent is None:
                        scene = zf.read(self.model_path).decode("utf-8") if self.model_path else ""
                        for name in names:
                            if name.endswith(".model"):
                                text = scene if name == self.model_path else zf.read(name).decode("utf-8", errors="ignore")
                                self._validated_members.add(name)
                                if any(marker in text for marker in PAINT_ATTRS):
                                    self.has_paint = True
                                    break
                    else:
                        scene = _settings_parent.scene_xml
                        self.has_paint = _settings_parent.has_paint
                        self.locked_objects.update(_settings_parent.locked_objects)
                        self._validated_members.update(name for name in _settings_parent._validated_members
                                                       if name.endswith(".model"))
                    if PROJECT_SETTINGS in names and MODEL_SETTINGS in names:
                        self.kind = "bambu_3mf"
                        try:
                            self.print_settings = json.loads(zf.read(PROJECT_SETTINGS))
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"not a valid .3mf project: {PROJECT_SETTINGS} is not valid JSON ({exc})") from exc
                        if not isinstance(self.print_settings, dict):
                            raise ValueError(f"not a valid .3mf project: {PROJECT_SETTINGS} must contain a JSON object")
                        self.model_xml = zf.read(MODEL_SETTINGS).decode("utf-8")
                        self.scene_xml = scene
                        if _settings_parent is None:
                            self._detect_locked_objects(zf)
                    elif self.model_path:
                        self.kind = "geometry_3mf"
                        self.plain_model_xml = scene
                        self.plain_objects, self.plain_plates = parse_plain_3mf(scene)
                    else:
                        raise ValueError(f"not a valid .3mf project: missing model entry {PLAIN_MODEL}")
            except zipfile.BadZipFile as exc:
                raise ValueError(f"not a valid .3mf project: {exc}") from exc
            except KeyError as exc:
                raise ValueError(f"not a valid .3mf project: missing entry {exc}") from exc

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    def _root(self) -> ET.Element | None:
        if self._root_cache is None and self.kind == "bambu_3mf":
            try:
                self._root_cache = ET.fromstring(self.model_xml)
            except ET.ParseError as exc:
                raise ValueError(f"invalid {MODEL_SETTINGS}: {exc}") from exc
        return self._root_cache

    @staticmethod
    def _object_el(root: ET.Element | None, object_id: str) -> ET.Element | None:
        return next((o for o in root.findall("object") if o.get("id") == object_id), None) if root is not None else None

    def info(self) -> dict:
        plates, objects = [], []
        if (root := self._root()) is not None:
            for o in root.findall("object"):
                md = {m.get("key"): m.get("value", "") for m in o.findall("metadata")}
                objects.append({
                    "id": o.get("id"),
                    "name": md.get("name", ""),
                    "extruder": md.get("extruder", "1"),
                    "has_modifiers": any(p.get("subtype", "normal_part") in MODIFIER_SUBTYPES for p in o.findall("part")),
                })
            for pl in root.findall("plate"):
                md = {m.get("key"): m.get("value", "") for m in pl.findall("metadata")}
                ids = [m.get("value") for mi in pl.findall("model_instance")
                       for m in mi.findall("metadata") if m.get("key") == "object_id"]
                plates.append({"plate": int(md.get("plater_id", len(plates) + 1)), "objects": ids})
        if not plates and self.plain_plates:
            plates, objects = list(self.plain_plates), list(self.plain_objects)
        return {
            "file": self.path.name,
            "sha256": self.sha256,
            "kind": self.kind,
            "printer": self.print_settings.get("printer_settings_id"),
            "process": self.print_settings.get("print_settings_id"),
            "filaments": self.print_settings.get("filament_settings_id", []),
            "has_gcode": self.has_gcode,
            "has_paint": self.has_paint,
            "plates": plates,
            "objects": objects,
        }

    def repack(self, replaced: dict[str, bytes], *, strip_gcode: bool = True,
               strip_plate: int | None = None) -> bytes:
        """Copy untouched entries and invalidate stale slice data."""
        if self.kind == "stl":
            raise ValueError("cannot repack raw .stl directly; bootstrap to .3mf first")
        stale = re.compile(r"^Metadata/plate_(\d+)\.gcode(\.md5)?$")
        buf = io.BytesIO()
        written: set[str] = set()
        with zipfile.ZipFile(io.BytesIO(self.data), "r") as zin, zipfile.ZipFile(
            buf, "w", zipfile.ZIP_DEFLATED
        ) as zout:
            for info in zin.infolist():
                name = info.filename
                if strip_gcode and (match := stale.fullmatch(name)) and (strip_plate is None or int(match[1]) == strip_plate):
                    continue
                if strip_gcode and name == SLICE_INFO and strip_plate is None:
                    continue
                payload = replaced.get(name)
                if payload is None and not (strip_gcode and name in (SLICE_INFO, MODEL_SETTINGS)):
                    _copy_member(zin, zout, info, self.data, self._validated_members)
                    written.add(name)
                    continue
                if payload is None:
                    payload = zin.read(info)
                if strip_gcode and name == SLICE_INFO:
                    root = ET.fromstring(payload)
                    removed = False
                    for plate in root.findall("plate"):
                        index = plate.find("metadata[@key='index']")
                        if index is not None and index.get("value") == str(strip_plate):
                            root.remove(plate)
                            removed = True
                    if removed:
                        payload = _xml_bytes(root)
                if strip_gcode and name == MODEL_SETTINGS and b"gcode_file" in payload:
                    root = ET.fromstring(payload)
                    cleared = False
                    for position, plate in enumerate(root.findall("plate"), start=1):
                        index = plate.find("metadata[@key='plater_id']")
                        plate_no = index.get("value") if index is not None else str(position)
                        if strip_plate is None or plate_no == str(strip_plate):
                            gcode = plate.find("metadata[@key='gcode_file']")
                            if gcode is not None and gcode.get("value"):
                                gcode.set("value", "")
                                cleared = True
                    if cleared:
                        payload = _xml_bytes(root)
                zout.writestr(info, payload)
                written.add(name)
            for name, payload in replaced.items():
                if name not in written:
                    write_zip_entry(zout, name, payload)
        return buf.getvalue()

    def objects_on_plate(self, plate_idx: int) -> list[dict]:
        info = self.info()
        ids = next((plate["objects"] for plate in info["plates"] if plate["plate"] == plate_idx), [])
        objects = {o["id"]: o for o in info["objects"]}
        return [objects[oid] for oid in dict.fromkeys(ids) if oid in objects]

    def editable_objects(self, plate: int) -> set[str]:
        return {o["id"] for o in self.objects_on_plate(plate)} - set(self.has_shared_objects_across_plates(plate)) - self.locked_objects

    def has_key(self, key: str) -> bool:
        return key in self.print_settings

    def print_setting_change(self, key: str, value: str) -> Change:
        current = self.print_settings.get(key)
        return Change(key, [value, *current[1:]] if isinstance(current, list) else value)

    @staticmethod
    def _setting_text(value) -> str | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return str(value[0]) if value else ""
        return str(value)

    def get_effective(self, key: str, object_id: str | None = None) -> str | None:
        if object_id is not None:
            if (root := self._root()) is None:
                return None
            if (obj := self._object_el(root, object_id)) is not None:
                for m in obj.findall("metadata"):
                    if m.get("key") == key:
                        return m.get("value")
        return self._setting_text(self.print_settings.get(key))

    def object_indices(self) -> dict[str, int]:
        """1-based index of each printable object in build-item order."""
        xml = self.scene_xml or self.plain_model_xml
        if not xml:
            return {}
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            return {}
        ids = dict.fromkeys(
            oid for build in root if isinstance(build.tag, str) and build.tag.rsplit("}", 1)[-1] == "build"
            for item in build if isinstance(item.tag, str) and item.tag.rsplit("}", 1)[-1] == "item"
            if (oid := item.get("objectid"))
        )
        return {oid: i for i, oid in enumerate(ids, 1)}

    def settings_snapshot(self, object_id: str | None = None) -> dict:
        snap = dict(self.print_settings)
        if object_id is not None:
            snap.update(self.object_overrides(object_id))
        return snap

    def object_overrides(self, object_id: str) -> dict[str, str]:
        obj = self._object_el(self._root(), object_id)
        return {m.get("key"): m.get("value") for m in obj.findall("metadata")
                if m.get("key") and m.get("value") is not None} if obj is not None else {}

    def set_object(self, object_id: str, key: str, value: str | None) -> dict[str, bytes]:
        if not self.model_xml:
            raise ValueError("not a Bambu 3MF project")
        root = ET.fromstring(self.model_xml)
        if (obj := self._object_el(root, object_id)) is None:
            raise ValueError(f"object {object_id} not found")
        _edit_object_metadata(obj, {key: value})
        return {MODEL_SETTINGS: _xml_bytes(root)}

    def with_settings(self, changes, plate):
        if not changes:
            return self
        data = self.repack_changes(changes, strip_plate=plate)
        return Project(self.path, data, _settings_parent=self if self.kind == "bambu_3mf" else None)

    def repack_changes(self, changes: list[Change], *, strip_plate: int) -> bytes:
        return self.repack(self.apply_changes(changes), strip_plate=strip_plate) if changes else self.data

    def apply_changes(self, changes: list[Change]) -> dict[str, bytes]:
        replaced: dict[str, bytes] = {}
        print_wide: dict[str, str | list[str]] = {}
        object_changes: dict[str, dict[str, str | None]] = {}
        for ch in changes:
            if ch.object_id is None:
                if ch.value is None:
                    raise ValueError(f"cannot remove print-wide setting {ch.key}")
                print_wide[ch.key] = ch.value
            else:
                object_changes.setdefault(ch.object_id, {})[ch.key] = ch.value

        if print_wide:
            cfg = register_preset_overrides({**self.print_settings, **print_wide}, print_wide)
            replaced[PROJECT_SETTINGS] = _json_bytes(cfg)
        if object_changes and self.model_xml:
            root = ET.fromstring(self.model_xml)
            for o in root.findall("object"):
                if edits := object_changes.get(o.get("id")):
                    _edit_object_metadata(o, edits)
            replaced[MODEL_SETTINGS] = _xml_bytes(root)
        return replaced

    def _detect_locked_objects(self, archive: zipfile.ZipFile) -> None:
        if (root := self._root()) is None:
            return
        self.locked_objects.update(
            obj.get("id") for obj in root.findall("object")
            if any(part.get("subtype") in MODIFIER_SUBTYPES for part in obj.findall("part"))
        )
        if not self.has_paint:
            return

        parents: dict[tuple[str, str], set[tuple[str, str]]] = {}
        painted: set[tuple[str, str]] = set()
        for name in archive.namelist():
            if not name.endswith(".model"):
                continue
            for obj in ET.fromstring(archive.read(name)).findall("./{*}resources/{*}object"):
                source = (name, obj.get("id"))
                if any(attr.rsplit("}", 1)[-1].startswith(PAINT_ATTRS)
                       for node in obj.iter() for attr in node.attrib):
                    painted.add(source)
                for comp in obj.findall("./{*}components/{*}component"):
                    parents.setdefault((component_path(name, comp), comp.get("objectid")), set()).add(source)

        pending = list(painted)
        while pending:
            for parent in parents.get(pending.pop(), set()) - painted:
                painted.add(parent)
                pending.append(parent)
        self.locked_objects.update(oid for name, oid in painted if name == self.model_path)

    def is_object_locked(self, object_id: str) -> bool:
        return object_id in self.locked_objects

    def has_shared_objects_across_plates(self, plate_idx: int) -> list[str]:
        others = {oid for plate in self.info()["plates"] if plate["plate"] != plate_idx
                  for oid in plate["objects"]}
        return [o["id"] for o in self.objects_on_plate(plate_idx) if o["id"] in others]

    def bootstrap_stl(self, printer: str, process: str, filament: str, bed_type: str) -> bytes:
        """Create a minimal Bambu .3mf from raw STL."""
        verts, tris = parse_stl(self.data)
        if not tris:
            raise ValueError("STL contains no triangles")
        return Project(self.path, data=plain_3mf_bytes(self.path.stem, verts, tris)).bootstrap_3mf(
            printer=printer, process=process, filament=filament, bed_type=bed_type
        )

    def bootstrap_3mf(self, printer: str, process: str, filament: str, bed_type: str) -> bytes:
        """Turn a plain 3MF into a Bambu .3mf by adding Metadata/ and wrapper objects."""
        if self.kind == "bambu_3mf":
            return self.data
        if not self.plain_model_xml:
            raise ValueError("not a plain 3MF with a 3D/3dmodel.model payload")
        if self.has_paint:
            raise ValueError("painted geometry requires a native Bambu project")

        cfg = build_project_settings(printer, process, filament, bed_type)
        try:
            xs, ys = zip(*(tuple(map(float, corner.split("x"))) for corner in cfg["printable_area"]))
            if not all(map(math.isfinite, (*xs, *ys))) or min(xs) == max(xs) or min(ys) == max(ys):
                raise ValueError("degenerate bed")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"printer preset {printer!r} has no valid printable area") from exc
        bed_center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        new_model, wrappers = convert_plain_3dmodel(
            self.plain_model_xml, bed_center_mm=bed_center, normalize_units=True, model_path=self.model_path,
        )
        return self.repack({
            self.model_path: new_model if isinstance(new_model, bytes) else new_model.encode("utf-8"),
            PROJECT_SETTINGS: _json_bytes(cfg),
            MODEL_SETTINGS: build_model_settings(wrappers),
        }, strip_gcode=False)
