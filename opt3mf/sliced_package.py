"""Publish the selected plate's verified toolpath in a Bambu project container."""

import hashlib, io, json, math, re, subprocess, tempfile, zipfile
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

from .project import (
    MODEL_SETTINGS, PROJECT_SETTINGS, SLICE_INFO,
    checked_zip_names, find_bambu_profiles, flatten_preset, write_zip_entry,
)
from .runtime import timed
from .slicer import _orca_result, _plate_entry, _sample, cli_path, sliced_by_orca

REL_FILE = "Metadata/_rels/model_settings.config.rels"
GCODE_REL = "http://schemas.bambulab.com/package/2021/gcode"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
TYPE_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
PLATE_GCODE = "Metadata/plate_1.gcode"


def _xml(node):
    return ET.tostring(node, encoding="utf-8", xml_declaration=True)


def _plate(root, key, plate):
    for i, node in enumerate(root.findall("plate"), 1):
        tag = node.find(f"metadata[@key='{key}']")
        if (tag.get("value") if tag is not None else str(i)) == str(plate):
            return node
    raise ValueError(f"missing plate {plate} in Bambu metadata")


def _measurement(value):
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid filament measurement") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid filament measurement")
    return value


def _filament_header_match(header: bytes, name: bytes):
    return re.search(rb"(?m)^(; total filament " + re.escape(name) + rb"\s*:\s*)([^\r\n]+)", header)


def _filament_positions(ids, count):
    """Bambu uses compact used-slot lists or padded lists indexed by physical slot."""
    slots = sorted(map(int, ids))
    if not slots or slots[0] >= 1:
        if len(slots) == count:
            return dict(zip(slots, range(count)))
        if slots and slots[-1] <= count:
            return {slot: slot - 1 for slot in slots}
    raise ValueError("filament header does not cover the used filaments")


def _add_kv(parent, tag, items):
    for k, v in items:
        ET.SubElement(parent, tag, key=k, value=str(v))


def write(path, project, verified, source, gcode, seconds):
    plate, member, cfg = verified.plate, PLATE_GCODE, source.config
    model = ET.Element("config")
    selected = ET.SubElement(model, "plate")
    with zipfile.ZipFile(io.BytesIO(project.data)) as archive:
        original = _plate(ET.fromstring(archive.read(MODEL_SETTINGS)), "plater_id", plate)
        settings = archive.read(PROJECT_SETTINGS)
    for item in original.findall("metadata"):
        if item.get("key") in ("plater_name", "filament_map_mode", "filament_maps", "filament_volume_maps"):
            selected.append(item)
    _add_kv(selected, "metadata", (("plater_id", "1"), ("gcode_file", member)))

    types = ET.Element("Types", xmlns=TYPE_NS)
    for ext, ct in (("rels", "application/vnd.openxmlformats-package.relationships+xml"),
                    ("model", "application/vnd.ms-package.3dmanufacturing-3dmodel+xml"), ("gcode", "text/x.gcode")):
        ET.SubElement(types, "Default", Extension=ext, ContentType=ct)
    rels, root_rels = ET.Element("Relationships", xmlns=REL_NS), ET.Element("Relationships", xmlns=REL_NS)
    ET.SubElement(rels, "Relationship", Target="/" + member, Id="rel-1", Type=GCODE_REL)
    ET.SubElement(root_rels, "Relationship", Target="/3D/3dmodel.model", Id="rel-1",
                  Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel")
    scene = ET.Element("model", unit="millimeter", xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
                       attrib={"xmlns:BambuStudio": "http://schemas.bambulab.com/package/2021"})
    for name, text in (("Application", "BambuStudio-" + verified.version), ("BambuStudio:3mfVersion", "1")):
        ET.SubElement(scene, "metadata", name=name).text = text
    for tag in ("resources", "build"):
        ET.SubElement(scene, tag)

    info = ET.Element("config")
    _add_kv(ET.SubElement(info, "header"), "header_item",
            (("X-BBL-Client-Type", "slicer"), ("X-BBL-Client-Version", verified.version)))
    node = ET.SubElement(info, "plate")
    printer, profiles = cfg["printer_model"], find_bambu_profiles()
    if not profiles or Path(printer).name != printer:
        raise ValueError(f"cannot resolve printer model {printer!r}")
    if not (model_id := flatten_preset(profiles, "machine", printer).get("model_id")):
        raise ValueError(f"missing model ID for {printer}")
    _add_kv(node, "metadata", (
        ("index", 1), ("prediction", round(seconds)), ("weight", f"{verified.grams:.2f}"),
        ("printer_model_id", model_id), ("nozzle_diameters", cfg["nozzle_diameter"]),
        ("support_used", str(verified.support_s > 0).lower()),
    ))
    for k in ("filament_maps", "filament_volume_maps"):
        if (item := selected.find(f"metadata[@key='{k}']")) is not None:
            node.append(item)
    diameters = cfg["nozzle_diameter"].split(",")
    if len(diameters) != 1:
        raise ValueError("cannot verify physical nozzle assignments for a multi-nozzle print package")
    diameter, volume_type, lengths = diameters[0], cfg["nozzle_volume_type"], source.header["filament_mm_each"]
    positions = _filament_positions(verified.filament_g, len(lengths))
    for fid, grams in verified.filament_g.items():
        def field(k):
            values = re.split(r"[;,]", cfg[k])
            if int(fid) > len(values):
                raise ValueError(f"unresolved filament {fid}")
            return values[int(fid) - 1].strip()
        ET.SubElement(node, "filament", id=str(fid), tray_info_idx=field("filament_ids"),
                      type=field("filament_type"), color=field("filament_colour"),
                      used_m=f"{lengths[positions[int(fid)]] / 1000:.5f}", used_g=f"{grams:.2f}", group_id="0",
                      nozzle_diameter=diameter, volume_type=volume_type)
    ET.SubElement(node, "nozzle", id="0", extruder_id="1", diameter=diameter, volume_type=volume_type)
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in (("[Content_Types].xml", _xml(types)), ("_rels/.rels", _xml(root_rels)),
                              ("3D/3dmodel.model", _xml(scene)), (MODEL_SETTINGS, _xml(model)),
                              (PROJECT_SETTINGS, settings), (SLICE_INFO, _xml(info)), (REL_FILE, _xml(rels)),
                              (member, gcode), (member + ".md5", hashlib.md5(gcode).hexdigest().upper())):
            write_zip_entry(archive, name, payload)


def _check_contents(file, seconds, *, expected=None, gcode_sha256=None, material=None, orca_plate=None):
    plate = orca_plate if orca_plate is not None else 1
    member = f"Metadata/plate_{plate}.gcode"
    with zipfile.ZipFile(file) as archive:
        names = checked_zip_names(archive)
        if {n for n in names if n.lower().endswith(".gcode")} != {member}:
            raise ValueError("unexpected embedded plate toolpaths")
        data = archive.read(member)
        if ((expected is not None and data != expected)
                or (gcode_sha256 is not None and hashlib.sha256(data).hexdigest() != gcode_sha256)
                or archive.read(member + ".md5") != hashlib.md5(data).hexdigest().upper().encode()):
            raise ValueError("embedded G-code or MD5 differs from selected replay")
        meta = _plate(ET.fromstring(archive.read(MODEL_SETTINGS)), "plater_id", plate)
        info = _plate(ET.fromstring(archive.read(SLICE_INFO)), "index", plate)
        rels = ET.fromstring(archive.read(REL_FILE))
        native_prediction = info.find("metadata[@key='prediction']")
        if (meta.find(f"metadata[@key='gcode_file'][@value='{member}']") is None
                or native_prediction is None
                or native_prediction.get("value") not in (
                    {str(round(seconds)), str(int(seconds))} if orca_plate else {str(round(seconds))})
                or not any(r.get("Target") == "/" + member and r.get("Type") == GCODE_REL for r in rels)):
            raise ValueError("package plate relationship or time prediction failed verification")
        if orca_plate or material is not None:
            grams, per_tool = _measurement(material.get("grams")), material.get("filament_g")
            if not isinstance(per_tool, dict) or not per_tool:
                raise ValueError("invalid per-filament measurements")
            weights = {int(k): _measurement(v) for k, v in per_tool.items()}
            if (node := info.find("metadata[@key='weight']")) is None or abs(_measurement(node.get("value")) - grams) > 0.00501:
                raise ValueError("package weight differs from replayed filament")
            used = info.findall("filament")
            if {int(f.get("id")) for f in used} != set(weights):
                raise ValueError("package tool mapping differs from measured material")
            if any(abs(_measurement(f.get("used_g")) - weights[int(f.get("id"))]) > 0.00501 for f in used):
                raise ValueError("package filament weights differ from measured material")
            if orca_plate:
                stats = json.loads(archive.read(f"Metadata/plate_{plate}.statistics.json"))
                measured, per_tool = _sample(_plate_entry(_orca_result(stats, plate), plate), plate, 0)
                if (measured["total_s"], measured["grams"], per_tool) != (seconds, grams, weights):
                    raise ValueError("embedded Orca statistics differ from the verified slice")
                if len(used) != len(weights):
                    raise ValueError("duplicate package filament ID")
                if not (footer := re.search(rb"(?m)^; filament used \[g\] = ([^\r\n]+)", data)):
                    raise ValueError("missing Orca G-code filament weights")
                gcode_weights = [_measurement(g) for g in footer[1].split(b",")]
                if (max(weights) > len(gcode_weights)
                        or any(abs(g - weights.get(i, 0)) > 0.00501 for i, g in enumerate(gcode_weights, 1))):
                    raise ValueError("G-code filament weights differ from Orca statistics")
                return data
            header = data.split(b"; HEADER_BLOCK_END", 1)[0]
            def header_nums(name):
                if not (m := _filament_header_match(header, name)):
                    raise ValueError("missing per-tool G-code filament header")
                return [_measurement(x) for x in m[2].split(b",")]
            gl, ml = header_nums(b"weight [g]"), header_nums(b"length [mm]")
            if len(gl) != len(ml):
                raise ValueError("G-code filament headers differ from package metadata")
            if declared := re.search(rb"(?m)^; filament:\s*([^\r\n]+)", header):
                if list(map(int, declared[1].split(b","))) != sorted(weights):
                    raise ValueError("G-code filament IDs differ from package metadata")
            positions = _filament_positions(weights, len(gl))
            if any(g or m for i, (g, m) in enumerate(zip(gl, ml)) if i not in positions.values()):
                raise ValueError("G-code header contains unreported filament")
            for f in used:
                fid = int(f.get("id"))
                i = positions[fid]
                if (abs(gl[i] - weights[fid]) > 0.011
                        or abs(_measurement(f.get("used_m")) * 1000 - ml[i]) > 0.0051):
                    raise ValueError("G-code filament headers differ from package metadata")
        scene = ET.fromstring(archive.read("3D/3dmodel.model"))
        if scene.find(".//{*}object") is not None or scene.find(".//{*}item") is not None:
            raise ValueError("print package has a model in the build")
    return data


def _package_record(provenance):
    return (provenance.get("sliced_package") or provenance.get("inner_walls")) if isinstance(provenance, dict) else None


def published_provenance(path):
    expected = []
    for suffix in (".inner-walls.gcode.3mf", ".gcode.3mf"):
        if not path.name.endswith(suffix):
            continue
        sidecar = path.with_name(path.name.removesuffix(suffix) + ".provenance.json")
        expected.append(str(sidecar))
        if sidecar.is_file():
            data = json.loads(sidecar.read_text())
            if isinstance(record := _package_record(data), dict) and record.get("package") == path.name:
                return sidecar, data
    raise ValueError("sliced package requires matching companion provenance at " + " or ".join(expected))


def verify_published(project, provenance, plate):
    record = _package_record(provenance)
    project_sha = provenance.get("output_sha256") if isinstance(provenance, dict) else None
    orca = isinstance(provenance, dict) and sliced_by_orca(provenance)
    if (not isinstance(record, dict) or record.get("status") != "accepted" or record.get("package") != project.path.name
            or type(record.get("package_plate")) is not int or record["package_plate"] != (provenance.get("plate") if orca else 1)
            or not isinstance(project_sha, str) or len(project_sha) != 64 or record.get("project_sha256") != project_sha
            or type(provenance.get("plate")) is not int or record.get("plate") != provenance.get("plate")):
        raise ValueError("provenance does not identify this sliced package")
    if plate is not None and plate != record["package_plate"]:
        raise ValueError(f"plate {plate} is missing from the sliced package")
    if record.get("package_sha256") != project.sha256:
        raise ValueError("sliced package SHA-256 differs from provenance")
    try:
        if record is provenance.get("sliced_package"):
            seconds = record["time_s"]
        else:
            chosen = next(t for t in record["trials"] if t["increase_pct"] == record["selected_pct"])
            seconds = record["time_s"] if "routing_strategy" in record else chosen["time_s"]
        gcode_sha256 = record["final_gcode_sha256"]
    except (KeyError, StopIteration, TypeError) as exc:
        raise ValueError("provenance is missing the selected sliced trial") from exc
    if (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0
            or not isinstance(gcode_sha256, str) or len(gcode_sha256) != 64):
        raise ValueError("invalid sliced trial time or G-code hash in provenance")
    try:
        _check_contents(io.BytesIO(project.data), _measurement(provenance["time_s"]) if orca else seconds,
                        gcode_sha256=gcode_sha256, orca_plate=record["package_plate"] if orca else None,
                        material=record if "filament_g" in record or "grams" in record else None)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"invalid sliced package contents: {exc}") from exc
    return seconds, record


def verify(path, expected, seconds, *, material=None, orca_plate=None):
    data = _check_contents(path, seconds, expected=expected, material=material, orca_plate=orca_plate)
    if orca_plate is not None:
        return data, None
    with timed("sliced_package_import_s"), tempfile.TemporaryDirectory(prefix="studio-read-", dir=path.parent) as tmp:
        (settings := Path(tmp) / "settings").mkdir()
        result = subprocess.run(
            [str(cli_path().resolve()), "--datadir", str(settings.resolve()),
             "--outputdir", str(Path(tmp).resolve()), "--debug", "3", "--info", str(path.resolve())],
            cwd=tmp, capture_output=True, text=True, errors="replace", timeout=120,
        )
    log = result.stdout + result.stderr
    imported = all(m in log for m in (f"from 3mf {PLATE_GCODE}, ret 1", "IMPORT_STAGE_LOADING_PLATES, m_plater_data size 1,",
                                      "plate 1, thumbnail_file=", "IMPORT_STAGE_FINISH"))
    meshless = result.returncode == 250 and "The supplied file couldn't be read because it's empty" in log
    if not imported or (result.returncode and not meshless):
        raise ValueError(f"Bambu Studio import exit {result.returncode}, "
                         f"single sliced plate imported={imported}: {log.strip().splitlines()[-1:]}")
    return data, result.returncode


def replacement_material(data, before, after, verified, expected_delta):
    """Bind grams and the three native filament headers to the replayed extrusion delta."""
    from .gcode import _tool_setting

    lengths, grams = list(before.header["filament_mm_each"]), {int(k): v for k, v in verified.filament_g.items()}
    positions = _filament_positions(grams, len(lengths))
    deltas = dict.fromkeys(positions, 0.)
    for a, sign in ((before, -1), (after, 1)):
        for (_, tool), amount in a.extrusion_mm_by_feature_tool.items():
            if tool + 1 not in positions:
                raise ValueError("cannot attribute commanded filament to a physical tool")
            deltas[tool + 1] += sign * amount
    if (any(abs(d - expected_delta.get(fid - 1, 0)) > 1e-4 for fid, d in deltas.items())
            or any(abs(v) > 1e-4 for tool, v in expected_delta.items() if tool + 1 not in positions)):
        raise ValueError("replayed extrusion differs from bounded replacements")
    areas, volumes, weights = ([0.] * len(lengths) for _ in range(3))
    for fid, i in positions.items():
        area = math.pi * (_tool_setting(after.config, "filament_diameter", fid - 1, 0) / 2) ** 2
        density = _tool_setting(after.config, "filament_density", fid - 1, 0)
        if min(area, density) <= 0:
            raise ValueError("no matched native filament usage and density")
        lengths[i] += deltas[fid]
        volumes[i] = deltas[fid] * area
        grams[fid] += volumes[i] * density / 1000
        if min(grams[fid], lengths[i]) < 0:
            raise ValueError("invalid final material estimate")
        areas[i], weights[i] = area, grams[fid]
    header, marker, body = data.partition(b"; HEADER_BLOCK_END")
    if not marker:
        raise ValueError("missing Bambu material header")
    for name in (b"length [mm]", b"volume [cm^3]", b"weight [g]"):
        if not (match := _filament_header_match(header, name)) or len(match[2].split(b",")) != len(lengths):
            raise ValueError("invalid per-tool material header")
        if name == b"volume [cm^3]":
            targets = []
            for i, (v, delta) in enumerate(zip((float(x) for x in match[2].split(b",")), volumes)):
                volume = before.header["filament_mm_each"][i] * areas[i]
                scale = 1 if abs(v - volume) <= 0.12 else 0.001
                if abs(v - volume * scale) > 0.12:
                    raise ValueError("unresolved native filament-volume units")
                targets.append(v + delta * scale)
        else:
            targets = lengths if name == b"length [mm]" else weights
        header = header[:match.start(2)] + b", ".join(f"{v:.5f}".encode() for v in targets) + header[match.end(2):]
    after.header.update(filament_mm_each=lengths, filament_mm=sum(lengths),
                        filament_g_each=weights, filament_g=sum(grams.values()))
    return header + marker + body, replace(verified, grams=sum(grams.values()), filament_g=grams)
