from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from opt3mf import geometry
from opt3mf.cli import main
from opt3mf.project import (
    A1_MINI_DEFAULTS, MODEL_SETTINGS, PROJECT_SETTINGS, Change, Project, build_model_settings, convert_plain_3dmodel,
    parse_plain_3mf,
)

_PLAIN_MODEL_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" unit="millimeter">'
    "<resources>"
    '<object id="1" name="widget" type="model">'
    "<mesh><vertices>"
    '<vertex x="0" y="0" z="0"/><vertex x="20" y="0" z="0"/>'
    '<vertex x="0" y="20" z="0"/><vertex x="20" y="20" z="10"/>'
    "</vertices>"
    '<triangle v1="0" v2="1" v3="2"/><triangle v1="1" v2="3" v3="2"/>'
    "</mesh></object>"
    "</resources>"
    '<build><item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 0"/></build>'
    "</model>"
)


def _zip_bytes(members: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _synthetic_3mf(*, with_gcode: bool = False, with_paint: bool = False) -> bytes:
    paint = ' paint_supports="04"' if with_paint else ""
    members: dict[str, str | bytes] = {
        PROJECT_SETTINGS: json.dumps({
            "printer_settings_id": "Bambu Lab A1 mini 0.4 nozzle",
            "print_settings_id": "0.20mm Standard @BBL A1M",
            "filament_settings_id": ["Bambu PLA Basic @BBL A1M"],
        }),
        MODEL_SETTINGS: (
            '<config><object id="2"><metadata key="name" value="bracket"/>'
            '<part id="1" subtype="normal_part"><metadata key="name" value="bracket"/></part>'
            '</object><plate><metadata key="plater_id" value="1"/>'
            '<model_instance><metadata key="object_id" value="2"/></model_instance></plate></config>'
        ),
        "3D/Objects/object_2.model": f"<model><triangle v1='0' v2='1' v3='2'{paint}/></model>",
    }
    if with_gcode:
        members.update({
            "Metadata/plate_1.gcode": "G28\n",
            "Metadata/plate_1.gcode.md5": "abc",
            "Metadata/slice_info.config": "<config/>",
        })
    return _zip_bytes(members)


class Opt3mfTests(unittest.TestCase):
    def test_info_and_surgical_repack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "part.gcode.3mf"
            p.write_bytes(_synthetic_3mf(with_gcode=True, with_paint=True))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["diagnose", str(p), "--json"]), 0)
            proj = Project(p)
            self.assertTrue(proj.has_gcode and proj.has_paint)
            out = proj.repack({PROJECT_SETTINGS: b'{"ok": 1}\n'})
            with zipfile.ZipFile(io.BytesIO(out)) as zf:
                names = set(zf.namelist())
                self.assertNotIn("Metadata/plate_1.gcode", names)
                self.assertNotIn("Metadata/plate_1.gcode.md5", names)
                self.assertIn('paint_supports="04"', zf.read("3D/Objects/object_2.model").decode())

    def test_invalid_archives_are_rejected(self) -> None:
        bad_json = Project("o.3mf", data=_synthetic_3mf()).repack({PROJECT_SETTINGS: b"[]"})
        no_model = _zip_bytes({"notes.txt": "notes"})
        with tempfile.TemporaryDirectory() as tmp:
            for name, raw, msg in (
                ("bad.3mf", bad_json, f"{PROJECT_SETTINGS} must contain a JSON object"),
                ("ordinary.zip", no_model, "missing model entry"),
            ):
                with self.subTest(name=name), contextlib.redirect_stderr(io.StringIO()) as err:
                    p = Path(tmp) / name
                    p.write_bytes(raw)
                    self.assertEqual(main(["diagnose", str(p)]), 2)
                    self.assertIn(msg, err.getvalue())
        with self.assertRaises(ValueError):
            Project("bad.3mf", data=_zip_bytes({"../escape.txt": "x"}))
        big = _zip_bytes({"3D/3dmodel.model": b"x" * 700, "Metadata/preview": b"y" * 700})
        with patch("opt3mf.project.MAX_PROJECT_SIZE", 1000), \
             patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("inflated before size check")):
            with self.assertRaisesRegex(ValueError, "Expanded 3MF"):
                Project("compressed.3mf", data=big)


    def test_repack_streams_gcode_of_untouched_plate(self) -> None:
        member = "Metadata/plate_2.gcode"
        gcode = b"G1 X10 Y10\n" * 100_000
        data = Project("o.3mf", data=_synthetic_3mf(with_gcode=True)).repack({member: gcode}, strip_gcode=False)
        project = Project("multi.3mf", data=data)
        self.assertEqual(project.repack_changes([], strip_plate=1), data)
        with patch.object(zipfile.ZipFile, "read", autospec=True, side_effect=zipfile.ZipFile.read) as reads:
            output = project.repack_changes([Change("wall_loops", "3", "2")], strip_plate=1)
        entries = [e.filename if isinstance(e, zipfile.ZipInfo) else e for _, e in (c.args for c in reads.call_args_list)]
        self.assertNotIn(member, entries)
        with zipfile.ZipFile(io.BytesIO(output)) as archive:
            self.assertNotIn("Metadata/plate_1.gcode", archive.namelist())
            self.assertEqual(archive.read(member), gcode)
        self.assertEqual(Project("edited.3mf", data=output).get_effective("wall_loops", "2"), "3")


    def test_plain_3mf_convert_bootstrap_and_model_settings(self) -> None:
        objects, plates = parse_plain_3mf(_PLAIN_MODEL_XML)
        self.assertEqual(([o["id"] for o in objects], objects[0]["name"], plates),
                         (["1"], "widget", [{"plate": 1, "objects": ["1"]}]))

        uri = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
        model = _PLAIN_MODEL_XML.replace('unit="millimeter"', f'unit="millimeter" xmlns:m="{uri}"').replace(
            "<resources>", '<resources><m:colorgroup id="9"><m:color color="#FF0000"/></m:colorgroup>')
        new_xml, wrappers = convert_plain_3dmodel(model)
        root = ET.fromstring(new_xml)
        core = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
        self.assertEqual([o.get("id") for o in root.findall(f"{core}resources/{core}object")], ["1", "2"])
        self.assertEqual(root.find(f"{core}build/{core}item").get("objectid"), "2")
        self.assertEqual((wrappers[0]["mesh_id"], wrappers[0]["id"]), ("1", "2"))
        self.assertEqual(root.find(f".//{{{uri}}}color").get("color"), "#FF0000")
        self.assertEqual(new_xml.count(b"xmlns:m="), 1)
        meta = {m.get("name"): m.text for m in root.findall(f"{core}metadata")}
        self.assertRegex(meta["Application"], r"^BambuStudio-\d")
        self.assertEqual(meta["BambuStudio:3mfVersion"], "1")
        parts = wrappers[0]["transform"].split()
        self.assertEqual(len(parts), 12)
        self.assertAlmostEqual(float(parts[11]), 0.0, places=6)

        ms = ET.fromstring(build_model_settings([{
            "id": "2", "mesh_id": "1", "name": "widget", "extruder": "1",
            "transform": "1 0 0 0 1 0 0 0 1 90 90 0",
        }]).decode())
        self.assertEqual((ms.find("object").get("id"), ms.find("object/part").get("id")), ("2", "1"))
        self.assertIn("filament_maps", {m.get("key") for m in ms.find("plate").findall("metadata")})
        self.assertEqual(ms.find("assemble/assemble_item").get("object_id"), "2")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.3mf"
            p.write_bytes(_zip_bytes({"3D/3dmodel.model": _PLAIN_MODEL_XML}))
            proj = Project(p)
            self.assertEqual(proj.kind, "geometry_3mf")
            data = proj.bootstrap_3mf(**A1_MINI_DEFAULTS)
            p.write_bytes(data)
            proj2 = Project(p, data=data)
            self.assertEqual((proj2.kind, proj2.has_gcode), ("bambu_3mf", False))
            self.assertEqual((len(proj2.info()["plates"]), len(proj2.info()["objects"])), (1, 1))
            tris = geometry.extract_triangles(p)
            self.assertTrue(tris and all(math.isfinite(c) for objs in tris.values() for t in objs for v in t for c in v))


    def test_multiplate_ams_and_modifier_locking(self) -> None:
        mesh = (
            '<model><resources><object id="{id}"><mesh><vertices>'
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="10" y="10" z="10"/>'
            "</vertices><triangle v1='0' v2='1' v3='2'/><triangle v1='1' v2='3' v3='2'/>"
            "</mesh></object></resources></model>"
        )
        multi = _zip_bytes({
            PROJECT_SETTINGS: json.dumps({
                "printer_settings_id": "Bambu Lab A1", "print_settings_id": "0.20mm Standard @BBL A1",
                "filament_settings_id": ["PLA Basic", "PLA Matte", "PETG Basic", "ASA Basic"],
                "nozzle_diameter": ["0.4"],
            }),
            MODEL_SETTINGS: (
                '<config>'
                '<object id="2"><metadata key="name" value="left"/><part id="1" subtype="normal_part"/></object>'
                '<object id="3"><metadata key="name" value="right"/><part id="4" subtype="normal_part"/></object>'
                '<plate><metadata key="plater_id" value="1"/><model_instance><metadata key="object_id" value="2"/></model_instance></plate>'
                '<plate><metadata key="plater_id" value="2"/><model_instance><metadata key="object_id" value="3"/></model_instance></plate>'
                '</config>'
            ),
            "3D/Objects/object_2.model": mesh.format(id=1),
            "3D/Objects/object_3.model": mesh.format(id=4),
        })
        proj = Project("multi.3mf", data=multi)
        info = proj.info()
        self.assertEqual([p["objects"] for p in info["plates"]], [["2"], ["3"]])
        self.assertEqual(len(info["filaments"]), 4)
        self.assertEqual([o["id"] for o in proj.objects_on_plate(1)], ["2"])
        self.assertEqual(proj.has_shared_objects_across_plates(1), [])

        mod_xml = (
            '<config><object id="2"><metadata key="name" value="bracket"/>'
            '<part id="1" subtype="normal_part"/><part id="9" subtype="modifier_part"/></object>'
            '<plate><metadata key="plater_id" value="1"/><model_instance><metadata key="object_id" value="2"/></model_instance></plate></config>'
        )
        mod = Project("mod.3mf", data=Project("o.3mf", data=_synthetic_3mf()).repack({MODEL_SETTINGS: mod_xml.encode()}))
        self.assertTrue(mod.is_object_locked("2"))
        self.assertTrue(mod.info()["objects"][0]["has_modifiers"])




if __name__ == "__main__":
    unittest.main()
