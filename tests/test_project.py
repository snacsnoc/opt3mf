from __future__ import annotations

import io
import unittest
import zipfile
from xml.etree import ElementTree as ET

from opt3mf.project import Change, Project, convert_plain_3dmodel


class TestPaintLock(unittest.TestCase):
    def _project(self, path, painted: bool):
        import zipfile

        paint = ' paint_color="1" paint_seam="1"' if painted else ""
        model = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" unit="millimeter">'
            "<resources>"
            f'<object id="1" type="model"{paint}><mesh><vertices>'
            '<vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/>'
            '<vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/>'
            "</vertices><triangles/></mesh></object>"
            '<object id="2" type="model"><components><component objectid="1"/>'
            "</components></object>"
            "</resources>"
            '<build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 80 80 0"/></build>'
            "</model>"
        )
        settings = (
            '<?xml version="1.0" encoding="UTF-8"?><config>'
            '<object id="2"><metadata key="name" value="painted"/>'
            '<part id="1" subtype="normal_part"/></object>'
            "</config>"
        )
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml",
                       '<?xml version="1.0" encoding="utf-8"?>'
                       '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                       '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                       '<Override PartName="/Metadata/model_settings.config" ContentType="application/json"/>'
                       "</Types>")
            z.writestr("_rels/.rels",
                       '<?xml version="1.0" encoding="utf-8"?>'
                       '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                       '<Relationship Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>'
                       "</Relationships>")
            z.writestr("3D/3dmodel.model", model)
            z.writestr("Metadata/model_settings.config", settings)
            z.writestr("Metadata/project_settings.config", "{}")
        return Project(path)

    def test_painted_mesh_locks_the_wrapper(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            proj = self._project(Path(td) / "painted.3mf", painted=True)
            self.assertTrue(proj.has_paint)
            self.assertTrue(proj.is_object_locked("2"), "wrapper of a painted mesh must be locked")
            child = proj.with_settings([Change("outer_wall_speed", "250")], 1)
            reopened = Project(proj.path, child.data)
            self.assertEqual(child.info(), reopened.info())
            self.assertEqual(child.locked_objects, reopened.locked_objects)
            self.assertEqual(child.print_settings, reopened.print_settings)


class TestPlainAssemblyConversion(unittest.TestCase):
    mesh = ('<object id="1" type="model"><mesh><vertices>'
            '<vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>'
            '<vertex x="0" y="2" z="1"/></vertices>'
            '<triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object>')

    def model(self, resources, items, unit="millimeter"):
        return (f'<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" unit="{unit}">'
                f'<resources>{self.mesh}{resources}</resources><build>{items}</build></model>')


    def test_assembly_uses_row_transforms_and_keeps_shared_deep_parts(self):
        from opt3mf.geometry import extract_triangles
        chain = "".join(f'<object id="{i}"><components><component objectid="{i-1}"/></components></object>'
                        for i in range(2, 16))
        assembly = ('<object id="16"><components><component objectid="1"/>'
                    '<component objectid="15" transform="0 1 0 -1 0 0 0 0 1 4 5 0"/>'
                    '</components></object>')
        xml = self.model(chain + assembly, '<item objectid="16"/>')
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("3D/3dmodel.model", xml)
        original = extract_triangles(data)
        converted, wrappers = convert_plain_3dmodel(xml)
        mesh = ET.fromstring(converted).find(f".//{{*}}object[@id='{wrappers[0]['mesh_id']}']/{{*}}mesh")
        actual = [tuple(float(v.get(k)) for k in "xyz") for v in mesh.findall(".//{*}vertex")]
        self.assertEqual(len(mesh.findall(".//{*}triangle")), 2)
        self.assertEqual(actual, [v for triangle in original["16"] for v in triangle])
        self.assertEqual(actual[4], (4, 6, 0))


if __name__ == "__main__":
    unittest.main()
