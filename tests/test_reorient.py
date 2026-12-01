from __future__ import annotations

import io
import unittest
import zipfile
from pathlib import Path

from opt3mf.project_rotation import (
    _build_bbox,
    _rotate_vertices,
    create_rotated_3mf,
)

ROOT = Path(__file__).resolve().parent.parent

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
ROT_Z90 = ((0, -1, 0), (1, 0, 0), (0, 0, 1))


def _model_xml(objects: str, build: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
        'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
        'unit="millimeter">'
        "<resources>" + objects + "</resources>"
        "<build>" + build + "</build>"
        "</model>"
    )


def _inline_object(obj_id: str, size: float = 20.0,
                   offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
                   size_y: float | None = None) -> str:
    ox, oy, oz = offset
    sy = size if size_y is None else size_y
    def v(x: float, y: float, z: float) -> str:
        return f'<vertex x="{x + ox}" y="{y + oy}" z="{z + oz}"/>'
    return (
        f'<object id="{obj_id}" type="model"><mesh><vertices>'
        + v(0, 0, 0) + v(size, 0, 0)
        + v(size, sy, 0) + v(0, sy, 0)
        + v(0, 0, size) + v(size, 0, size)
        + v(size, sy, size) + v(0, sy, size)
        + "</vertices><triangles>"
        '<triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/>'
        '<triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>'
        '<triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>'
        '<triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>'
        '<triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/>'
        '<triangle v1="3" v2="0" v3="4"/><triangle v1="3" v2="4" v3="7"/>'
        "</triangles></mesh></object>"
    )


def _wrapper(obj_id: str, mesh_id: str) -> str:
    return (
        f'<object id="{obj_id}" type="model"><components>'
        f'<component objectid="{mesh_id}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
        "</components></object>"
    )


def _write_3mf(path: Path, model_xml: str, model_settings: str = "") -> Path:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Override PartName="/Metadata/model_settings.config" ContentType="application/json"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>'
            "</Relationships>",
        )
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings or "<config/>")
        zf.writestr("Metadata/project_settings.config",
                    '{"printable_area":["0x0","180x0","180x180","0x180"],"printable_height":"180"}')
    path.write_bytes(buf.getvalue())
    return path


class TestCreateRotated3mf(unittest.TestCase):
    def _project(self, tmp: Path, size: float = 20.0):
        from opt3mf.project import Project

        model = _model_xml(
            _inline_object("3", size) + _wrapper("2", "3"),
            '<item objectid="2" transform="1 0 0 0 1 0 0 0 1 80 80 0"/>',
        )
        path = _write_3mf(tmp / "part.3mf", model)
        return Project(path)


    def test_rotates_scaled_build_and_component_in_world_coordinates(self):
        import tempfile
        from opt3mf import geometry
        from opt3mf.project import Project

        with tempfile.TemporaryDirectory() as td:
            for component_scale in (1, 1.25):
                with self.subTest(component_scale=component_scale):
                    wrapper = _wrapper("2", "3").replace(
                        "1 0 0 0 1 0 0 0 1 0 0 0",
                        f"{component_scale} 0 0 0 {component_scale} 0 0 0 {component_scale} 2 -3 4",
                    )
                    model = _model_xml(_inline_object("3", 20, size_y=10) + wrapper,
                                      '<item objectid="2" transform="0 -.9 0 .9 0 0 0 0 .9 80 80 2"/>')
                    settings = ('<config><assemble_item object_id="2" '
                                'transform=".9 0 0 0 .9 0 0 0 .9 10 10 0"/></config>')
                    project = Project(_write_3mf(Path(td) / "scaled.3mf", model, settings))
                    data = create_rotated_3mf(project, "2", ROT_Z90, diagnose=True)

                    def vertices(raw):
                        _, mesh = next(geometry.iter_placement_triangles(io.BytesIO(raw)))
                        return [v for tri in mesh for v in tri]

                    placed = vertices(project.data)
                    bounds = _build_bbox(placed)
                    center = tuple((bounds[i] + bounds[i + 1]) / 2 for i in (0, 2, 4))
                    expected = _rotate_vertices(placed, ROT_Z90, center)
                    for actual, target in zip(vertices(data), expected):
                        for value, wanted in zip(actual, (target[0], target[1], target[2] - bounds[4])):
                            self.assertAlmostEqual(value, wanted, places=5)


    def test_oversize_rotation_rejected(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            project = self._project(Path(td), size=200.0)
            self.assertIsNone(create_rotated_3mf(project, "2", ROT_Z90))


if __name__ == "__main__":
    unittest.main()
