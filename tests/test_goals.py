from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opt3mf.gcode import analyze
from opt3mf.geometry import section_bands


class Goals(unittest.TestCase):
    def test_strong_measures_equal_volume_paths_against_fixed_fixtures(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from opt3mf.piece_capacity import capacity_ratios, measure_body_sections, prepare_body_loads
        from opt3mf.runtime import placement_offset
        from opt3mf.section_scoring import IDENTITY

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "coupon.3mf"
            model.with_suffix(".loads.json").write_text(json.dumps({
                "input_sha256": "coupon", "cases": [{"kind": "tension", "axis": "x"}],
            }))
            project = SimpleNamespace(
                path=model, data=b"mesh", objects_on_plate=lambda plate: [{"id": "1"}],
                has_shared_objects_across_plates=lambda plate: [],
            )
            mesh = [((0, 0, 0), (10, 0, 0), (10, 10, .2))]
            prefix = ("; filament_diameter = 1.75\n; CONFIG_BLOCK_END\nM83\nT0\n"
                      "; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; LAYER_HEIGHT: 0.2\n"
                      "; FEATURE: Sparse infill\n")
            cases, source, _ = prepare_body_loads(model.with_suffix(".loads.json"), "coupon", "1", mesh)
            self.assertEqual(source, "declared")

            def sections(gcode, rotation=None):
                offset = placement_offset(project, 1, gcode, oid="1", rotation=rotation, mesh=mesh)
                return measure_body_sections(gcode, cases, rotation or IDENTITY, offset)[0]

            across = model.with_suffix(".gcode")
            across.write_text(prefix + "G1 X1 Y5 Z0.2 F600\nG1 X9 E1\n")
            reference = sections(analyze(across))

            def pct(gcode, rotation=None):
                ratios = capacity_ratios("1", reference, sections(gcode, rotation), floor=None)
                return 100 * min(r for r in ratios if r is not None)

            self.assertEqual(pct(analyze(across)), 100)
            rotated = model.with_name("rotated.gcode")
            rotated.write_text(prefix + "G1 X5 Y1 Z0.2 F600\nG1 Y9 E1\n")
            rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
            shifted = model.with_name("shifted.gcode")
            shifted.write_text(prefix + "G1 X15 Y31 Z0.2 F600\nG1 Y39 E1\n")
            moved = [tuple((20-y, 30+x, z) for x, y, z in tri) for tri in mesh]
            with patch("opt3mf.geometry.iter_placement_triangles", return_value=[("1", moved)]):
                self.assertAlmostEqual(pct(analyze(shifted), rotation), 100)
            disconnected = model.with_name("disconnected.gcode")
            disconnected.write_text(prefix + "G1 X1 Y5 Z0.2 F600\nG1 X4 E0.5\nG1 X6\nG1 X9 E0.5\n")
            for path in (rotated, disconnected):
                with self.subTest(toolpath=path.name):
                    candidate = analyze(path)
                    self.assertAlmostEqual(sum(candidate.volume), sum(analyze(across).volume))
                    self.assertEqual(pct(candidate), 0)


    def test_cross_sections_subtract_holes_and_count_disjoint_regions(self):
        def sides(x, y, w, d):
            corners = [(x, y), (x + w, y), (x + w, y + d), (x, y + d)]
            out = []
            for a, b in zip(corners, corners[1:] + corners[:1]):
                u, v, w, t = (*a, 0), (*b, 0), (*b, 5), (*a, 5)
                out.extend(((u, v, w), (u, w, t)))
            return out
        triangles = sides(0, 0, 10, 10) + sides(3, 3, 4, 4) + sides(20, 0, 2, 2)
        for section in section_bands(triangles):
            self.assertEqual((section.area, section.components, section.holes), (88, 2, 1))
            self.assertGreater(section.inertia_y, section.inertia_x)
        self.assertEqual(section_bands(sides(0, 0, 10, 10)[:-1]), [])


if __name__ == "__main__":
    unittest.main()
