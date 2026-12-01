from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opt3mf import calibration
from opt3mf.search import select_winner
from opt3mf.gcode import analyze
from opt3mf.geometry import section_bands
from opt3mf.search import (
    GOAL_PRESETS, PRIMARY_METRIC,
)


class Goals(unittest.TestCase):
    baseline = {"time_s": 1000.0, "grams": 20.0, "quality_index": 100.0,
                "quality_worst": 100.0, "stiffness_pct": 100.0, "deposited_capacity_pct": 100.0}


    def choose(self, goal, *changes):
        weights, limits = GOAL_PRESETS[goal]
        return select_winner([{**self.baseline, **change} for change in changes],
                              self.baseline, self.baseline, weights, limits,
                              primary=PRIMARY_METRIC.get(goal),
                              resolution={"time_s": 2, "grams": .01, "quality_index": .5,
                                          "stiffness_pct": .5, "deposited_capacity_pct": .5})


    def test_specialized_goals_optimize_their_primary_metric(self):
        self.assertEqual(self.choose("fast", {"time_s": 900, "grams": 25},
                                     {"time_s": 950, "grams": 10})["time_s"], 900)
        self.assertEqual(self.choose("light", {"time_s": 1080, "grams": 19.95})["grams"], 19.95)
        self.assertEqual(self.choose("strong", {"deposited_capacity_pct": 125, "stiffness_pct": 90, "grams": 25},
                                     {"deposited_capacity_pct": 120, "stiffness_pct": 200, "grams": 20})["deposited_capacity_pct"], 125)


    def test_strong_measures_equal_volume_paths_against_fixed_fixtures(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from opt3mf.optimize import _strong_capacity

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
            across = model.with_suffix(".gcode")
            across.write_text(prefix + "G1 X1 Y5 Z0.2 F600\nG1 X9 E1\n")
            with patch("opt3mf.geometry.iter_placement_triangles", return_value=[("1", mesh)]):
                score_path, evidence = _strong_capacity(
                    project, "coupon", 1, SimpleNamespace(gcode_path=across), analyze
                )
            self.assertEqual(evidence["load_source"], "declared")
            self.assertEqual(score_path(project, analyze(across))["deposited_capacity_pct"], 100)
            from opt3mf.gcode import deposition_digest
            parsed = analyze(across)
            summary = {"diagnostics": {"config": parsed.config}, "deposition_digest": deposition_digest(parsed)}
            def unexpected_replay():
                self.fail("matching deposited sections should not need another replay")
            self.assertEqual(score_path(project, summary=summary, replay_path=unexpected_replay), score_path(project, parsed))
            rotated = model.with_name("rotated.gcode")
            rotated.write_text(prefix + "G1 X5 Y1 Z0.2 F600\nG1 Y9 E1\n")
            rotation = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
            shifted = model.with_name("shifted.gcode")
            shifted.write_text(prefix + "G1 X15 Y31 Z0.2 F600\nG1 Y39 E1\n")
            moved = [tuple((20-y, 30+x, z) for x, y, z in tri) for tri in mesh]
            with patch("opt3mf.geometry.iter_placement_triangles", return_value=[("1", moved)]):
                self.assertAlmostEqual(score_path(project, analyze(shifted), rotation)["deposited_capacity_pct"], 100)
            disconnected = model.with_name("disconnected.gcode")
            disconnected.write_text(prefix + "G1 X1 Y5 Z0.2 F600\nG1 X4 E0.5\nG1 X6\nG1 X9 E0.5\n")
            for path in (rotated, disconnected):
                with self.subTest(toolpath=path.name):
                    candidate = analyze(path)
                    self.assertAlmostEqual(sum(candidate.volume), sum(parsed.volume))
                    candidate_summary = {
                        "diagnostics": {"config": candidate.config},
                        "deposition_digest": deposition_digest(candidate),
                    }
                    measured = score_path(project, summary=candidate_summary, replay_path=lambda: candidate)
                    self.assertEqual(measured["deposited_capacity_pct"], 0)
                    self.assertEqual(measured, score_path(project, candidate))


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


    def test_configured_flow_needs_evidence_of_use_on_completed_print(self):
        record = {"machine": "a1", "outcome": "ok", "real_time_s": 120,
                  "flow_evidence_version": 2, "flow_cap": 24, "flow_near_cap_s": 5}
        self.assertEqual(calibration.validated_flow([record]), 24)
        for override in ({"flow_evidence_version": None}, {"machine": None}, {"real_time_s": None}, {"flow_near_cap_s": 4},
                         {"issue": "under-extrusion"}, {"issues": {}},
                         {"issues": [], "issue": {"type": "under-extrusion"}}):
            self.assertEqual(calibration.validated_flow([{**record, **override}]), 0)


if __name__ == "__main__":
    unittest.main()
