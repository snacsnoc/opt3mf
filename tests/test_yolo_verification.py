from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from opt3mf import cli, quality, slicer, yolo
from opt3mf.geometry_checks import HoleIntrusion, check_geometry, section_integrity
from opt3mf.section_scoring import rank, section_proxies
from tests.placement_fixture import box_triangles

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def isolated_cache(root, slices="slices"):
    return patch.multiple(slicer, CACHE_DIR=root / "cache", SLICES_DIR=root / slices)


def roads(segments, width=0.5, height=0.2):
    return SimpleNamespace(
        features=["Inner wall"],
        feat=[0] * len(segments),
        height=[height] * len(segments),
        layers=[{"z": height}],
        layer=[0] * len(segments),
        width=[width] * len(segments),
        x0=[s[0] for s in segments],
        y0=[s[1] for s in segments],
        x1=[s[2] for s in segments],
        y1=[s[3] for s in segments],
        path_length_xy=[math.dist(s[:2], s[2:]) for s in segments],
        volume=[math.dist(s[:2], s[2:]) * height * width for s in segments],
    )


def _dummy_project(object_ids=("1",)):
    return SimpleNamespace(
        data=b"mesh",
        objects_on_plate=lambda _: [{"id": oid} for oid in object_ids],
        has_shared_objects_across_plates=lambda _: False,
        get_effective=lambda key, oid=None: None,
    )


def _attach_geometry_meta(a):
    a.config = {"nozzle_diameter": ".4", "filament_diameter": "1.75"}
    a.uncertain_extrusion_features = set()
    a.extrusion_mm_by_feature_tool = {(0, 0): 1}
    return a


class TestYoloVerification(unittest.TestCase):
    def test_solid_backing_is_independent_of_segmentation(self):
        for count in (1, 10, 40, 100, 200):
            with self.subTest(count=count):
                segments = [(10 * i / count, 0, 10 * (i + 1) / count, 0) for i in range(count)]
                a = roads([(0, 0, .25, 0), *segments])
                a.z0 = a.z1 = [.2] + [.4] * count
                a.config = {}
                self.assertEqual(quality.solid_backing(a), (9.25, 0.0))

    def test_solid_floor_loses_bridge_backing(self):
        # The capped wave cube kept its upper floor after omitting the bridge
        # one layer above the support interface.
        def floor(with_bridge):
            a = roads([(0, y, 20, y) for y in (0, 0, .36, .72)])
            a.features = ["Support interface", "Bridge", "Internal solid infill"]
            a.feat = [0, 1, 2, 2]
            a.z0 = a.z1 = [.20, .50, .70, .70]
            a.config = {"support_top_z_distance": ".10"}
            if not with_bridge:
                a.volume[1] = 0
            return quality.solid_backing(a, split_bridge_ends=True)

        stock, capped = floor(True), floor(False)
        self.assertEqual(stock, (0.0, 0.0, 0.0))
        self.assertGreater(capped[0], 19)
        self.assertIn("unsupported solid run", yolo._solid_backing_regression(stock, capped, yolo._backing_limits(stock, .4, True)))

    def test_bridge_allowance_requires_a_backed_start(self):
        stock = (0., 0., 0.)
        limits = yolo._backing_limits(stock, .4, True)
        self.assertEqual(limits, (.5, 20., 20.))
        for start, end, category in ((1, 1, 1), (1, 0, 2), (0, 1, 0)):
            a = roads([(0, 0, 1, 0), (14, 0, 15, 0), (0, 0, 15, 0)])
            a.features, a.feat = ["Inner wall", "Bridge"], [0, 0, 1]
            a.z0 = a.z1 = [.2, .2, .4]
            a.volume[0] *= start
            a.volume[1] *= end
            a.config = {}
            spans = quality.solid_backing(a, split_bridge_ends=True, limits=limits)
            self.assertGreater(spans[category], 10)
            self.assertEqual(yolo._solid_backing_regression(stock, spans, limits) is None, bool(start))
            if category == 2:
                a.layers[0]["h"] = .2
                site = []
                quality.solid_backing(a, limits=(.5, 20., 10.), split_bridge_ends=True, failed_bridge_layer=site)
                self.assertEqual(site, [(.4, .2, 2, 2)])

    def test_bridge_return_starts_unsupported(self):
        a = roads([(0, 0, 1, 0), (0, 1, 1, 1), (0, 0, 8, 0), (8, 0, 8, 1), (8, 1, 0, 1)])
        a.features, a.feat = ["Inner wall", "Bridge"], [0, 0, 1, 1, 1]
        a.z0 = a.z1 = [.2, .2, .4, .4, .4]
        a.config = {}
        unbacked, _, _ = quality.solid_backing(a, split_bridge_ends=True)
        self.assertGreater(unbacked, 6)

    def test_overlapping_3mf_components_keep_real_openings(self):
        if find_spec("pyclipper") is None:
            self.skipTest("requires pyclipper")

        def moved(mesh, dx, dy, dz):
            return [tuple((x + dx, y + dy, z + dz) for x, y, z in face) for face in mesh]

        base = box_triangles(10, 10, .4)
        embedded = moved(box_triangles(2, 4, .3), 4, 3, .05)
        overlapping = moved(box_triangles(4, 4, .4), 8, 3, 0)
        cavity = [face[::-1] for face in embedded]
        a = _attach_geometry_meta(roads([(1, 5, 11, 5)] * 2))
        a.layer = [0, 1]
        a.layers = [{"z": .2, "h": .2}, {"z": .4, "h": .2}]
        project = _dummy_project()
        with patch("opt3mf.geometry.iter_placement_triangles",
                   return_value=[("1", [base, embedded, overlapping])]):
            result = check_geometry(project, 1, a)
            self.assertEqual(result["closed_mesh_sections"], 2)
            self.assertEqual(result["checked_hole_sections"], 0)
        with patch("opt3mf.geometry.iter_placement_triangles",
                   return_value=[("1", [base + cavity, overlapping])]):
            with self.assertRaisesRegex(HoleIntrusion, "required mesh hole") as failure:
                check_geometry(project, 1, a)
            self.assertEqual(failure.exception.feature["object_id"], "1")


    def test_missing_top_requires_a_printable_section(self):
        a = _attach_geometry_meta(roads([(0, 0, 1, 0)]))
        a.layers = [{"z": .2, "h": .2}, {"z": .4, "h": .2}]
        tip = box_triangles(1, .1, .35)
        with patch("opt3mf.geometry.iter_placement_triangles", return_value=[("1", [tip])]) as mesh:
            check_geometry(_dummy_project(), 1, a)
            shelf = [tuple((x, y, z + .19) for x, y, z in face) for face in box_triangles(1, 2, .095)]
            mesh.return_value = [("1", [tip, shelf])]
            with self.assertRaisesRegex(ValueError, "no deposited paths"):
                check_geometry(_dummy_project(), 1, a)

    def test_load_path_continuity_necking_and_bending(self):
        cases = [
            {"kind": "tension", "axis": "x", "fixture_planes_mm": [5, 35]},
            {"kind": "bending", "axis": "x", "depth": "y", "fixture_planes_mm": [5, 35]},
        ]
        baseline = section_proxies(roads([(0, y, 40, y) for y in range(4)]), cases[:1])
        for shifted in (False, True):
            broken = [
                (x, y, u, y) for y in range(4)
                for x, u in ((0, 16 + y * 3 * shifted), (18 + y * 3 * shifted, 40))
            ]
            cut = section_proxies(roads(broken), cases[:1])
            self.assertEqual(cut, [0.0])
            self.assertLess(rank(dict(sections=baseline, replay_s=100), dict(sections=cut, replay_s=50))["score"], 1)

        single = section_proxies(roads([(0, 0, 40, 0)]), cases)
        self.assertGreater(single[1], 0)
        wide = section_proxies(roads([(0, 0, 40, 0)], width=1), cases)
        self.assertAlmostEqual(wide[1] / single[1], 4, places=4)
        intact = [(0, y, 40, y) for y in (0, 0.42, 0.84, 1.26)]
        neck = [intact[0]] + [(x, y, u, y) for _, y, _, _ in intact[1:] for x, u in ((0, 17), (19, 40))]
        self.assertAlmostEqual(
            section_proxies(roads(neck), cases)[0] / section_proxies(roads(intact), cases)[0], 0.25, places=2
        )


    def test_one_mm_hole_and_bead_footprint(self):
        outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
        hole = [(4, 4), (5, 4), (5, 5), (4, 5)]
        wall = [(0.3, 0.3, 9.7, 0.3, 0.6)]
        with self.assertRaisesRegex(HoleIntrusion, "hole") as failure:
            section_integrity([outer, hole], wall, 0.4,
                              clearance_roads=[(1, 4.7, 9, 4.7, .4, .2, "Bridge", .2, "2"),
                                               (4.3, 4.1, 4.5, 4.1, .2, .2, "Inner wall", .1, "3")])
        self.assertEqual(failure.exception.feature["road_object_ids"], ["2"])
        split = [(1, 4.5, 4.3, 4.5, 0.6), (4.3, 4.5, 4.7, 4.5, 0.6), (4.7, 4.5, 9, 4.5, 0.6)]
        with self.assertRaisesRegex(ValueError, "hole"):
            section_integrity([outer, hole], wall + split, 0.4)
        diagnostics = {}
        section_integrity([outer, hole], wall + [(1, 3.98, 9, 3.98, 0.6)], 0.4, diagnostics)
        deviation, = diagnostics["opening_deviations"]
        self.assertGreater(deviation["depth_mm"], 0.1)
        self.assertAlmostEqual(deviation["overlap_area_mm2"], 0.28, delta=0.03)
        self.assertGreater(deviation["probe_clearance_mm"], 0.4)
        # The adjacent bead covers this entire narrow slot with no centerline inside.
        narrow = [(4, 4), (5, 4), (5, 4.15), (4, 4.15)]
        with self.assertRaisesRegex(ValueError, "covers"):
            section_integrity([outer, narrow], wall + [(1, 3.9, 9, 3.9, 0.6)], 0.4)
        self.assertEqual(section_integrity([outer, hole], wall + [(1, 3.70, 9, 3.70, 0.6)], 0.4), 1)


    def test_single_component_sections_union_solids_and_keep_holes(self):
        from opt3mf.geometry_checks import _section_rings
        def walls(ring):
            return [tri for a, b in zip(ring, ring[1:] + ring[:1])
                    for tri in (((*a, 0), (*b, 0), (*b, 1)), ((*a, 0), (*b, 1), (*a, 1))) ]
        outer = [(0, 0), (5, 0), (5, 5), (0, 5)]
        overlap = [(4, 1), (7, 1), (7, 4), (4, 4)]
        hole = [(1, 1), (1, 2), (2, 2), (2, 1)]
        rings = _section_rings([walls(outer) + walls(overlap) + walls(hole)], .5)
        self.assertEqual(len(rings), 2)
        section_integrity(rings, [(4.5, 2, 6.5, 2, .4), (.2, .2, 4.8, .2, .4)], .4)
        with self.assertRaises(HoleIntrusion):
            section_integrity(rings, [(0, 1.5, 3, 1.5, .4)], .4)


    def test_gap_closing_requires_matching_baseline_evidence(self):
        from opt3mf.geometry_checks import _baseline_opening_deviation
        outer = [(0, 0), (10, 0), (10, 10), (0, 10)]
        hole = [(4, 4), (5, 4), (5, 4.06), (4, 4.06)]
        roads = [(1, 3.9, 9, 3.9, .6, .2, "Outer wall", .3)]
        evidence = {}
        def check(allowed, radius=.049, ring=hole):
            section_integrity([outer, ring], roads, .4, z=1,
                opening_transition=lambda exc, z, r, islands, paths:
                    _baseline_opening_deviation(exc, r, islands, radius, allowed, "1", z, evidence))
        with self.assertRaises(HoleIntrusion):
            check(())
        check(None)
        baseline = list(evidence["baseline_opening_deviations"])
        check(baseline)
        with self.assertRaises(HoleIntrusion):
            check([{**baseline[0], "depth_mm": baseline[0]["depth_mm"] / 2}])
        check([{**baseline[0], "z_mm": .99}])
        check(baseline, radius=.1)
        with self.assertRaises(HoleIntrusion):
            check(baseline, ring=[(4, 4), (5, 4), (5, 4.15), (4, 4.15)])
        with self.assertRaises(HoleIntrusion):
            check(None, ring=[(4, 4), (5, 4), (5, 4.15), (4, 4.15)])


    def test_yolo_publishes_verified_printable_output(self):
        if not slicer.find_bambu_studio():
            self.skipTest("requires Bambu Studio")
        source = EXAMPLES / "joint-walls/open-cup.3mf"
        for jobs in ("1", "2"):
            with self.subTest(jobs=jobs), TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "out.3mf"
                with isolated_cache(root, "cache/slices"):
                    self.assertEqual(cli.main(["optimize", str(source), "--yolo", "--budget", "6",
                                               "--jobs", jobs, "-o", str(output)]), 0)
                    package = output.with_suffix(".gcode.3mf")
                    self.assertEqual(cli.main(["verify", str(package)]), 0)
                with ZipFile(package) as archive:
                    self.assertEqual(output.with_suffix(".gcode").read_bytes(), archive.read("Metadata/plate_1.gcode"))
                report = json.loads(output.with_suffix(".provenance.json").read_text())
                self.assertGreater(report["distinct_candidate_evaluations"], 1)
                self.assertLessEqual(report["budget_used"], 6)
