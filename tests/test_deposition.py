import tempfile
import unittest
from pathlib import Path

from opt3mf import deposition, quality
from opt3mf.gcode import analyze, deposition_digest
from tests.placement_fixture import box_triangles

GCODE = b"""; nozzle_diameter = 0.4
; filament_diameter = 1.75
; filament_max_volumetric_speed = 21
; machine_max_speed_x = 500
; machine_max_speed_y = 500
; machine_max_speed_z = 30
; machine_max_speed_e = 30
; printable_area = 0x0,20x0,20x20,0x20
; CONFIG_BLOCK_END
G90
M83
T0
M104 S215
M106 P1 S160
; CHANGE_LAYER
; Z_HEIGHT: 0.2
; LAYER_HEIGHT: 0.2
G1 X2 Y2 Z0.2 F1000
; CHANGE_LAYER
; Z_HEIGHT: 0.4
; FEATURE: Sparse infill
; LINE_WIDTH: 0.42
G1 X3 Y3 Z0.4 F3000
G1 X12 Y3 E.30
G1 X12 Y12 E.30
G1 E-.6 F1800
G2 X10 Y12 I-1 J0 F1000
G1 E.6 F1600
"""
ENV = dict(
    speed=500,
    axis_speeds=[500, 500],
    axis_speed_z=30,
    build_height=180,
    feed_ceiling_mm3_s=70,
    machine_bed={},
    temp_high=240,
    temp_low=190,
)


class DepositionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "plate_1.gcode"
        self.mesh = box_triangles(18, 18, 2)

    def test_bridge_start_overlaps_wall_below(self):
        header = GCODE.split(b"; CHANGE_LAYER")[0]
        for x, wall_e, bridge_e, unsupported in ((5.3, .2, .2, 0), (5.6, .2, .2, 1),
                                                  (5.35, .2, .08, 1), (5.35, .08, .2, 1)):
            self.path.write_bytes(header + f"""; CHANGE_LAYER
; Z_HEIGHT: 0.2
; LAYER_HEIGHT: 0.2
; FEATURE: Inner wall
; LINE_WIDTH: 0.4
G1 X5 Y2 Z0.2 F1200
G1 X5 Y8 E{wall_e}
; CHANGE_LAYER
; Z_HEIGHT: 0.4
; FEATURE: Bridge
; LINE_WIDTH: 0.4
G1 X{x} Y5 Z0.4
G1 X12 Y5 E{bridge_e}
""".encode())
            anchors = quality.measure(analyze(self.path))["air"]["bridge_anchors"]
            self.assertEqual(anchors["neither_end"]["paths"], unsupported)
            self.assertEqual(anchors["unsupported_end"]["paths"], 1 - unsupported)

    def prepare(self, raw=GCODE):
        self.path.write_bytes(raw)
        trace = []
        a = analyze(self.path, path_trace=trace, track_deposition=True)
        space = deposition.PrintSpace(self.mesh, (0, 0), a, trace, ENV)
        g = next(deposition.runs(trace, raw.splitlines(keepends=True)))
        plan = deposition.Variant(
            "test",
            (
                deposition.Region(
                    g,
                    (
                        deposition.Stroke((11.0, 4.0, 0.4), 0.3, 32, 0.2),
                        deposition.Stroke((12.0, 12.0, 0.4), 0.3, 32, 0.2),
                    ),
                    fan=128,
                    temperature=219,
                ),
            ),
            {},
        )
        return a, space, g, plan


    def test_xy_redistribution_round_trip_travel_arc_retract_fan_and_temperature(self):
        a, space, g, plan = self.prepare()
        data, report = deposition.apply(GCODE, plan, space)
        self.path.write_bytes(data)
        trace = []
        after = analyze(self.path, path_trace=trace)
        deposition.verify_replay(space.trace, trace, report["line_ranges"])
        self.assertNotEqual(deposition_digest(a), deposition_digest(after))
        self.assertAlmostEqual(sum(a.volume), sum(after.volume))
        arc = next(m for m in trace if m.command == "G2")
        self.assertEqual(
            (arc.center, arc.temperature, arc.fan), ((11.0, 12.0), 215.0, 160.0)
        )
        line = next(i for i, m in enumerate(trace) if m.end[3] < m.start[3])
        trace[line] = trace[line]._replace(feed=60.0)
        with self.assertRaisesRegex(ValueError, "protected motion"):
            deposition.verify_replay(space.trace, trace, report["line_ranges"])


    def test_future_descent_and_hole_through_bead_are_rejected(self):
        raw = GCODE + b"G1 Z.30\n"
        _, space, g, plan = self.prepare(raw)
        with self.assertRaisesRegex(ValueError, "later native move"):
            deposition.apply(raw, plan, space)
        # Internal void starts between layer surfaces. Neither the top plane
        # nor the road endpoints intersect its side walls.
        void = [
            tuple((x + 6, y + 4.19, z + 0.23) for x, y, z in tri)
            for tri in box_triangles(1, 1, 0.03)
        ]
        self.mesh += void
        _, space, _, _ = self.prepare()
        with self.assertRaisesRegex(ValueError, "surface or required void"):
            space.footprint((3, 4, 0.4), (12, 4, 0.4), 0.21, 0.2, 0.4)
