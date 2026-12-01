import hashlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from opt3mf import cli, gcode, inner_walls as walls, sliced_package
from opt3mf.gcode import analyze
from opt3mf.project import Project
from opt3mf.slicer import SliceResult

MULTIPLATE = Path(__file__).resolve().parents[1] / "examples/cases/multiplate.3mf"
GCODE = b"""; HEADER_BLOCK_START
; model printing time: 10s; total estimated time: 10s
; filament_max_volumetric_speed = 21
; filament_diameter = 1.75
; machine_max_speed_x = 500
; machine_max_speed_y = 500
; machine_max_speed_e = 30
; machine_max_acceleration_extruding = 2000
; machine_max_jerk_x = 10
; machine_max_jerk_y = 10
; slow_down_for_layer_cooling = 0
; inner_wall_speed = 300
; CONFIG_BLOCK_END
M73 P0 R1
G90
M83
T0
; CHANGE_LAYER
; Z_HEIGHT: 0.2
; FEATURE: Inner wall
G1 X100 E1 F3000
; CHANGE_LAYER
; Z_HEIGHT: 0.4
G1 X90 E1
; FEATURE: Inner wall
G1 X10 E1
G1 X20 E1
G1 X30
G1 X80 E1
G1 E-1
G1 X20 E1
G2 I5 J0 X30 E1
G1 X90 E1
; WIPE_START
G1 X80 E-.1
; WIPE_END
; FEATURE: Outer wall
G1 X70 E1
M73 P100 R0
"""


def _replay_blocks(raw: bytes) -> list:
    blocks = []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "motion.gcode"
        path.write_bytes(raw)
        analyze(path, routing=SimpleNamespace(record=lambda block, *_: blocks.append(block), wait_s=0.0))
    return blocks


class InnerWalls(unittest.TestCase):
    def test_replay_matches_hand_calculated_motion_times(self):
        config = ("; machine_max_speed_x = 100\n; machine_max_speed_y = 100\n"
                  "; machine_max_acceleration_travel = 20\n; CONFIG_BLOCK_END\nG90\n")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "motion.gcode"
            for commands, seconds in (
                ("G1 X1 F600", 2 * math.sqrt(1 / 20)),
                ("G1 X20 F600", 2.5),
                ("G1 X20 F600\nG4 P250\nG1 X40", 5.25),
                ("G2 X10 Y10 I10 J0 F600", math.pi / 2 + 0.5),
            ):
                with self.subTest(commands=commands):
                    path.write_text(config + commands + "\n")
                    self.assertAlmostEqual(analyze(path).total_s, seconds, delta=1e-6)

    def test_junction_and_arc_limits(self):
        header = GCODE.split(b"M73", 1)[0]
        for f1, f2 in ((1800, 300), (300, 1800)):
            with self.subTest(f1=f1, f2=f2):
                first, second = _replay_blocks(header + f"G90\nG1 X20 F{f1}\nG1 Y20 F{f2}\n".encode())
                self.assertEqual(second.max_entry, min(first.cruise, second.cruise))

        for cmd, cruise, accel in (
            (b"M204 P1 T1000\nG2 X10 Y10 I10 J0 F6000\n", 100, 1000),
            (b"M201 E1\nG2 X10 Y10 I10 J0 E10 F6000\n", 15 * math.pi, math.pi / 2),
        ):
            with self.subTest(cmd=cmd):
                (block,) = _replay_blocks(header + b"G90\nM83\n" + cmd)
                self.assertAlmostEqual(block.cruise, cruise)
                self.assertAlmostEqual(block.accel, accel)

        jerk_hdr = GCODE.split(b"; CONFIG_BLOCK_END", 1)[0] + b"; machine_max_jerk_e = 5\n; CONFIG_BLOCK_END\n"
        straight, arc = _replay_blocks(jerk_hdr + b"G90\nM83\nG1 X20 F600\nG2 X30 Y10 I10 J0 E.5 F300\n")
        self.assertGreater(straight.safe, arc.cruise)
        self.assertEqual(arc.safe, arc.cruise)


    def test_compiled_motion_matches_source(self):
        if Path(gcode.__file__).suffix == ".py":
            self.skipTest("compiled motion replay unavailable")
        spec = importlib.util.spec_from_file_location("opt3mf._reference_gcode",
                                                      Path(gcode.__file__).with_name("gcode.py"))
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        raw = GCODE.replace(b"G1 X20 E1", b"M203 X20 Y15 E5\nM204 P15 T17\nG1 X20 E1")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "motion.gcode"
            path.write_bytes(raw)

            def replay(module):
                wall, paths = module.WallTrace(), []
                res = module.analyze(path, wall_trace=wall, path_trace=paths, track_deposition=True, measure_roads=True)
                return vars(res), vars(wall), paths

            self.assertEqual(replay(reference), replay(gcode))


    def test_walls_run_trials_quality_and_revisits(self):
        quality = {"air": {"area_mm2": 0, "bridges_mm": 0}}
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            path = work / "source.gcode"
            path.write_bytes(GCODE)

            record = {}
            ratings = [{"index": n, "worst": n, "floor_terms": {"walls": n}} for n in (98, 90)]
            with patch.object(walls, "measure", return_value=quality), \
                 patch.object(walls, "score", side_effect=ratings):
                final, _, trial, edits, _ = walls.run(SimpleNamespace(gcode_path=path), work, 60, [],
                                                      quality, "strong", {}, False, record)
            self.assertEqual(trial["increase_pct"], 10)
            self.assertEqual(record["trials"][2]["duplicate_of_pct"], 25)
            self.assertIn("below strong floor", record["trials"][1]["reason"])
            walls.verify_moves(GCODE.splitlines(), final, edits)

            record = {}
            selected_replay = []
            final, _, selected, edits, finish_revisits = walls.run(
                SimpleNamespace(gcode_path=path), work, 300, [], {}, "yolo", {}, False, record,
                selected_replay=selected_replay)
            self.assertTrue(edits and b"M73 P0 R1" not in final)
            for row in record["trials"]:
                if "saved_s" in row:
                    self.assertIn("bridges_mm", row["quality"]["air"])
                    self.assertIn("solid_coverage", row["quality"]["top"])
                    self.assertIn("thin_solid_mm", row["quality"]["bottom"])
            check_path = work / "final.gcode"
            check_path.write_bytes(final)
            checked = analyze(check_path)
            self.assertEqual(selected["quality"], walls.measure(checked, shell_depth_mm=0))
            self.assertEqual(selected_replay[0].total_s, checked.total_s)
            self.assertEqual(walls.deposition_digest(selected_replay[0]), walls.deposition_digest(checked))
            self.assertNotIn("short_revisits", selected)
            finish_revisits()
            self.assertIn("short_revisits", selected)


    def test_verify_published_package_uses_companion_and_checks_gcode(self):
        project = Project(MULTIPLATE)
        verified = SliceResult(2, project.sha256, "test", 0, 100, 100, 3.0)
        source = SimpleNamespace(config={"printer_model": "test", "nozzle_diameter": "0.4",
                                         "nozzle_volume_type": "standard"}, header={"filament_mm_each": []})
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "out.inner-walls.gcode.3mf"
            sidecar = Path(tmp) / "out.provenance.json"
            with patch.object(sliced_package, "find_bambu_profiles", return_value=Path(tmp)), \
                 patch.object(sliced_package, "flatten_preset", return_value={"model_id": "test"}):
                sliced_package.write(package, project, verified, source, GCODE, 100)
            record = {"plate": 2, "output_sha256": project.sha256, "inner_walls": {
                "status": "accepted", "package": package.name, "package_plate": 1, "plate": 2,
                "project_sha256": project.sha256, "package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                "selected_pct": 40, "trials": [{"increase_pct": 40, "time_s": 100}],
                "final_gcode_sha256": hashlib.sha256(GCODE).hexdigest(),
            }}
            args = ["verify", str(package)]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(args), 2)
                sidecar.write_text(json.dumps(record))
                self.assertEqual(cli.main(args + ["--plate", "1"]), 0)
                record["inner_walls"]["final_gcode_sha256"] = "0" * 64
                sidecar.write_text(json.dumps(record))
                self.assertEqual(cli.main(args), 2)
