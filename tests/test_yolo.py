import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from opt3mf import gcode, search, yolo
from opt3mf.geometry_checks import bed_limits


class YoloTests(unittest.TestCase):
    def test_scoped_wall_speed_reads_native_values_and_yolo_can_vary_overrides(self):
        for value in ("100", ["100"], 100):
            with self.subTest(value=value):
                project = SimpleNamespace(
                    has_key=lambda name: name == "outer_wall_speed",
                    settings_snapshot=lambda oid: {"outer_wall_speed": value},
                    object_overrides=lambda oid: {"outer_wall_speed": "100"},
                )
                args = (project, {"2"}, {"2": {"Outer wall": 100}}, 250, 1)
                self.assertEqual(list(search.scoped_wall_speeds(*args)), [])
                self.assertIn("200", [speed for _, _, speed, _ in search.scoped_wall_speeds(
                    *args, allow_overrides=True)])

    def test_measured_cooling_and_motion_gains_combine(self):
        stock = {"sha256": "stock", "recipe": {}, "score": 1, "replay_s": 100, "tolerance_s": 1}
        parents = [
            {"sha256": key, "recipe": {"settings": {key: value}}, "score": score, "replay_s": seconds, "tolerance_s": 1}
            for key, value, score, seconds in (
                ("slow_down_layer_time", "2", 1.1, 80),
                ("slow_down_layer_time", "3", 1.095, 82),
                ("outer_wall_speed", "200", 1.09, 83),
                ("outer_wall_speed", "250", 1.08, 85),
                ("outer_wall_acceleration", "6000", 1.02, 95),
            )
        ]
        scoped = {"object_settings": {"12": {"inner_wall_speed": "300"}}}
        parents.insert(1, {"sha256": "scoped", "recipe": scoped, "score": 1.09, "replay_s": 83, "tolerance_s": 1})
        recipe = yolo.measured_gain_pair(parents, stock, set(), incumbent=parents[0])
        self.assertEqual(recipe, {**scoped, "settings": {"outer_wall_speed": "200",
                                                         "outer_wall_acceleration": "6000",
                                                         "slow_down_layer_time": "2"}})
        winner = {"sha256": "combined", "recipe": recipe, "score": 1.15, "replay_s": 70, "tolerance_s": 1}
        tried = {yolo.key(row["recipe"]) for row in [winner, *parents]}
        alternative = yolo.measured_gain_pair([winner, *parents], stock, tried, incumbent=winner)
        self.assertIsNotNone(alternative)
        self.assertNotIn(yolo.key(alternative), tried)

    def test_flow_checks_keep_their_reference(self):
        row = {"configured_flow": 22, "peak_commanded_flow": 29.7}
        env = {"nominal_flow": 22}
        self.assertIsNotNone(yolo._unsupported_flow(row, env, {}))
        self.assertIsNotNone(yolo._unsupported_flow(row, {**env, "nominal_flow": 0}, {}))
        stock = {**row, "peak_replay_flow_by_tool": {"0": 21}}
        candidate = {"peak_commanded_flow": 27, "peak_replay_flow_by_tool": {"0": 25}}
        self.assertIsNotNone(yolo._unsupported_flow(candidate, env, stock))
        multi = {**env, "multi_filament": True, "filament_max_volumetric_speed": [22, 12]}
        stock = {"peak_replay_flow_by_tool": {"0": 22, "1": 12}}
        self.assertIn("tool 1", yolo._unsupported_flow({"peak_commanded_flow_by_tool": {"1": 20}}, multi, stock))

    def test_publication_rank_uses_replay_not_slicer_time(self):
        control = {"sections": [1.0], "time_s": 1000, "replay_s": 1000, "grams": 10, "tolerance_s": 10}
        slicer_fast = {**control, "time_s": 800, "replay_s": 1000}
        replay_fast = {**control, "time_s": 1000, "replay_s": 800}
        self.assertGreater(yolo.objective_rank(control, slicer_fast, "yolo")["score"],
                           yolo.objective_rank(control, replay_fast, "yolo")["score"])
        self.assertGreater(yolo._publication_rank(control, replay_fast, "yolo")["score"],
                           yolo._publication_rank(control, slicer_fast, "yolo")["score"])

    def test_goal_floor_rejects_placement_regressions(self):
        quality = {"v": 18, "walls": {"area_mm2": 10, "seams_per_100mm": 5}}
        control = {"sections": [1.0], "quality": quality, "weakest_capacity_ratio": 1.0, "grams": 10}
        rejected = {**control, "piece_quality_rejections": ["placement 2: measured bottom shell below 0.4 mm"]}
        self.assertIn("placement 2", yolo._goal_floor_issue(control, rejected, "balanced"))
        unknown = {**control, "piece_capacity_rejection": "unknown capacity for placements 2"}
        self.assertEqual(yolo._goal_floor_issue(control, unknown, "balanced"),
                         "unknown capacity for placements 2")
        weak_piece = {**control, "piece_quality_worst": 90}
        self.assertIn("placement quality 90", yolo._goal_floor_issue(control, weak_piece, "balanced"))
        clean = {**control, "piece_quality_worst": 99, "weakest_capacity_ratio": 0.99}
        self.assertIsNone(yolo._goal_floor_issue(control, clean, "balanced"))
        self.assertIsNone(yolo._goal_floor_issue(control, {**clean, "grams": 10.00000095}, "fast"))
        self.assertEqual(yolo._goal_floor_issue(control, {**clean, "grams": 10.01}, "fast"),
                         "filament increased beyond stock")

    def test_stock_motion_fallback_compares_on_replay_time(self):
        quality = {"air": {"bridge_anchors": {"unsupported_start": {"paths": 0}, "neither_end": {"paths": 0}}}}
        control = {"recipe": {}, "sections": [1.0], "time_s": 1000, "replay_s": 1000, "grams": 10,
                   "tolerance_s": 10, "quality": quality, "score": 1.0, "sha256": "stock"}
        incumbent = {**control, "sha256": "incumbent", "time_s": 900, "replay_s": 900, "score": 1.054}
        motion = {"settings": {"inner_wall_speed": "350"}}
        slicer_fast = {**control, "sha256": "a", "score": 1.20, "time_s": 700, "replay_s": 950,
                       "geometry_feasible": True, "recipe": motion}
        replay_fast = {**control, "sha256": "b", "score": 1.10, "time_s": 900, "replay_s": 800,
                       "geometry_feasible": True, "recipe": motion}
        pick = yolo._stock_motion_fallback([slicer_fast, replay_fast], control, incumbent)
        self.assertEqual(pick["sha256"], "b")

    def test_flow_extrapolation_with_hard_machine_bounds(self):
        cfg = dict(
            printer_model="Bambu Lab A1 mini",
            filament_max_volumetric_speed=21,
            machine_max_speed_e=30,
            filament_diameter=1.75,
            nozzle_temperature_range_high=350,
            nozzle_temperature_range_low=190,
            nozzle_temperature=220,
            nozzle_diameter=0.4,
            inner_wall_speed="160",
            inner_wall_line_width="0.48",
            layer_height="0.16",
            machine_max_speed_x=500,
            machine_max_speed_y=500,
            machine_max_acceleration_x=20000,
            machine_max_acceleration_y=20000,
            machine_max_acceleration_extruding=20000,
        )
        installed = dict(cfg)
        cfg["machine_max_acceleration_x"] = cfg["machine_max_acceleration_y"] = 6000
        env = gcode.envelope(cfg, installed)
        self.assertGreater(env["experimental_flow"], 21)
        self.assertLessEqual(env["experimental_flow"], env["feed_ceiling_mm3_s"])
        self.assertEqual(env["temp_high"], 300)
        self.assertEqual(env["acceleration"], 10000)
        trials = [
            r.get("settings", {})
            for _, r in yolo.seeds({"config": cfg}, env, [], True)
        ]
        self.assertIn({"wall_loops": "2", "inner_wall_line_width": "0.7"}, trials)
        self.assertTrue(
            any(r.get("machine_max_acceleration_x") == "10000" for r in trials)
        )
        self.assertTrue(any(r.get("wall_loops") == "1" for r in trials))
        self.assertTrue(any(r.get("top_shell_layers") == "1" for r in trials))
        self.assertTrue(any(r.get("enable_support") == "0" for r in trials))
        self.assertTrue(any(r.get("brim_width") == "0" for r in trials))
        self.assertIn({"inner_wall_speed": "350"}, trials)
        self.assertIn({"inner_wall_speed": "179"}, trials)

        with self.assertRaisesRegex(ValueError, "physical motion"):
            gcode.envelope(cfg, {})


    def test_collision_midsegment_rejected_even_with_both_ends_on_bed(self):
        a = SimpleNamespace(
            config={"printable_area": "0x0,20x0,20x20,0x20"},
            features=["Inner wall"],
            feat=[0],
            x0=[1],
            x1=[19],
            y0=[10],
            y1=[10],
            width=[0.4], height=[0.2], volume=[1.44], path_length_xy=[18], layer=[0],
        )
        bed_limits(a)
        with self.assertRaisesRegex(ValueError, "collides"):
            bed_limits(
                a,
                {
                    "printable_area": a.config["printable_area"],
                    "bed_exclude_area": ["8x8", "12x8", "12x12", "8x12"],
                },
            )


    def test_machine_temperature_and_print_acceleration_are_hard_limits(self):
        limits = {"acceleration": 10000, "hardware_temp_high": 300}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "plate.gcode"
            for command in ("M104 S301", "M109 R320", "M204 P12000", "M104\tS301", "M204\tP12000"):
                path.write_text(";CHANGE_LAYER\n" + command + "\n")
                with (
                    self.subTest(command=command),
                    self.assertRaisesRegex(ValueError, "machine envelope"),
                ):
                    gcode.validate_commands(path, limits)
            path.write_text("; CHANGE_LAYER\nM109 S230\nM204 S10000\n;MACHINE_END_GCODE_START\nM204 S12000\n")
            gcode.validate_commands(path, limits)
