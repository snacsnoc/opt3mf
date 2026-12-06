import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from opt3mf import gcode, quality, sliced_package, slicer


def statistics():
    return {
        "version": 1, "generator": "OrcaSlicer 2.5.3", "units": {"time": "s", "weight": "g"},
        "summary": {
            "time": 100.5, "prepare_time": 20, "filament_changes": 2,
            "filaments": [{"id": 1, "weight": 3}, {"id": 3, "weight": 2}],
            "features": {"Bridge": {"time": 5}, "Internal Bridge": {"time": 7}},
        },
        "objects": [],
    }


class OrcaTests(unittest.TestCase):
    def test_statistics_and_warnings(self):
        stats = statistics()
        warning = slicer._ORCA_SHELL_MAPPING
        native = slicer._orca_result(stats, 2, f"warning: /tmp/input.3mf: {warning}")
        sample, weights = slicer._sample(slicer._plate_entry(native, 2), 2, 1)
        self.assertEqual(sample["total_s"], 100.5)
        self.assertEqual(sample["feature_s"], {"Bridge": 12})
        self.assertEqual(weights, {1: 3, 3: 2})
        self.assertEqual(native["sliced_plates"][0]["warning_message"], warning)
        self.assertEqual(native["sliced_plates"][0]["filament_change_times"], 2)
        with self.assertRaisesRegex(RuntimeError, "invalid filament change count"):
            slicer._orca_result({**stats, "summary": {**stats["summary"], "filament_changes": -1}}, 2)
        diagnostic = "using a cached mesh instead of reloading it"
        logged = slicer._orca_result(stats, 2, f"warning: {diagnostic}")
        self.assertEqual(slicer._plate_entry(logged, 2)["warning_message"], diagnostic)
        with self.assertRaisesRegex(RuntimeError, "using another preset"):
            slicer._orca_result(stats, 2, "warning: /tmp/input.3mf: using another preset")
        stats["summary"]["filaments"][1]["id"] = 1
        with self.assertRaisesRegex(RuntimeError, "duplicate filament"):
            slicer._sample(slicer._orca_result(stats, 2)["sliced_plates"][0], 2, 1)

    def test_orca_clearance_reaches_replay_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate_2.gcode"
            path.write_text("; extruder_clearance_radius = 73\n; CONFIG_BLOCK_END\nG1 X1 F1200\n")
            self.assertEqual(gcode.analyze(path).config["extruder_clearance_max_radius"], "73")

    def test_internal_bridge_is_measured_as_a_bridge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plate_1.gcode"
            path.write_text(
                "; filament_diameter = 1.75\n; CONFIG_BLOCK_END\nG90\nM83\n"
                "; CHANGE_LAYER\n; Z_HEIGHT: 0.2\nG1 Z0.2 F1200\n"
                "; FEATURE: Outer wall\n; LAYER_HEIGHT: 0.2\nG1 X1 E0.04\nG1 X9\nG1 X10 E0.04\n"
                "; CHANGE_LAYER\n; Z_HEIGHT: 0.4\nG1 Z0.4\nG1 X1\n"
                "; FEATURE: Internal Bridge\nG1 X10 E0.35\n"
            )
            analysis = gcode.analyze(path)
        air = quality.measure(analysis)["air"]
        self.assertGreater(air["bridges_mm"], 0)
        solid, anchored_bridge = quality.solid_backing(analysis)
        self.assertEqual(solid, 0)
        self.assertGreater(anchored_bridge, 0)

    def test_orca_cache_never_reads_bambu_slice(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(slicer, "SLICES_DIR", Path(tmp)),
            patch.object(slicer, "cli_path", return_value=Path(__file__)),
            patch.object(slicer, "studio_version", return_value="2.5.3"),
            patch.object(slicer, "orca_identity", return_value=("OrcaSlicer-2.5.3", "exe")),
            patch.object(slicer, "_run_cli") as run,
        ):
            def fresh(data, plate, timeout, **options):
                work = Path(tempfile.mkdtemp(dir=tmp))
                result = slicer._orca_result(statistics(), plate)
                (work / "result.json").write_text(json.dumps(result))
                (work / "plate_2.gcode").write_bytes(b"; native\n")
                return work, result, "", slicer._sample(slicer._plate_entry(result, plate), plate, 1)

            run.side_effect = fresh
            bambu = slicer.slice_bytes(b"project", 2)
            self.assertIsNone(slicer.slice_bytes(b"project", 2, orca=True, cache_only=True))
            orca = slicer.slice_bytes(b"project", 2, orca=True)
            self.assertNotEqual(bambu.folder, orca.folder)
            self.assertTrue(slicer.slice_bytes(b"project", 2, orca=True).cached)
            self.assertEqual(run.call_count, 2)

    def test_native_plate_and_filament_mapping(self):
        member = "Metadata/plate_2.gcode"
        gcode = b"G1 X1 E1\n; filament used [g] = 3.00, 0.00, 2.00\n"
        material = {"grams": 5, "filament_g": {"1": 3, "3": 2}}

        def package():
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as out:
                out.writestr(member, gcode)
                out.writestr(member + ".md5", hashlib.md5(gcode).hexdigest().upper())
                out.writestr("Metadata/plate_2.statistics.json", json.dumps(statistics()))
                out.writestr("Metadata/model_settings.config",
                             f'<config><plate><metadata key="plater_id" value="2"/>'
                             f'<metadata key="gcode_file" value="{member}"/></plate></config>')
                out.writestr("Metadata/slice_info.config",
                             '<config><plate><metadata key="index" value="2"/>'
                             '<metadata key="prediction" value="100"/><metadata key="weight" value="5"/>'
                             '<filament id="1" used_g="3"/><filament id="3" used_g="2"/></plate></config>')
                out.writestr(sliced_package.REL_FILE,
                             f'<Relationships><Relationship Target="/{member}" Type="{sliced_package.GCODE_REL}"/>'
                             '</Relationships>')
            return buf

        with tempfile.TemporaryDirectory() as tmp, patch.object(sliced_package.subprocess, "run") as run:
            path = Path(tmp) / "plate_2.gcode.3mf"
            path.write_bytes(package().getvalue())
            self.assertEqual(sliced_package.verify(path, gcode, 100.5, material=material, orca_plate=2),
                             (gcode, None))
            run.assert_not_called()
        with self.assertRaisesRegex(ValueError, "embedded G-code or MD5"):
            sliced_package._check_contents(package(), 100.5, expected=b"changed", material=material, orca_plate=2)
        with self.assertRaisesRegex(ValueError, "tool mapping differs"):
            sliced_package._check_contents(package(), 100.5, material={**material, "filament_g": {1: 3, 2: 2}},
                                          orca_plate=2)
