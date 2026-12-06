"""Regressions for the saved file, target plate, and printability gates."""

import gzip
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from opt3mf import cli, export, slicer
from opt3mf import optimize as ordinary_optimize

ROOT = Path(__file__).resolve().parents[1]
MULTIPLATE = ROOT / "examples/cases/multiplate.3mf"


def result(plate=2, data=b"", **kw):
    return replace(slicer.SliceResult(plate, hashlib.sha256(data).hexdigest(),
                   "test-version", 0, 42.0, 40.0, 3.0, runs=1), **kw)


def fake_baseline(*, quality=None, diagnostics=None, settings_ids=(), bbox=None, **kw):
    def _load(project, plate, budget, **_):
        settings = {oid: project.settings_snapshot(oid) for oid in settings_ids}
        return result(plate, project.data, **kw), {"diagnostics": diagnostics or {}, "quality": quality or {}}, settings, bbox or {}
    return _load


class ReleaseGates(unittest.TestCase):
    def test_balanced_publishes_a_verifiable_editable_project(self):
        if not slicer.find_bambu_studio():
            self.skipTest("requires Bambu Studio")
        source = ROOT / "examples/cases/l_bracket.3mf"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "balanced.3mf"
            with patch.object(slicer, "SLICES_DIR", Path(tmp) / "slices"):
                self.assertEqual(cli.main(["optimize", str(source), "--goal", "balanced",
                                           "--budget", "5", "-o", str(output)]), 0)
                self.assertEqual(cli.main(["verify", str(output)]), 0)
            record = json.loads(output.with_suffix(".provenance.json").read_text())
            self.assertLessEqual(record["budget_used"], 5)

    def test_provenance_rename_failure_rolls_back_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "stage"
            stage.mkdir()
            project = root / "output.3mf"
            provenance = root / "output.provenance.json"
            staged = [(stage / dest.name, dest) for dest in (project, provenance)]
            for source, dest in staged:
                source.write_bytes(b"new")
                dest.write_bytes(b"old")
            replace_path = Path.replace

            def fail_provenance(source, dest):
                if dest == provenance:
                    self.assertEqual(project.read_bytes(), b"new")
                    raise OSError("forced provenance rename failure")
                return replace_path(source, dest)

            with patch.object(Path, "replace", fail_provenance):
                with self.assertRaisesRegex(OSError, "forced provenance rename failure"):
                    export.publish_files(staged)
            self.assertEqual(project.read_bytes(), b"old")
            self.assertEqual(provenance.read_bytes(), b"old")


    @contextmanager
    def _slice_cache_fixture(self, folder):
        entry = {"id": 1, "total_predication": 42, "filaments": [{"id": 1, "total_used_g": 3}]}
        raw = {"sliced_plates": [entry]}
        toolpaths = {b"same": b"G1 X10\n", b"other": b"G1 X20\n"}

        def run(data, plate, timeout, *, orca=False, package=False):
            work = Path(tempfile.mkdtemp(dir=folder))
            (work / "result.json").write_text(json.dumps(raw))
            (work / "plate_1.gcode").write_bytes(toolpaths[data])
            return work, raw, "", slicer._sample(entry, plate, 1.0)

        with (patch.object(slicer, "SLICES_DIR", folder / "cache"),
              patch.object(slicer, "studio_version", return_value="test-version"),
              patch.object(slicer, "cli_path", return_value=Path(__file__)),
              patch.object(slicer, "_run_cli", side_effect=run)):
            yield entry, toolpaths


    def test_slice_cache_rejects_gcode_from_another_project(self):
        with tempfile.TemporaryDirectory() as tmp, self._slice_cache_fixture(Path(tmp)) as (_, toolpaths):
            cached = slicer.slice_bytes(b"same", 1)
            cached.gcode_path.write_bytes(gzip.compress(toolpaths[b"other"]))
            rebuilt = slicer.slice_bytes(b"same", 1)
            self.assertEqual(rebuilt.runs, 1)
            self.assertEqual(gzip.decompress(rebuilt.gcode_path.read_bytes()), toolpaths[b"same"])
            self.assertEqual(slicer.slice_bytes(b"same", 1).runs, 0)

    def test_fresh_slice_allows_estimate_drift_but_checks_filament_ids(self):
        fresh = result(total_s=120, grams=3.07, filament_g={1: 3.07})
        record = {"time_s": 100, "grams": 3, "filament_g": {"1": 3}}
        slicer.check_fresh_slice(fresh, record)
        with self.assertRaisesRegex(RuntimeError, "filament IDs differ"):
            slicer.check_fresh_slice(fresh, {**record, "filament_g": {"2": 3}})

    def test_fresh_export_rejects_bridge_regression_with_matching_totals(self):
        baseline_air = {"bridges_mm": 4, "longest_bridge_mm": 2, "area_mm2": 0}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output.3mf"

            def fresh(path, plate, *, use_cache, gcode_dir, orca=False):
                self.assertFalse(use_cache)
                (gcode_dir / f"plate_{plate}.gcode").write_text("M83\n")
                return result(plate, path.read_bytes(), folder=gcode_dir, gcode_compressed=False)

            output = io.StringIO()
            with redirect_stdout(output), \
                 patch.object(ordinary_optimize, "_load_baseline", side_effect=fake_baseline(quality={"air": baseline_air})), \
                 patch.object(ordinary_optimize, "_check_candidate_mesh"), \
                 patch("opt3mf.slicer.slice_file", side_effect=fresh), \
                 patch("opt3mf.quality.cached_quality", return_value={"air": {**baseline_air, "bridges_mm": 30}}):
                code = cli.main(["optimize", str(MULTIPLATE), "-o", str(out), "--plate", "2", "--budget", "2"])
            self.assertIn("exposed bridges increased from 4.0 to 30.0", output.getvalue())
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
