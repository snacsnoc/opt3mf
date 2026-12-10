#!/usr/bin/env python3
"""Measure stock slices or compare them with verified optimizer exports."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from opt3mf.cli import main as opt3mf
from opt3mf.project import Project, A1_MINI_DEFAULTS
from opt3mf.geometry import extract_triangles
from opt3mf.slicer import slice_bytes, studio_version
from opt3mf.search import GOAL_PRESETS

CASES_DIR = Path(__file__).parent / "cases"


def run_optimized(cases: list[Path], work: Path, budget: int, goal: str = "fast") -> list[str]:
    lines = [
        "# Optimization Benchmark",
        "",
        f"Bambu Studio {studio_version()} · {goal} goal · budget {budget} including cached evaluations",
        "",
        ("Time is G-code replay and material is the slicer estimate. Each published plate was verified."
         if goal == "yolo" else "Time is G-code replay and material is the slicer estimate. Each winner was freshly verified."),
        "",
        "| Case | Plate | Baseline s / g | Winner s / g | Time saved | Fresh slices |",
        "|------|-------|----------------|--------------|------------|--------------|",
    ]
    for source in cases:
        original = Project(source)
        plates = [p for p in original.info()["plates"] if p["objects"]]
        for plate in plates:
            index = plate["plate"]
            out = work / f"{source.stem}-p{index}.3mf"
            args = ["optimize", str(source), "-o", str(out), "--plate", str(index),
                    "--budget", str(budget)]
            args.extend(["--yolo"] if goal == "yolo" else ["--goal", goal])
            if opt3mf(args) or opt3mf(["verify", str(out)]):
                raise RuntimeError(f"{source.name} plate {index} failed optimization or verification")
            record = json.loads(out.with_suffix(".provenance.json").read_text())
            if record["budget_used"] > budget:
                raise RuntimeError(f"{source.name} plate {index} exceeded its optimization budget")
            optimized = Project(out)
            before, after = ({o["id"] for o in p.info()["objects"] if o.get("has_modifiers")}
                             for p in (original, optimized))
            if lost := before - after:
                raise RuntimeError(f"{source.name} lost modifiers on objects: {sorted(lost)}")
            for other in plates:
                if other["plate"] == index:
                    continue
                other_index = other["plate"]
                if any(original.settings_snapshot(oid) != optimized.settings_snapshot(oid)
                       for oid in other["objects"]):
                    raise RuntimeError(f"{source.name} changed settings on untouched plate {other_index}")
                before = slice_bytes(original.data, other_index, repeats=2)
                after = slice_bytes(optimized.data, other_index, use_cache=False)
                if (abs(before.total_s - after.total_s) > before.tolerance_s
                        or abs(before.grams - after.grams) > 0.01
                        or before.warning != after.warning):
                    raise RuntimeError(f"{source.name} changed slice results on untouched plate {other_index}")
            if original.has_paint:
                with zipfile.ZipFile(source) as before_zip, zipfile.ZipFile(out) as after_zip:
                    if any(before_zip.read(name) != after_zip.read(name)
                           for name in before_zip.namelist() if name.endswith(".model")):
                        raise RuntimeError(f"{source.name} changed painted mesh payloads")
            if goal == "yolo":
                package = out.with_suffix(".gcode.3mf")
                if opt3mf(["verify", str(package)]):
                    raise RuntimeError(f"printable plate failed verification: {package}")
                base, selected = record["original"], record["selected"]
                saving = 100 * (1 - selected["replay_s"] / base["replay_s"])
                lines.append(f"| {source.stem} | {index} | {base['replay_s']:.1f} / {base['grams']:.3f} "
                             f"| {selected['replay_s']:.1f} / {selected['grams']:.3f} | {saving:.1f}% "
                             f"| {record['budget_used']} |")
                continue
            base, selected = record["original"], record["selected"]
            saving = 100 * (1 - selected["replay_s"] / base["replay_s"])
            lines.append(
                f"| {source.stem} | {index} | {base['replay_s']:.1f} / {base['grams']:.3f} "
                f"| {selected['replay_s']:.1f} / {selected['grams']:.3f} | {saving:.1f}% "
                f"| {record['budget_used']} |"
            )
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description="Slice the baseline corpus or benchmark verified winners.")
    parser.add_argument("--only", help="run cases whose names contain this text")
    parser.add_argument("--optimize", action="store_true", help="compare baseline and verified winners")
    parser.add_argument("--yolo", action="store_true", help="benchmark exact YOLO print packages using replay time")
    parser.add_argument("--budget", type=int, default=8, help="candidate and verification budget per optimization")
    parser.add_argument("--goal", choices=sorted(GOAL_PRESETS), default="fast")
    parser.add_argument("--report", type=Path, help="output Markdown path")
    args = parser.parse_args()
    cases = sorted(path for path in CASES_DIR.glob("*.3mf") if not args.only or args.only in path.stem)
    if not cases:
        parser.error("no matching cases")
    if args.optimize or args.yolo:
        try:
            with tempfile.TemporaryDirectory(prefix="opt3mf-bench-") as tmp:
                report = "\n".join(run_optimized(cases, Path(tmp), args.budget, "yolo" if args.yolo else args.goal))
        except (OSError, RuntimeError, ValueError) as exc:
            sys.exit(f"benchmark: {exc}")
        if args.report:
            args.report.write_text(report)
        print(report)
        return

    rows = []
    for path in cases:
        name = path.stem
        try:
            project = Project(path)
            data = project.bootstrap_3mf(**A1_MINI_DEFAULTS) if project.kind == "geometry_3mf" else project.data
            tri_map = extract_triangles(io.BytesIO(data))
            tri_count = sum(len(v) for v in tri_map.values())
            plate_count = max(1, len(project.info().get("plates") or []))
        except Exception as exc:
            rows.append({
                "name": name, "plate": 1, "triangles": "-", "slice_s": "-",
                "grams": "-", "cached": "", "bbox": "-", "status": f"FAILED: {exc}",
            })
            continue

        for plate_no in range(1, plate_count + 1):
            row = {"name": name, "plate": plate_no, "triangles": tri_count, "status": "OK"}
            try:
                r = slice_bytes(data, plate_no, repeats=2)
                row["slice_s"] = round(r.total_s, 2)
                row["grams"] = round(r.grams, 2)
                row["cached"] = r.cached
                bbox = r.objects[0]["bbox"] if r.objects and "bbox" in r.objects[0] else None
                row["bbox"] = (
                    f"{bbox['width']:.0f}x{bbox['depth']:.0f}x{bbox['height']:.0f}" if bbox else "-"
                )
            except Exception as exc:
                row["status"] = f"FAILED: {exc}"
                row["slice_s"] = "-"
                row["grams"] = "-"
                row["cached"] = ""
                row["bbox"] = "-"
            rows.append(row)

    studio = studio_version()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ok_count = sum(1 for r in rows if r["status"] == "OK")
    total = len(rows)

    lines = [
        "# Benchmark Baseline",
        "",
        f"Generated: {now}",
        f"Slicer: Bambu Studio {studio}",
        "",
        "> Time and filament are Bambu Studio estimates for the listed version.",
        "> Run `python3 examples/generate.py && python3 examples/run.py` to regenerate.",
        "",
        "| Part | Plate | Triangles | Bbox (mm) | Slice (s) | Filament (g) | Cached | Status |",
        "|------|-------|-----------|-----------|-----------|--------------|--------|--------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['plate']} | {r['triangles']} | {r['bbox']} | {r['slice_s']} "
            f"| {r['grams']} | {'Yes' if r['cached'] else 'No'} | {r['status']} |"
        )
    lines.append("")
    lines.append(f"{ok_count}/{total} sliced successfully.")
    lines.append("")

    if args.report:
        args.report.write_text("\n".join(lines))

    print("\n".join(lines))

    if ok_count < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
