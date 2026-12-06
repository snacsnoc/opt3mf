"""Verify editable projects, sliced packages, and raw G-code."""

from __future__ import annotations

import argparse
import hashlib
import json

from . import export, slicer
from .project import A1_MINI_DEFAULTS, Project


def cmd_verify(args: argparse.Namespace) -> int:
    sidecar = export.output_provenance(args.project)
    fresh_only = getattr(args, "fresh_only", False)
    if args.project.suffix.lower() == ".gcode":
        if fresh_only:
            raise ValueError("--fresh-only requires an editable 3MF")
        record = json.loads(sidecar.read_text())
        if (not isinstance(record, dict) or record.get("output_format") != "gcode"
                or type(record.get("plate")) is not int):
            raise ValueError("invalid raw G-code provenance")
        if args.plate is not None and args.plate != record["plate"]:
            raise ValueError(f"G-code provenance is for plate {record['plate']}")
        with args.project.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record.get("output_sha256"):
                raise ValueError("G-code SHA-256 differs from provenance")
        print(f"Verified G-code checksum for {args.project} (source plate {record['plate']}).")
        return 0
    project = Project(args.project)
    if args.project.name.endswith(".gcode.3mf"):
        if fresh_only:
            raise ValueError("--fresh-only requires an editable 3MF")
        from . import sliced_package

        _, provenance = sliced_package.published_provenance(args.project)
        seconds, record = sliced_package.verify_published(project, provenance, args.plate)
        material = "filament verified" if "filament_g" in record else "filament measurements unavailable"
        print(f"Verified sliced package {args.project} plate {record['package_plate']} (source plate {record['plate']}, {seconds:.1f}s, {material}).")
        return 0
    input_sha = project.sha256
    if project.kind == "geometry_3mf":
        project = Project(args.project, data=project.bootstrap_3mf(**A1_MINI_DEFAULTS))
    if project.kind != "bambu_3mf":
        raise ValueError("verify requires a 3MF project")
    plates = [p["plate"] for p in project.info()["plates"] if p["objects"]]
    if not plates:
        raise ValueError("project has no populated plates")
    record = None
    if not fresh_only and sidecar.is_file():
        record = json.loads(sidecar.read_text())
        if not isinstance(record, dict):
            raise ValueError("invalid project provenance")
        output_sha = record.get("output_sha256")
        if output_sha is None:
            raise ValueError("project provenance is missing its SHA-256")
        if output_sha != input_sha:
            raise ValueError("project SHA-256 differs from provenance")
        if type(record.get("plate")) is not int:
            raise ValueError("invalid plate in provenance")
        if record["plate"] not in plates:
            raise ValueError(f"provenance plate {record['plate']} is missing from the project")

    if args.plate is not None:
        if args.plate not in plates:
            raise ValueError(f"populated plate {args.plate} not found")
        plates = [args.plate]
    orca = slicer.sliced_by_orca(record or {})
    for plate in plates:
        result = slicer.slice_bytes(project.data, plate, use_cache=False, orca=orca)
        if record and plate == record["plate"]:
            slicer.check_fresh_slice(result, record)
        elif issues := slicer.slice_issues(result, ""):
            raise RuntimeError(f"verification failed on plate {plate}: " + ", ".join(issues))
        print(f"  Plate {plate}: {result.total_s:.1f}s, {result.grams:.2f}g")
        if result.warning:
            print(f"    Slicer warning: {result.warning}")
    suffix = f" plate {args.plate}" if args.plate is not None else ""
    if record and record["plate"] in plates:
        print(f"Verified {args.project}{suffix}.")
    else:
        print(f"Fresh-slice check passed for {args.project}{suffix}.")
    return 0
