"""Record physical print results and report calibration."""

import argparse
import json
import math
from datetime import datetime

from . import calibration, export
from .project import Project
from .search import A1_MINI_CATALOG


def _print_calibration_summary(summary: dict) -> None:
    print(f"Calibration summary ({summary['samples']} logged print(s))\n  ok={summary['ok']} partial={summary['partial']} failed={summary['failed']}")
    for label, key in (("time", "time_scale"), ("dimension", "dimension_scale")):
        scale = summary[key]
        print(f"  {label} scale: {scale['scale']}  median absolute error vs. prediction: {scale['median_error_pct']}%  (n={scale['samples']})")
    for metric in ("time", "filament"):
        if (holdout := summary[f"{metric}_holdout"])["samples"]:
            print(f"  Later-print median {metric} error vs. original prediction: {holdout['raw_median_error_pct']}% raw, "
                  f"{holdout['calibrated_median_error_pct']}% calibrated (n={holdout['samples']})")
    if (mass := summary["filament_scale"])["samples"]:
        print(f"  total filament scale: {mass['scale']} (n={mass['samples']})")
    for pair in summary["experiments"]:
        print(f"  Paired experiment {pair['experiment'][:12]}:")
        for variant in ("baseline", "optimized"):
            result = pair[variant]
            print(f"    {variant}: {result['real_time_s']}s, {result['real_grams']}g, failure load {result['failure_load_n']}N, "
                  f"{result['failures']}/{result['runs']} failed, {result['defective']} tagged defects")
            if result["real_total_grams"] is not None:
                print(f"      total filament {result['real_total_grams']:g}g")
            if result["dimension_error_mm"]:
                print(f"      median dimension error (X, Y, Z) {', '.join(f'{mm:+g}' for mm in result['dimension_error_mm'])} mm")
    if summary["issues"]:
        print("  issues:\n" + "\n".join(f"    {issue}: {count}" for issue, count in summary["issues"].items()))
    if summary["caps"]:
        print(f"  defect caps: {calibration.format_caps(summary['caps'])}")
    if summary["samples"] == 0:
        print("  hint: use optimize to create provenance, then log the actual print measurements")


def cmd_log(args: argparse.Namespace) -> int:
    def print_summary(machine):
        entries = calibration.load_all()
        if machine:
            target = machine.strip().casefold()
            entries = [e for e in entries if str(e.get("machine") or "").strip().casefold() == target]
        setups = {}
        for e in calibration.matches_all(entries, args.printer, args.nozzle, args.filament):
            setups.setdefault(calibration._entry_setup(e), []).append(e)
        if not setups:
            _print_calibration_summary(calibration.summary([]))
        for (printer, nozzle, filaments, machine_id, temps), group in sorted(setups.items(), key=lambda r: repr(r[0])):
            print(f"{printer} · {nozzle} mm · {', '.join(filaments)} · {machine_id or 'unidentified printer'}")
            if temps:
                print(f"  temperatures (°C) {dict(temps)}")
            _print_calibration_summary(calibration.summary(group))

    if args.project is None:
        if not args.calibrate:
            raise ValueError("log needs a project path, or --calibrate to print the calibration summary")
        print_summary(args.machine)
        return 0

    project, printed_package = Project(args.project), None
    if args.project.name.endswith(".gcode.3mf") and not project.objects_on_plate(args.plate):
        from . import sliced_package

        sidecar, recipe = sliced_package.published_provenance(args.project)
        seconds, record = sliced_package.verify_published(project, recipe, args.plate)
        printed_package = {"name": project.path.name, "sha256": project.sha256, "time_s": seconds,
                           "gcode_sha256": record["final_gcode_sha256"]}
        project = Project(sidecar.with_name(sidecar.name.removesuffix(".provenance.json") + ".3mf"))
        if project.sha256 != recipe["output_sha256"]:
            raise ValueError("editable companion differs from sliced package provenance")
        args.plate = recipe["plate"]
    info = project.info()
    if not (objects := project.objects_on_plate(args.plate)):
        raise ValueError(f"populated plate {args.plate} not found")
    snapshots = {obj["id"]: project.settings_snapshot(obj["id"]) for obj in objects}
    snap, catalog = next(iter(snapshots.values())), {k["key"]: k["scope"] for k in A1_MINI_CATALOG}
    object_knobs = {oid: {k: Project._setting_text(s[k]) for k, sc in catalog.items() if sc == "object" and k in s}
                    for oid, s in snapshots.items()}
    knobs = {k: (f"{min(num):g}" if (num := [v for s in snapshots.values() if (v := calibration._as_number(s.get(k))) is not None])
                 else Project._setting_text(snap[k])) for k in sorted(catalog) if k in snap}

    prov, predicted_time_s, predicted_grams, predicted_dimensions = {}, None, None, None
    if (prov_path := export.output_provenance(project.path)).exists():
        try:
            loaded = json.loads(prov_path.read_text())
            if (isinstance(loaded, dict) and loaded.get("plate", 1) == args.plate
                    and loaded.get("output_sha256", info["sha256"]) == info["sha256"]):
                prov = loaded
            predicted_time_s, predicted_grams = calibration._as_number(prov.get("time_s")), calibration._as_number(prov.get("grams"))
            if isinstance(bbox := prov.get("bbox"), dict):
                dims = [bbox.get(k) for k in ("width", "depth", "height")]
                if all(isinstance(v, (int, float)) and v > 0 for v in dims):
                    predicted_dimensions = [float(v) for v in dims]
        except (ValueError, OSError):
            prov = {}
    if printed_package:
        predicted_time_s = printed_package["time_s"]
        if "grams" in record:
            predicted_grams = record["grams"]

    for name, val in (("--time", args.time), ("--grams", args.grams),
                      ("--total-grams", args.total_grams), ("--failure-load-n", args.failure_load_n)):
        if val is not None and (not math.isfinite(val) or val <= 0):
            raise ValueError(f"{name} must be positive")
    dimensions = calibration.parse_dimensions(args.dimensions)
    if args.dimensions is not None and dimensions is None:
        raise ValueError("--dimensions needs three positive finite values in WxDxH form")
    sliced_temps = calibration.profile_temperatures(project.print_settings)
    logged_temps = dict(sliced_temps)
    for key, val in (("nozzle", args.nozzle_temp), ("bed", args.bed_temp)):
        if val is not None:
            if not math.isfinite(val) or val < 0 or (key == "nozzle" and val == 0):
                raise ValueError(f"--{key}-temp requires a valid finite temperature")
            logged_temps[key] = [val]
    if len(args.defect_location) > len(args.issue):
        raise ValueError("each defect location needs a corresponding --issue")

    changes = prov.get("changes", [])
    if not isinstance(changes, list) or any(not isinstance(c, dict) or not isinstance(c.get("key"), str) for c in changes):
        if args.confirmed_knob:
            raise ValueError("--confirmed-knob requires valid changes in project provenance")
        changes = []
    changed = sorted({c["key"] for c in changes}) + (
        ["geometry_or_regions"] if prov.get("reoriented") or prov.get("regions_applied") else []) + (
        ["toolpath_rewrite"] if printed_package and (
            record.get("toolpath_rewritten") or record.get("selected_pct") or record.get("routing_strategy")) else [])
    if args.confirmed_knob and (not args.issue or prov.get("variant") != "optimized"
                                or not prov.get("experiment") or changed != [args.confirmed_knob]):
        raise ValueError("--confirmed-knob requires a recorded defect on a single-setting paired optimization")
    confirmed_object = None
    if catalog.get(args.confirmed_knob) == "object":
        targets = [c.get("object_id") for c in changes if c["key"] == args.confirmed_knob]
        oid = targets[0]
        if not isinstance(oid, str) or oid not in snapshots or any(t != oid for t in targets):
            raise ValueError("--confirmed-knob requires exactly one changed object for an object setting")
        confirmed_object = oid

    printer, nozzle = args.printer or info["printer"], args.nozzle or calibration.nozzle_of(snap)
    filaments = [args.filament] if args.filament else info["filaments"]
    setup_matches = (calibration.setup_key(printer, nozzle, filaments, temperatures=logged_temps)
                     == calibration.setup_key(info["printer"], calibration.nozzle_of(snap), info["filaments"],
                                              temperatures=sliced_temps))
    if not setup_matches:
        predicted_time_s = predicted_grams = predicted_dimensions = None
    matching_output = type(prov.get("plate")) is int and prov["plate"] == args.plate and prov.get("output_sha256") == info["sha256"]
    physical_machine = args.machine or ((prov.get("calibration") or {}).get("machine") if matching_output else None)
    flow_ev = prov if (matching_output and prov.get("flow_evidence_version") == 2 and len(info["filaments"]) == 1 and setup_matches) else {}
    entry = {
        "timestamp": datetime.now().isoformat(), "project": info["file"], "sha256": info["sha256"],
        "plate": args.plate, "printer": printer, "nozzle": nozzle, "process": info.get("process"),
        "filaments": filaments, "real_time_s": args.time, "real_grams": args.grams,
        "real_total_grams": args.total_grams, "failure_load_n": args.failure_load_n,
        "temperatures": logged_temps, "machine": physical_machine,
        "experiment": prov.get("experiment") if setup_matches and matching_output else None,
        "variant": prov.get("variant") if matching_output else None,
        "dimensions_mm": list(dimensions) if dimensions else None,
        "dimension_errors_mm": ([round(a - b, 4) for a, b in zip(dimensions, predicted_dimensions)]
                                if dimensions and predicted_dimensions else None),
        "prediction_setup_verified": matching_output and setup_matches,
        "predicted_dimensions_mm": predicted_dimensions, "predicted_time_s": predicted_time_s,
        "predicted_grams": predicted_grams, "flow_evidence_version": flow_ev.get("flow_evidence_version"),
        "flow_cap": flow_ev.get("flow_cap"), "flow_near_cap_s": flow_ev.get("flow_near_cap_s"),
        "knobs": knobs, "object_knobs": object_knobs, "confirmed_object_id": confirmed_object,
        "outcome": args.outcome, "issues": args.issue,
        "defects": [{"type": issue, "location": args.defect_location[i] if i < len(args.defect_location) else None}
                    for i, issue in enumerate(args.issue)],
        "confirmed_knob": args.confirmed_knob, "changed_settings": changed, "note": args.note, "tier": "PHYSICAL_CALIBRATED",
    }
    if printed_package:
        from .thermal import cooling_observation

        selected = prov.get("selected", {})
        entry.update(sliced_package=printed_package, toolpath_strategy=selected.get("toolpath_strategy"),
                     thermal_history=selected.get("thermal_history"),
                     load_cases=prov.get("load_cases"), load_source=prov.get("load_source"))
        if obs := cooling_observation(project.path.with_suffix(".thermal.json"), printed_package["gcode_sha256"], physical_machine):
            entry["cooling_observation"] = obs

    print(f"Logged print to {calibration.record(entry)}\n"
          f"  {datetime.now():%Y-%m-%d} plate={args.plate} time={entry['real_time_s']}s grams={entry['real_grams']}g outcome={args.outcome}")
    if d := entry["dimensions_mm"]:
        print(f"  dimensions: {d[0]}x{d[1]}x{d[2]} mm")
    if entry["real_time_s"] is not None and predicted_time_s is not None and predicted_time_s > 0:
        print(f"  prediction error {round(100.0 * (entry['real_time_s'] - predicted_time_s) / predicted_time_s, 1):+.1f}%")
    if args.issue:
        print(f"  issues: {', '.join(args.issue)}")
    if args.calibrate:
        print_summary(physical_machine)
    return 0
