"""Prepare an optimization project from the selected input, printer, and plate."""

import fcntl
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from . import slicer
from .gcode import _first
from .project import (
    A1_MINI_DEFAULTS, PROFILE_META, PROJECT_SETTINGS, Change, Project,
    find_bambu_profiles, flatten_preset, register_preset_overrides,
)


def with_legacy_filament_indices(project):
    settings = project.print_settings
    variants = settings.get("filament_extruder_variant")
    filaments = settings.get("filament_settings_id")
    if ("filament_self_index" in settings or not isinstance(variants, list) or not variants
            or not isinstance(filaments, list) or len(variants) != len(filaments)):
        return project
    # Studio requires explicit indices for older projects with one variant per filament.
    upgraded = {**settings, "filament_self_index": [str(i) for i in range(1, len(variants) + 1)]}
    return Project(project.path, data=project.repack(
        {PROJECT_SETTINGS: json.dumps(upgraded).encode()}, strip_gcode=False))


def _retarget_project(project, printer):
    project = with_legacy_filament_indices(project)
    profiles = find_bambu_profiles()
    if (profiles is None or Path(printer).name != printer
            or not (profiles / "machine" / f"{printer}.json").is_file()):
        raise ValueError(f"unknown printer preset {printer!r}")
    machine = flatten_preset(profiles, "machine", printer)
    if not machine.get("default_print_profile") or machine.get("instantiation") != "true":
        raise ValueError(f"not a selectable printer preset: {printer!r}")

    def compatible(kind, current):
        family = current.partition(" @")[0]
        files = sorted((profiles / kind).glob("*.json"), key=lambda p: (p.stem != current, p.name))
        for path in files:
            if path.stem.partition(" @")[0] != family:
                continue
            preset = flatten_preset(profiles, kind, path.stem)
            if preset.get("instantiation") == "true" and printer in preset.get("compatible_printers", []):
                return preset
        if kind == "process":
            return flatten_preset(profiles, kind, machine["default_print_profile"])
        raise ValueError(f"no installed {printer!r} filament profile matching {current!r}")

    before = project.info()
    process = compatible("process", before["process"] or "")
    filaments = [compatible("filament", name) for name in before["filaments"]]
    if not filaments:
        raise ValueError("cannot retarget a project without a filament assignment")
    colors = project.print_settings.get("filament_colour", [])
    for preset, color in zip(filaments, colors):
        preset["filament_colour"] = [color]
    diff = project.print_settings.get("different_settings_to_system") or [""]
    overrides = {}
    reset = []
    filament_keys = set().union(*(f.keys() for f in filaments))
    for k in filter(None, diff[0].split(";")):
        value = project.print_settings.get(k)
        if (k in PROFILE_META or k in machine or k in filament_keys
                or k.startswith("compatible_") or k.endswith("_settings_id") or value is None):
            reset.append(k)
            continue
        if k in ("layer_height", "initial_layer_print_height") and not (
                _first(machine, "min_layer_height") <= float(value) <= _first(machine, "max_layer_height")):
            reset.append(k)
            continue
        overrides[k] = value
    if reset:
        print(f"Target process resets unsupported overrides: {', '.join(sorted(reset))}")
    process.update(overrides)
    app = slicer.cli_path().resolve()
    identity = [3, project.sha256, machine, process, filaments, slicer.studio_version(app),
                slicer._executable_digest(app, slicer._executable_stamp(app))]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = slicer.CACHE_DIR / "retarget" / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        converted = None
        for cached in folder.glob("*.3mf"):
            data = cached.read_bytes()
            if hashlib.sha256(data).hexdigest() == cached.stem:
                converted = Project(project.path, data=data)
                break
            cached.unlink()
        if converted is None:
            converted = _convert_printer(project, before, printer, app, machine, process, filaments, colors)
            changes = [Change(k, converted.print_settings[k]) for k in overrides if k in converted.print_settings]

            if changes:
                converted = Project(project.path, data=converted.repack(converted.apply_changes(changes)))
            staged = folder / "converted.tmp"
            staged.write_bytes(converted.data)
            staged.replace(folder / f"{converted.sha256}.3mf")
    for k, value in overrides.items():
        actual = converted.print_settings.get(k)
        if (actual if isinstance(actual, list) else [actual]) != (value if isinstance(value, list) else [value]):
            print(f"Target process reset {k} to {converted.print_settings.get(k)!r}")
    print(f"Retargeted {before['printer']} to {printer} using {process['name']} and {', '.join(f['name'] for f in filaments)}.")
    return converted


def _convert_printer(project, before, printer, app, machine, process, filaments, colors):
    with tempfile.TemporaryDirectory(prefix="opt3mf-printer-") as tmp:
        work = Path(tmp)
        source = work / "input.3mf"
        source.write_bytes(project.repack({}))

        def write_profile(name, preset):
            path = work / f"{name}.json"
            path.write_text(json.dumps(preset))
            return str(path)

        settings = [write_profile("machine", machine), write_profile("process", process)]
        materials = [write_profile(f"filament-{i}", f) for i, f in enumerate(filaments)]
        # Settings export avoids rendering missing thumbnails on headless Studio.
        dest = work / "retargeted.json"
        try:
            proc = subprocess.run([str(app), "--datadir", str(work / "settings"),
                                   "--load-settings", ";".join(settings), "--load-filaments", ";".join(materials),
                                   "--arrange", "0", "--export-settings", dest.name, "--outputdir", str(work), str(source)],
                                  cwd=work, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Bambu Studio printer conversion timed out") from exc
        if proc.returncode or not dest.is_file():
            result = work / "result.json"
            reason = json.loads(result.read_text()).get("error_string") if result.is_file() else None
            raise ValueError(f"Bambu Studio could not retarget to {printer!r}: {reason or proc.stderr[-500:] or proc.returncode}")
        converted = Project(project.path, data=project.repack({PROJECT_SETTINGS: dest.read_bytes()}))
    after = converted.info()
    if (after["printer"] != printer or after["process"] != process["name"]
            or after["filaments"] != [f["name"] for f in filaments]):
        raise ValueError("Bambu Studio returned different presets during printer conversion")
    if colors and converted.print_settings.get("filament_colour") != colors:
        raise ValueError("Bambu Studio changed filament colors during printer conversion")

    def plate_members(info):
        objects = {obj["id"]: (obj["name"], obj["extruder"], obj["has_modifiers"]) for obj in info["objects"]}
        return {p["plate"]: sorted(objects[i] for i in p["objects"]) for p in info["plates"] if p["objects"]}

    if plate_members(before) != plate_members(after):
        raise ValueError("Bambu Studio changed plate membership during printer conversion")
    return converted


def _same_machine(project, target_printer):
    profiles = find_bambu_profiles()
    if profiles is None or Path(target_printer).name != target_printer:
        return False
    if not (profiles / "machine" / f"{target_printer}.json").is_file():
        return False
    target = flatten_preset(profiles, "machine", target_printer)
    settings = project.print_settings
    if settings.get("printer_model") != target.get("printer_model"):
        return False
    try:
        return float(_first(settings, "nozzle_diameter")) == float(_first(target, "nozzle_diameter"))
    except (TypeError, ValueError):
        return False


def prepare_input(args):
    project = Project(args.input)
    input_sha = project.sha256
    raw_stl = project.kind == "stl"
    assumed_setup = project.kind in ("stl", "geometry_3mf")
    if assumed_setup:
        print(f"Preparing {project.kind} input for Bambu Studio...")
        defaults = dict(A1_MINI_DEFAULTS)
        if args.printer and args.printer != defaults["printer"]:
            profiles = find_bambu_profiles()
            if profiles is None or Path(args.printer).name != args.printer:
                raise ValueError(f"unknown printer preset {args.printer!r}")
            preset = flatten_preset(profiles, "machine", args.printer)
            filament = Project._setting_text(preset.get("default_filament_profile"))
            if not preset.get("default_print_profile") or not filament:
                raise ValueError(f"no matching process or filament preset for {args.printer!r}")
            defaults.update(printer=args.printer, process=preset["default_print_profile"], filament=filament)
        data = project.bootstrap_stl(**defaults) if project.kind == "stl" else project.bootstrap_3mf(**defaults)
        project = Project(args.input, data=data)
    info = project.info()
    target_printer = args.printer
    default_printer = target_printer is None and getattr(args, "yolo", False)
    if default_printer:
        target_printer = A1_MINI_DEFAULTS["printer"]
    retargeted = target_printer and target_printer != info["printer"]
    if retargeted and default_printer and _same_machine(project, target_printer):
        # Same A1 mini 0.4 hardware under a custom preset name: keep the embedded
        # printer and filament rather than demanding an installed filament match.
        retargeted = False
    if retargeted:
        if getattr(args, "slicer", "bambu") == "orca":
            raise ValueError("printer retargeting requires Bambu Studio. Use a project with the target printer embedded.")
        project = _retarget_project(project, target_printer)
        info = project.info()
    else:
        project = with_legacy_filament_indices(project)
    if not any(p["plate"] == args.plate and p["objects"] for p in info["plates"]):
        raise ValueError(f"populated plate {args.plate} not found")

    settings = register_preset_overrides(project.print_settings)
    replaced = ({PROJECT_SETTINGS: json.dumps(settings, indent=4, ensure_ascii=False).encode() + b"\n"}
                if settings != project.print_settings else {})
    if replaced or not raw_stl or retargeted:
        project = Project(args.input, data=project.repack(replaced, strip_plate=args.plate))
    info["geometry_only_setup_assumption"] = assumed_setup
    return project, input_sha, info
