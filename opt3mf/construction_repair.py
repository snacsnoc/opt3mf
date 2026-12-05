import math
from xml.etree import ElementTree as ET

from .gcode import _first
from . import regions as layer_regions
from .project import Change, LAYER_RANGES, Project, layer_config_ranges_xml


LOCAL_SETTINGS = frozenset("""
    wall_loops inner_wall_line_width outer_wall_line_width wall_generator
    sparse_infill_pattern sparse_infill_density sparse_infill_line_width infill_direction
    top_shell_layers bottom_shell_layers top_shell_thickness bottom_shell_thickness
    infill_wall_overlap
""".split())


def editable_placements(project, plate, *, protected=None):
    if protected is None:
        _, _, protected = layer_regions.existing_regions(project)
    indices = project.object_indices()
    # The load comparator separately rejects overlapping or ambiguous roads.
    from .piece_capacity import placements
    try:
        unique = placements(project, plate)
    except ValueError:
        return set()
    return {oid for oid in project.editable_objects(plate)
            if oid in unique and oid in indices and indices[oid] not in protected}


def local_fast_trials(project, parent, plate, evidence, tolerance_s, caps=None):
    # Whole-plate time would overstate the savings from changing one object.
    from .search import bead_area, joint_wall_speed

    caps = caps or {}
    pieces = (evidence.get("deposited_capacity") or {}).get("by_object", {})
    eligible = editable_placements(project, plate)
    variants = (
        ("Internal solid infill", {"internal_solid_infill_line_width": "0.48"}),
        ("Inner wall", {"wall_loops": "3", "inner_wall_line_width": "0.70"}),
        ("Inner wall", {"wall_loops": "3", "inner_wall_line_width": "0.50"}),
        ("Inner wall", {"wall_loops": "3", "inner_wall_line_width": "0.60"}),
        ("Inner wall", {"wall_loops": "2", "inner_wall_line_width": "0.60"}),
    )
    for feature, settings in variants:
        choices = []
        for oid in eligible & pieces.keys():
            if any(key in project.object_overrides(oid) for key in settings):
                continue
            seconds = pieces[oid].get("deposition_s_by_feature", {}).get(feature, 0)
            if seconds <= tolerance_s:
                continue
            if any(not parent.has_key(key) for key in settings):
                continue
            if all(parent.get_effective(key, oid) == value for key, value in settings.items()):
                continue
            if ("wall_loops" in settings
                    and _first(parent.settings_snapshot(oid), "wall_loops") <= int(settings["wall_loops"])):
                continue
            choices.append((-seconds, oid))
        for _, oid in sorted(choices):
            proposal = dict(settings)
            original = {key: Project._setting_text(value)
                        for key, value in project.settings_snapshot(oid).items()}
            current = {key: Project._setting_text(value)
                       for key, value in parent.settings_snapshot(oid).items()}
            try:
                if "inner_wall_line_width" in proposal:
                    speed = joint_wall_speed(original, proposal, caps)
                    if speed is None:
                        continue
                    proposal["inner_wall_speed"] = f"{min(float(speed), float(current['inner_wall_speed'])):g}"
                elif "internal_solid_infill_line_width" in proposal:
                    height = float(current["layer_height"])
                    old_height = float(original["layer_height"])
                    old_width = float(original.get("internal_solid_infill_line_width") or original["line_width"])
                    old_speed = float(original["internal_solid_infill_speed"])
                    cap = min(float(original["filament_max_volumetric_speed"]),
                              caps.get("filament_max_volumetric_speed", math.inf),
                              old_speed * bead_area(old_width, old_height))
                    speed = min(float(current["internal_solid_infill_speed"]),
                                math.floor(cap / bead_area(float(proposal["internal_solid_infill_line_width"]), height)))
                    if speed <= 0:
                        continue
                    proposal["internal_solid_infill_speed"] = f"{speed:g}"
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
            if any(key in project.object_overrides(oid) and parent.get_effective(key, oid) != value
                   for key, value in proposal.items()):
                continue
            changes = [Change(key, value, oid) for key, value in proposal.items()
                       if parent.get_effective(key, oid) != value]
            if changes:
                yield oid, changes
                break


def unchanged_placements(parent, candidate, target, protected=None):
    before = (parent.get("deposited_capacity") or {}).get("by_object", {})
    after = (candidate.get("deposited_capacity") or {}).get("by_object", {})
    checked = set(before) - {target} if protected is None else set(protected)
    return len(before) >= 2 and target in before and before.keys() == after.keys() and checked <= before.keys() and all(
        before[oid].get("deposition_sha256")
        and before[oid]["deposition_sha256"] == after[oid].get("deposition_sha256")
        for oid in checked if oid != target
    )


def local_trial(project, stock, measured, targets, tried, identity):
    from .section_scoring import rank

    controls = stock["deposited_capacity"]["by_object"]
    options = []
    singles = []

    def gain(oid, piece):
        before = controls.get(oid)
        if (not before or not piece or piece.get("bottom_defect")
                or not before.get("sections") or len(before["sections"]) != len(piece.get("sections", ()))
                or before.get("load_cases") != piece.get("load_cases")
                or min(before["deposition_s"], piece["deposition_s"]) <= 0):
            return None
        return rank({**before, "replay_s": before["deposition_s"]},
                    {**piece, "replay_s": piece["deposition_s"]})["score"] - 1

    for row in measured:
        recipe = row["recipe"]
        pieces = row["deposited_capacity"]["by_object"]
        if set(recipe) == {"object_settings"} and len(recipe["object_settings"]) == 1:
            oid, opts = next(iter(recipe["object_settings"].items()))
            if oid in targets and (value := gain(oid, pieces.get(oid))) is not None and value > 0:
                singles.append((value, oid, opts))
            continue
        settings = recipe.get("settings", {})
        if set(recipe) != {"settings"} or not settings or settings.keys() - LOCAL_SETTINGS:
            continue
        for oid in sorted(targets):
            pins = project.object_overrides(oid)
            delta = {k: v for k, v in settings.items() if project.has_key(k)
                     and k not in pins and k.replace("_shell_layers", "_shell_thickness") not in pins
                     and project.get_effective(k, oid) != v}
            if not delta:
                continue
            local = {"object_settings": {oid: delta}}
            if identity(local) not in tried and (value := gain(oid, pieces.get(oid))) is not None and value > 0:
                options.append((-value, identity(local), local))
    ordered = sorted(singles, key=lambda x: (-x[0], x[1], identity(x[2])))
    if ordered:
        _, first, opts = ordered[0]
        if second := next(((oid, values) for _, oid, values in ordered if oid != first), None):
            joint = {"object_settings": {first: opts, second[0]: second[1]}}
            if identity(joint) not in tried:
                return "joint placement construction", joint
    if options:
        return "placement construction", min(options, key=lambda x: x[:2])[2]


def proposals(project, plate, evidence, floor, *, prior=None, parent=None):
    # Use the sliced layer schedule because adaptive layers can change shell thickness.
    records = (evidence.get("deposited_capacity") or {}).get("by_object", {})
    if (evidence.get("deposited_capacity_pct") is None or not records
            or any(row["quality_rejection"] for row in records.values())):
        return
    _, _, protected = layer_regions.existing_regions(project)
    editable = {oid for oid in project.editable_objects(plate)
                if project.object_indices()[oid] not in protected}
    parent = parent or project
    prior = prior or {}
    kind = prior.get("kind")
    defects = {oid: row["bottom_defect"] for oid, row in records.items() if row["bottom_defect"]}
    gaps = {oid: d for oid, d in defects.items() if d["kind"] == "wall/infill coverage gap"}
    if defects and (kind or not defects.keys() <= editable):
        return
    if gaps and len(gaps) == len(defects) and project.has_key("infill_wall_overlap"):
        if any("infill_wall_overlap" in parent.object_overrides(oid) for oid in gaps):
            return
        for fraction in (1 / 5, 1 / 3, 2 / 3):
            options = {}
            for oid, gap in gaps.items():
                settings = parent.settings_snapshot(oid)
                overlap = _first(settings, "infill_wall_overlap")
                if not 0 <= overlap < 90:
                    break
                lower, upper = gap["range_mm"]
                value = round(overlap + fraction * (90 - overlap))
                if value <= overlap:
                    break
                options[oid] = [lower, upper, f"{value}%"]
            if len(options) == len(gaps):
                yield {"kind": "wall/infill coverage gap", "overlap": options}
        return

    weak = {oid for oid, row in records.items() if row["weakest_capacity_ratio"] < floor}
    if (not weak and not defects) or (kind and kind != "wall/infill coverage gap"):
        return
    targets = weak | defects.keys()
    bottom = {}
    for oid in sorted(targets):
        if oid not in editable or "bottom_shell_layers" in parent.object_overrides(oid):
            return
        settings = parent.settings_snapshot(oid)
        count = _first(settings, "bottom_shell_layers", -1)
        layer = _first(settings, "layer_height")
        initial = _first(settings, "initial_layer_print_height", layer)
        minimum = _first(settings, "bottom_shell_thickness")
        if count < 0 or layer <= 0:
            return
        bottom[oid] = str(1 + max(int(count), 1 + math.ceil((minimum - initial) / layer - 1e-8)))
    yield {"kind": "bottom thickness", "bottom_layers": bottom, **({"overlap": prior["overlap"]}
           if "overlap" in prior else {})}


def apply(project, plate, repair):
    _, ranges, protected = layer_regions.existing_regions(project)
    indices = project.object_indices()
    overlap = repair.get("overlap", {})
    bottom = repair.get("bottom_layers", {})
    editable = editable_placements(project, plate, protected=protected)
    for oid in overlap.keys() | bottom.keys():
        if oid not in editable:
            raise ValueError(f"construction repair cannot edit protected placement {oid}")
    edits = project.apply_changes([Change("bottom_shell_layers", v, oid) for oid, v in bottom.items()])
    if overlap:
        new = layer_config_ranges_xml({
            indices[oid]: [(low, high, _first(project.settings_snapshot(oid), "layer_height"),
                            {"infill_wall_overlap": value})]
            for oid, (low, high, value) in overlap.items()
        })
        ranges.extend(ET.fromstring(new))
        edits[LAYER_RANGES] = ET.tostring(ranges, encoding="utf-8", xml_declaration=True)
    return Project(project.path, data=project.repack(edits, strip_plate=plate))


def repair_cost(row, repair):
    pieces = row["deposited_capacity"]["by_object"]
    cost = 0
    for oid, (_, _, value) in repair.get("overlap", {}).items():
        if row.get("construction_repair", {}).get("kind") != "wall/infill coverage gap":
            cost += pieces[oid]["bottom_layer_s"] * float(value.rstrip("%")) / 100
    for oid in repair.get("bottom_layers", {}):
        cost += pieces[oid]["bottom_layer_s"]
    return cost


def best_repair(project, plate, rows, floor, incumbent, tolerance_s, *,
                time_key, prior_fn, signature_fn, tried, parent_fn=None):
    best = None
    for row in rows:
        base_time = row.get(time_key)
        if base_time is None or base_time + tolerance_s >= incumbent:
            continue
        parent = parent_fn(row) if parent_fn is not None else None
        for fix in proposals(project, plate, row, floor, parent=parent, prior=prior_fn(row)):
            sig = signature_fn(row, fix)
            if sig in tried:
                continue
            expected = base_time + repair_cost(row, fix)
            if expected + tolerance_s < incumbent and (best is None or expected < best[0]):
                best = (expected, row, fix, sig)
    return best
