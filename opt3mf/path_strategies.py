"""Propose toolpath edits from Studio's extrusion paths and the placed mesh."""

import math
from functools import cache

from .deposition import Region, Stroke, Variant
from .gcode import _tool_setting


HOLE_INFILL = "hole flank infill"


def placement_proposals(state, plate, base, paths, groups, env, *, hole_infill=False):
    from collections import defaultdict
    from . import deposition, geometry, regions
    from .geometry_checks import plate_offset
    from .piece_capacity import placement_labels, placements, split_roads
    from .section_scoring import PART

    meshes = placements(state, plate)
    offset = plate_offset(state, plate, base)
    single = len(state.objects_on_plate(plate)) == 1
    if not single:
        boxes = {oid: geometry.compute_footprint(part) for oid, part in meshes.items()}
        owned = split_roads(base, boxes, offset, placement_labels(state, plate, meshes), relevant=PART)
    targets = state.editable_objects(plate)
    indices = state.object_indices()
    _, _, protected_regions = regions.existing_regions(state)
    if not single:
        owners = {i: oid for oid, roads in owned.items() for i in roads}
        by_placement = defaultdict(list)
        for group in groups:
            oid = owners.get(group[0].first_segment)
            if oid is not None and all(owners.get(move.first_segment) == oid for move in group):
                by_placement[oid].append(group)
    for oid, mesh in meshes.items():
        if oid not in targets or indices.get(oid) in protected_regions:
            continue
        local_groups = groups if single else by_placement.get(oid)
        if not local_groups:
            continue
        # Keep the full motion trace so clearance includes neighboring placements.
        space = deposition.PrintSpace(mesh, offset, base, paths, env)
        if hole_infill:
            yield oid, space, HOLE_INFILL, lambda g=local_groups, s=space: hole_flanks(g, s)


def hole_flanks(groups, space):
    """Move filament along backed sparse roads beside an opening, keeping each strand continuous."""
    from .geometry import _inside_ring

    @cache
    def holes(z):
        rings = space.sections(z)
        dx, dy = space.offset
        return [[(x - dx, y - dy) for x, y in ring] for ring in rings
                if sum(_inside_ring(ring[0], other) for other in rings if other is not ring) % 2]

    roads = [m for group in groups for m in group if m.feature == "Sparse infill"]

    def lane(m):
        return m.tool, tuple(sorted((m.start[:2], m.end[:2])))

    tops = {(lane(m), round(m.end[2], 6)) for m in roads}
    bottoms = {(lane(m), round(m.end[2] - m.height, 6)) for m in roads}
    regions = []
    for m in roads:
        key, z = lane(m), m.end[2]
        if (key, round(z - m.height, 6)) not in tops or (key, round(z, 6)) not in bottoms:
            continue
        x, y = m.start[:2]
        dx, dy = m.end[0] - x, m.end[1] - y
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        intervals = []
        for ring in holes(round(z - m.height / 2, 7)):
            rel = [(px - x, py - y) for px, py in ring]
            across = [px * uy - py * ux for px, py in rel]
            gap = max(min(across), -max(across))
            if not m.width / 2 < gap <= max(across) - min(across):
                continue
            along = [px * ux + py * uy for px, py in rel]
            lo, hi = min(along), max(along)
            if 0 < lo < hi < length:
                intervals.append((gap, lo, hi))
        if not intervals:
            continue
        _, lo, hi = min(intervals)
        # Thicken the portion alongside the hole, paid for by the rest of this road.
        weights = (0.95, 1.10, 0.95)
        spans = (lo, hi - lo, length - hi)
        dose = (m.end[3] - m.start[3]) / sum(d * w for d, w in zip(spans, weights))
        area, flow = _tool_flow(space.source.config, m.tool)
        if min(area, flow) <= 0:
            raise ValueError("unresolved hole flank flow envelope")
        ends = ((x + ux * lo, y + uy * lo, z), (x + ux * hi, y + uy * hi, z), m.end[:3])
        strokes = tuple(Stroke(end, d * dose * w, min(m.feed, 0.999 * flow / (area * dose * w)), m.height)
                        for end, d, w in zip(ends, spans, weights))
        regions.append(Region((m,), strokes))
    if not regions:
        raise ValueError("no stacked sparse roads flank a mesh opening")
    return Variant(HOLE_INFILL, tuple(regions), {})


def _tool_flow(config, tool):
    area = math.pi * (_tool_setting(config, "filament_diameter", tool, 0) / 2) ** 2
    return area, _tool_setting(config, "filament_max_volumetric_speed", tool, 0)

def rewrite_envelope(state, plate, config, filaments):
    from .gcode import envelope
    from .sliced_package import _plate

    if _plate(state._root(), "plater_id", plate).find("metadata[@key='locked'][@value='true']") is not None:
        raise ValueError("plate is locked")
    if config.get("print_sequence") != "by layer":
        raise ValueError("requires by-layer slicing")
    if filaments != 1 or len(str(config.get("nozzle_diameter", "")).split(",")) != 1:
        raise ValueError("requires one resolved nozzle and filament")
    machine, _, _ = resolve_machine_preset(state.info()["printer"], config)
    return envelope(config, machine)


def resolve_machine_preset(printer, config):
    from pathlib import Path

    from .gcode import _first
    from .project import find_bambu_profiles, flatten_preset

    profiles, model, nozzle = find_bambu_profiles(), config.get("printer_model"), _first(config, "nozzle_diameter")
    if (not profiles or not isinstance(printer, str) or Path(printer).name != printer
            or not isinstance(model, str) or not model or Path(model).name != model
            or not 0 < nozzle < math.inf):
        raise ValueError("installed machine preset requires a known printer and nozzle")
    exact = (profiles / "machine" / f"{printer}.json").is_file()
    name, kind = (printer, "installed") if exact else (f"{model} {nozzle:g} nozzle", "stock")
    machine = flatten_preset(profiles, "machine", name)
    if machine.get("printer_model") != model or _first(machine, "nozzle_diameter") != nozzle:
        raise ValueError(f"{kind} preset does not match the sliced printer and nozzle")
    keys = (
        *(f"machine_max_speed_{axis}" for axis in "xyze"),
        *(f"machine_max_acceleration_{axis}" for axis in ("x", "y", "extruding")),
        "extruder_clearance_max_radius", "extruder_clearance_height_to_rod",
    )
    for key in keys:
        preset, embedded = _first(machine, key), _first(config, key)
        if not all(0 < value < math.inf for value in (preset, embedded)):
            raise ValueError(f"machine envelope requires valid {kind} and sliced {key}")
        machine[key] = max(preset, embedded) if key == "extruder_clearance_max_radius" else min(preset, embedded)
    return machine, name, kind
