"""Native construction proposals ranked against measured Bambu toolpaths."""

from __future__ import annotations

import io
import math
from collections import defaultdict

from .geometry import _slice_loops, iter_placement_triangles
from .gcode import _first
from .search import _first_shell_height, _shell_count, bead_area, wall_pairs, shell_thickness

SPARSE = "Sparse infill"
DENSE_RASTERS = {
    "Internal solid infill": "internal_solid_infill",
    "Top surface": "top_surface",
    "Bottom surface": "bottom_surface",
}
INNER = "Inner wall"
PATTERNS = {
    "alignedrectilinear": (180, (0,)),
    "rectilinear": (90, (0, 90)),
    "grid": (90, (0, 90)),
    "triangles": (60, (0, 60, 120)),
}
RASTER_KEYS = {"sparse_infill_pattern", "infill_direction"}
BEAD_KEYS = {"wall_loops", "inner_wall_line_width", "layer_height", "sparse_infill_line_width", "infill_combination"}


def compare_replay_time(parent, child):
    gain = parent["replay_s"] - child["replay_s"]
    resolution = max(parent["tolerance_s"], child["tolerance_s"], .002 * parent["replay_s"])
    return dict(gain_s=gain, resolution_s=resolution,
                verdict="tie" if abs(gain) <= resolution else "faster" if gain > 0 else "slower")


def volume_match(parent, child):
    before, after = (row.get("volume_by_feature", {}) for row in (parent, child))
    if not before.get(SPARSE) or not after.get(SPARSE):
        return None
    sparse = after[SPARSE] / before[SPARSE] - 1
    part = sum(after.values()) / sum(before.values()) - 1
    return dict(sparse_delta_pct=100 * sparse, part_delta_pct=100 * part,
                matched=abs(sparse) <= .03 and abs(part) <= .01)


def bead_context(settings, stock):
    return {k: v for k, v in settings.items()
            if k not in RASTER_KEYS | {"sparse_infill_density"} and stock.get(k) != v}


def topology_reference(settings, measured, stock):
    context = bead_context(settings, stock)
    pattern = settings.get("sparse_infill_pattern", stock.get("sparse_infill_pattern"))
    for row in measured:
        if row["recipe"].keys() - {"settings"}:
            continue
        existing = row["recipe"].get("settings", {})
        if (bead_context(existing, stock) == context
                and existing.get("sparse_infill_pattern", stock.get("sparse_infill_pattern")) != pattern):
            return row
    return None


def corrected_density(density, target, measured, prior=None, *, digits: int):
    if not (0 < density < 100 and target > 0 and measured > 0):
        return None
    if prior is None:
        # First-order correction. Anchors and rounding can make it overshoot.
        value = density * target / measured
    else:
        d, v = prior
        if (density - d) * (measured - v) <= 0:
            return None
        value = density + (target - measured) * (density - d) / (measured - v)
    value = round(min(99., max(1., value)), digits or None)
    delta = value - density
    if delta * (target - measured) > 0 and round(abs(delta), 12) >= .1:
        return f"{value:g}%"
    return None


def chords(rings, direction, spacing):
    """Measure raster chords through closed contours using even-odd fill."""
    angle = math.radians(direction)
    c, s = math.cos(angle), math.sin(angle)
    loops = [[(x * c + y * s, y * c - x * s) for x, y in ring] for ring in rings]
    edges = [(x, y, u, v) for ring in loops for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1])]
    if not edges:
        return []
    low, high = min(e[1] for e in edges), max(e[1] for e in edges)
    count = max(1, min(48, math.ceil((high - low) / spacing)))
    result = []
    for index in range(count):
        yline = low + (index + .5) * (high - low) / count
        hits = sorted(x + (u - x) * (yline - y) / (v - y)
                      for x, y, u, v in edges if (y > yline) != (v > yline))
        result.extend(b - a for a, b in zip(hits[::2], hits[1::2]) if b - a > .01)
    return result


def _sample_layers(analysis, roles):
    weights = [(i, role, w) for (i, role), w in sorted(analysis.part_layer_s.items())
               if role in roles and w > 0 and i < len(analysis.layers)]
    total = sum(w for _, _, w in weights)
    selected = {}
    if weights:
        cursor, swept = 0, weights[0][2]
        for index in range(8):
            target = total * (index + .5) / 8
            while swept < target and cursor + 1 < len(weights):
                cursor += 1
                swept += weights[cursor][2]
            layer, role, _ = weights[cursor]
            selected[layer, role] = selected.get((layer, role), 0) + 1
    return total, selected


def layer_sections(project, plate, analysis, objects=None):
    return [(weight, rings) for _, weight, rings in _placement_layer_sections(project, plate, analysis, objects)]


def _placement_layer_sections(project, plate, analysis, objects):
    _, selected = _sample_layers(analysis, (SPARSE,))
    if not selected:
        return
    editable = project.editable_objects(plate)
    samples = [(analysis.layers[i]["z"] - analysis.layers[i]["h"] / 2, weight, [])
               for (i, _), weight in selected.items()]
    for oid, mesh in iter_placement_triangles(io.BytesIO(project.data)):
        if oid not in editable or (objects is not None and oid not in objects):
            continue
        for z, weight, rows in samples:
            if rings := _slice_loops(mesh, z):
                rows.append((oid, weight, rings))
    for _, _, rows in samples:
        yield from rows


def _road_time(length, speed, accel):
    # Rest-to-rest prior. The slicer can join neighboring roads.
    return 2 * math.sqrt(length / accel) if length < speed**2 / accel else length / speed + speed / accel


def _raster_angles(score, period):
    coarse = sorted(range(0, period, 15), key=lambda angle: (score(angle), angle))
    candidates = {(angle + step) % period for angle in coarse[:2] for step in (-5, 0, 5)}
    return min(candidates, key=lambda angle: (score(angle), angle)), coarse


def _raster_footprint(segments, width):
    from pyclipper import ET_CLOSEDPOLYGON, ET_OPENSQUARE, JT_SQUARE, PyclipperOffset

    scale = 1000
    offset = PyclipperOffset()
    for x, y, u, v in segments:
        start, end = (round(x * scale), round(y * scale)), (round(u * scale), round(v * scale))
        if start != end:
            offset.AddPath([start, end], JT_SQUARE, ET_OPENSQUARE)
    # Close bead-scale gaps, then shrink back to the deposited footprint.
    rings = offset.Execute(width * scale * 1.5)
    offset.Clear()
    offset.AddPaths(rings, JT_SQUARE, ET_CLOSEDPOLYGON)
    return [[(x / scale, y / scale) for x, y in ring]
            for ring in offset.Execute(-width * scale)]


def dense_direction(project, plate, analysis, control, ids):
    """Rank an angle-only trial using the actual raster headings on sampled layers."""
    cfg, tolerance = analysis.config, control["tolerance_s"]
    if (len(ids) != 1 or sum(control.get("feature_motion", {}).get(role, {}).get("extrusion_s", 0)
                             for role in DENSE_RASTERS) <= tolerance):
        return None
    oid, = ids
    if (len(project.objects_on_plate(plate)) != 1 or "infill_direction" in project.object_overrides(oid)
            or not project.has_key("infill_direction")):
        return None
    angle = _first(cfg, "infill_direction", math.nan)
    if not math.isfinite(angle):
        return None
    linear = {"zig-zag", "rectilinear", "monotonic", "monotonicline", "globalmonotonicline", "alignedrectilinear"}
    roles = {role for role, prefix in DENSE_RASTERS.items()
             if project.get_effective(prefix + "_pattern", oid) in linear}
    total, selected = _sample_layers(analysis, roles)
    if total <= tolerance:
        return None
    # Studio can turn the raster by 90° on alternate layers or set a regional heading.
    distance, headings = defaultdict(float), defaultdict(lambda: [0., 0.])
    speeds, segments = defaultdict(float), defaultdict(list)
    for i, layer in enumerate(analysis.layer):
        sample = layer, analysis.features[analysis.feat[i]]
        if sample not in selected:
            continue
        length = analysis.path_length_xy[i]
        dx, dy = analysis.x1[i] - analysis.x0[i], analysis.y1[i] - analysis.y0[i]
        heading = math.degrees(math.atan2(dy, dx)) - angle
        quarter_turn = round(heading / 90)
        distance[sample] += length
        if abs(heading - 90 * quarter_turn) <= 2:
            headings[sample][quarter_turn % 2] += length
            speeds[sample] += analysis.speed[i] * length
            segments[sample].append((analysis.x0[i], analysis.y0[i], analysis.x1[i], analysis.y1[i]))

    instances = (obj for obj, _ in iter_placement_triangles(io.BytesIO(project.data)) if obj == oid)
    if next(instances, None) is None or next(instances, None) is not None:
        return None
    first_layer = _first(cfg, "initial_layer_print_height")
    samples = []
    for (layer, role), weight in selected.items():
        sample = layer, role
        aligned = sum(headings[sample])
        if aligned <= distance[sample] / 2:
            continue
        prefix = DENSE_RASTERS[role]
        speed = speeds[sample] / aligned
        accel = _first(cfg, prefix + "_acceleration") or _first(cfg, "default_acceleration")
        width = _first(cfg, prefix + "_line_width") or _first(cfg, "nozzle_diameter")
        z = analysis.layers[layer]
        if role == "Bottom surface" and math.isclose(z["z"], first_layer or z["h"], abs_tol=.001):
            accel = _first(cfg, "initial_layer_acceleration") or accel
            width = _first(cfg, "initial_layer_line_width") or width
        if min(speed, accel, width) <= 0 or not (rings := _raster_footprint(segments[sample], width)):
            continue
        for quarter_turn, length in enumerate(headings[sample]):
            if not length:
                continue
            offset = 90 * quarter_turn
            stock = chords(rings, angle + offset, width)
            if not stock:
                continue
            stock_cost = sum(_road_time(l, speed, accel) for l in stock) / sum(stock)
            samples.append((rings, offset, width, speed, accel, stock_cost,
                            total / 8 * weight * length / distance[sample]))

    def score(candidate):
        loss = 0.
        for rings, offset, width, speed, accel, stock_cost, weight in samples:
            if roads := chords(rings, candidate + offset, width):
                cost = sum(_road_time(l, speed, accel) for l in roads) / sum(roads)
                loss += weight * (cost / stock_cost - 1)
        return loss

    best, _ = _raster_angles(score, 180)
    gain = -score(best)
    if gain > tolerance and not math.isclose((best - angle) % 180, 0, abs_tol=1e-6):
        return {"infill_direction": str(best)}, gain


def raster_options(sections, spacing, speed, accel, patterns=None):
    if not sections:
        return
    costs = {}

    def cost(angle):
        angle %= 180
        if angle not in costs:
            distance = duration = 0.
            for weight, rings in sections:
                for length in chords(rings, angle, spacing):
                    distance += weight * length
                    duration += weight * _road_time(length, speed, accel)
            costs[angle] = duration / distance if distance else 1 / speed + speed / accel
        return costs[angle]

    for pattern, (period, offsets) in PATTERNS.items():
        if patterns is not None and pattern not in patterns:
            continue

        def score(angle):
            return sum(cost(angle + offset) for offset in offsets) / len(offsets)

        best, coarse = _raster_angles(score, period)
        yield {"sparse_infill_pattern": pattern, "infill_direction": str(best)}, score(best)
        if pattern == "alignedrectilinear":
            other = next((angle for angle in coarse if 20 <= abs(angle - best) % 180 <= 160), None)
            if other is not None:
                yield {"sparse_infill_pattern": pattern, "infill_direction": str(other)}, score(other)


def distinct_rasters(options):
    """Choose the best direction and one geometrically distinct alternative."""
    ranked = sorted(options, key=lambda item: (item[1],
                                               list(PATTERNS).index(item[0]["sparse_infill_pattern"]),
                                               int(item[0]["infill_direction"])))
    if not ranked:
        return []
    first = ranked[0][0]
    result = [first]
    for recipe, _ in ranked[1:]:
        difference = abs(int(recipe["infill_direction"]) - int(first["infill_direction"])) % 180
        if (recipe["sparse_infill_pattern"] != first["sparse_infill_pattern"]
                or min(difference, 180 - difference) >= 20):
            result.append(recipe)
            break
    return result


def _sparse_acceleration(config):
    default = _first(config, "default_acceleration")
    value = config.get("sparse_infill_acceleration")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    acceleration = _first(config, "sparse_infill_acceleration")
    if str(value).split(",", 1)[0].strip().endswith("%"):
        acceleration *= default / 100
    return acceleration or default


def raster_settings(project, config, ids, flow_cap):
    """Use one raster trial only when the placements share bead dimensions and density."""
    densities = {_first({"v": project.get_effective("sparse_infill_density", oid) or config.get("sparse_infill_density")}, "v")
                 for oid in ids}
    nozzle = _first(config, "nozzle_diameter")
    widths = {
        _first({"v": project.get_effective("sparse_infill_line_width", oid)}, "v")
        or _first({"v": project.get_effective("line_width", oid)}, "v")
        or _first(config, "sparse_infill_line_width")
        or _first(config, "line_width", nozzle)
        for oid in ids
    }
    heights = {_first({"v": project.get_effective("layer_height", oid)}, "v") or _first(config, "layer_height")
               for oid in ids}
    if len(densities) != 1 or len(widths) != 1 or len(heights) != 1:
        return None
    density, width, height = densities.pop(), widths.pop(), heights.pop()
    acc = _sparse_acceleration(config)
    speed = _first(config, "sparse_infill_speed")
    if not 0 < density < 100 or width <= 0 or height <= 0 or acc <= 0 or speed <= 0 or flow_cap <= 0:
        return None
    area = bead_area(width, height)
    if area <= 0:
        return None
    speed = min(speed, flow_cap / area)
    if speed <= 0:
        return None
    return width * 100 / density, speed, acc


def raster_recipes(sections, spacing, speed, acceleration, patterns=None):
    return distinct_rasters(raster_options(sections, spacing, speed, acceleration, patterns))


def direction_options(project, plate, analysis, control, env, eligible, protected=(), *, sparse_rasters=True, dense_rasters=True):
    """Use a shared recipe for matching sections and per-object angles for the rest."""
    ids = [oid for oid in sorted(eligible)
           if project.object_indices().get(oid) not in protected]
    if dense_rasters and (dense := dense_direction(project, plate, analysis, control, ids)):
        yield dense[0]
    sparse = control.get("feature_motion", {}).get(SPARSE, {})
    if not sparse_rasters or not ids or sparse.get("extrusion_s", 0) <= control["tolerance_s"]:
        return
    shared = raster_settings(project, analysis.config, ids, env["nominal_flow"])
    if len(ids) == 1:
        if shared:
            yield from raster_recipes(layer_sections(project, plate, analysis, objects=set(ids)), *shared)
        return
    per_object = {oid: [] for oid in ids}
    for oid, weight, rings in _placement_layer_sections(project, plate, analysis, per_object):
        per_object[oid].append((weight, rings))
    if shared and all(sections == per_object[ids[0]] for sections in per_object.values()):
        yield from raster_recipes(per_object[ids[0]], *shared)
        return
    objects = {}
    for oid in ids:
        # The best angle depends on the active pattern's layer offsets and symmetry.
        pattern = project.get_effective("sparse_infill_pattern", oid)
        if "infill_direction" in project.object_overrides(oid) or pattern not in PATTERNS or not per_object[oid]:
            continue
        resolved = shared or raster_settings(project, analysis.config, [oid], env["nominal_flow"])
        if resolved and (options := raster_recipes(per_object[oid], *resolved, {pattern})):
            objects[oid] = options[0]["infill_direction"]
    if not objects:
        return
    yield {"objects": objects}


def shell_layers(settings, height):
    result = {}
    for face in ("top", "bottom"):
        key = f"{face}_shell_layers"
        first = _first_shell_height(settings, face, height)
        result[key] = str(_shell_count(shell_thickness(settings, face), height, first))
    return result


def combination_eligible(height, nozzle):
    return height > 0 and 2 * height <= nozzle + 1e-8


def sliced_families(history):
    # YOLO records the hash field only after a slice returns, even if assessment fails.
    return {r["family"] for r in history if r.get("construction_search") and "gcode_sha256" in r}


class ConstructionSearch:
    def __init__(self, project, plate, analysis, control, env, protected, *, density_digits: int):
        self.density_digits = density_digits
        self.control, self.env = control, env
        self.config = analysis.config
        self.rasters, self.beads = [], []
        self.dense = None
        self.restrictions = []
        ids = sorted(project.editable_objects(plate))
        self.stock = {}
        if not ids or any(project.object_indices()[oid] in protected for oid in ids):
            self.restrictions.append("placement has protected layer settings or is not editable")
            return
        keys = RASTER_KEYS | BEAD_KEYS | {"sparse_infill_density", "line_width",
                                         "top_shell_layers", "bottom_shell_layers",
                                         "top_shell_thickness", "bottom_shell_thickness",
                                         "initial_layer_print_height"}
        for key in sorted(keys):
            values = {project.get_effective(key, oid) for oid in ids}
            if len(values) == 1:
                self.stock[key] = values.pop() or analysis.config.get(key)
        self.dense = dense_direction(project, plate, analysis, control, ids)
        stock = self.stock
        nozzle = _first(analysis.config, "nozzle_diameter")
        height = _first(stock, "layer_height")
        wall_width = _first(stock, "inner_wall_line_width") or _first(stock, "line_width", nozzle)
        sparse_width = _first(stock, "sparse_infill_line_width") or _first(stock, "line_width", nozzle)
        density = _first(stock, "sparse_infill_density")
        count = int(_first(stock, "wall_loops"))
        sparse = control["feature_motion"].get(SPARSE, {})
        walls = control["feature_motion"].get(INNER, {})
        tolerance = control["tolerance_s"]
        cap = env["nominal_flow"]
        if 0 < density < 100 and sparse.get("extrusion_s", 0) > tolerance:
            sections = layer_sections(project, plate, analysis)
            resolved = raster_settings(project, self.config, ids, cap)
            if sections and resolved is not None:
                self.rasters.extend(raster_options(sections, *resolved))
            else:
                self.restrictions.append("no closed sparse-layer sections or usable motion settings")
        else:
            self.restrictions.append("no adjustable sparse extrusion above timing resolution")
        if not 0 < height < nozzle:
            return
        if count >= 3 and walls.get("extrusion_s", 0) > tolerance:
            pairs = [(n, w) for n, w in wall_pairs(nozzle)
                     if n == count - 1 and w > wall_width]
            if pairs:
                width_budget = (count - 1) * wall_width / max(1, count - 2)
                for n, w in sorted(pairs, key=lambda p: (p[1] > width_budget, abs(p[1] - width_budget)))[:2]:
                    self.beads.append({"wall_loops": str(n), "inner_wall_line_width": f"{w:g}"})
        higher = next((h for h in (.16, .20, .24, .26, .28)
                       if max(height + .001, env["min_layer"]) <= h <= env["max_layer"]), None)
        if higher and all(stock.get(f"{face}_shell_layers") is not None
                          and f"{face}_shell_thickness" in stock for face in ("top", "bottom")):
            self.beads.append({"layer_height": f"{higher:g}", **shell_layers(stock, higher)})
        if 0 < density < 100 and sparse.get("extrusion_s", 0) > tolerance:
            wider = round(min(1.25 * nozzle, sparse_width + .05), 2)
            if wider > sparse_width and wider > height:
                self.beads.append({"sparse_infill_line_width": f"{wider:g}"})
            if ("infill_combination" in stock and stock["infill_combination"] != "1"
                    and combination_eligible(height, nozzle)):
                self.beads.append({"infill_combination": "1"})

    def estimate_bead(self, parent, variant):
        settings = {**self.stock, **parent["recipe"].get("settings", {})}
        motion = parent.get("feature_motion", {})
        savings = 0.
        roles = {INNER: "inner_wall", SPARSE: "sparse_infill"}
        if "layer_height" in variant:
            for role in parent.get("volume_by_feature", {}):
                roles.setdefault(role, "")
        for role, prefix in roles.items():
            feature = motion.get(role, {})
            old_h = _first(settings, "layer_height")
            height = _first(variant, "layer_height", old_h)
            if old_h <= 0 or height <= 0:
                continue
            ratio = old_h / height
            if role == INNER and "wall_loops" in variant:
                ratio *= max(1., _first(variant, "wall_loops") - 1) / max(1., _first(settings, "wall_loops") - 1)
            old_w = _first(settings, f"{prefix}_line_width") or _first(settings, "line_width")
            width = _first(variant, f"{prefix}_line_width", old_w)
            if role == SPARSE and width > height and old_w > old_h:
                ratio *= bead_area(old_w, old_h) / bead_area(width, old_h)
            if role == SPARSE and variant.get("infill_combination") == "1":
                ratio /= 2
            seconds = feature.get("extrusion_s", 0)
            volume = parent.get("volume_by_feature", {}).get(role, 0)
            if "wall_loops" in variant and role == INNER and old_w > 0:
                volume *= ratio * height / old_h * width / old_w
            cap = self.env["nominal_flow"]
            minimum = volume / cap if cap > 0 else 0.
            savings += seconds - max(minimum, seconds * ratio)
        return savings

    def next(self, history, tried, key):
        control, stock = self.control, self.stock
        if not stock:
            return None
        options = []

        def add(group, settings, parent, estimate, reason, reference=None, *, volume_stage=None):
            if settings == parent["recipe"].get("settings", {}) or not any(
                    stock.get(k) != value for k, value in settings.items()):
                return
            if "infill_combination" in settings and settings["infill_combination"] == "1":
                height = _first(settings, "layer_height", _first(stock, "layer_height"))
                if not combination_eligible(height, _first(self.config, "nozzle_diameter")):
                    return
            recipe = {"settings": settings}
            if key(recipe) in tried:
                return
            if reference is None:
                reference = parent
            info = dict(parent_sha256=parent["sha256"], reference_sha256=reference["sha256"],
                        estimated_gain_s=round(estimate, 4), reason=reason)
            if volume_stage is not None:
                info["volume_stage"] = volume_stage
            options.append((group, recipe, info, estimate + control["replay_s"] - parent["replay_s"]))

        measurements = [r for r in history if r.get("construction_search")
                        and r.get("geometry_feasible") and r.get("feature_motion") and "score" in r]
        counts = sliced_families(history)
        sparse = control["feature_motion"].get(SPARSE, {})
        length = control.get("path_mm_by_feature", {}).get(SPARSE, 0)
        if self.dense:
            direction, gain = self.dense
            add("construction raster", direction, control, gain, "solid and surface raster chord length")
        for raster, cost in self.rasters:
            estimate = sparse.get("extrusion_s", 0) - cost * length
            add("construction raster", raster, control, estimate, "CAD chord length and planner time")
        for bead in self.beads:
            add("construction bead", bead, control, self.estimate_bead(control, bead),
                "estimated road count and volumetric limit")
        winners = sorted((r for r in measurements if r["recipe"].keys() <= {"settings"}),
                         key=lambda row: (-row["score"], row["sha256"]))
        references = {r["sha256"]: r for r in history if r.get("geometry_feasible") and "replay_s" in r}
        for parent in winners[:4]:
            settings = parent["recipe"].get("settings", {})
            note = parent["construction_search"]
            ref = note.get("reference_sha256", note.get("parent_sha256"))
            reference = references.get(ref, control)
            p_motion = parent["feature_motion"].get(SPARSE, {})
            if settings.keys() & RASTER_KEYS:
                match = volume_match(reference, parent)
                target = reference.get("volume_by_feature", {}).get(SPARSE, 0)
                vol = parent["volume_by_feature"].get(SPARSE, 0)
                density = _first(settings, "sparse_infill_density", _first(stock, "sparse_infill_density"))
                stage = parent["construction_search"].get("volume_stage", 0)
                context_matches = bead_context(settings, stock) == bead_context(
                    reference["recipe"].get("settings", {}), stock)
                if (context_matches and match and not match["matched"] and stage < 2
                        and parent["replay_s"] + control["tolerance_s"] < reference["replay_s"]):
                    prior = None
                    if stage:
                        orig_sha = parent["construction_search"]["parent_sha256"]
                        orig = next((r for r in measurements if r["sha256"] == orig_sha), None)
                        if orig:
                            prior = (_first(orig["recipe"]["settings"], "sparse_infill_density",
                                            _first(stock, "sparse_infill_density")),
                                     orig["volume_by_feature"].get(SPARSE, 0))
                    corrected = corrected_density(density, target, vol, prior, digits=self.density_digits)
                    if corrected and (stage == 0 or prior):
                        change = -p_motion.get("extrusion_s", 0) * (float(corrected[:-1]) / density - 1)
                        if parent["replay_s"] - change + control["tolerance_s"] < reference["replay_s"]:
                            add("construction volume match", {**settings, "sparse_infill_density": corrected},
                                parent, change, "measured sparse volume correction", reference,
                                volume_stage=stage + 1)
                for bead in self.beads:
                    combined = {**settings, **bead}
                    reference = topology_reference(combined, [control, *measurements], stock)
                    add("construction combined", combined, parent, self.estimate_bead(parent, bead),
                        "retain measured raster and change bead geometry", reference)
            elif settings.keys() & BEAD_KEYS and self.rasters:
                for raster, cost in self.rasters[:2]:
                    estimate = p_motion.get("extrusion_s", 0) - cost * parent["path_mm_by_feature"].get(SPARSE, 0)
                    add("construction combined", {**settings, **raster}, parent, estimate,
                        "retain measured bead geometry and change raster")
        for parent in winners[:4]:
            settings = parent["recipe"].get("settings", {})
            p_motion = parent["feature_motion"].get(SPARSE, {})
            density = _first(settings, "sparse_infill_density", _first(stock, "sparse_infill_density"))
            if (settings.keys() & RASTER_KEYS and 5 < density < 100
                    and "sparse_infill_density" not in settings
                    and parent.get("weakest_capacity_ratio") is not None):
                reduced = round(max(5, density - 2), self.density_digits or None)
                gain = p_motion.get("extrusion_s", 0) * (1 - reduced / density)
                if gain > parent["tolerance_s"]:
                    add("construction material tradeoff", {**settings, "sparse_infill_density": f"{reduced:g}%"},
                        parent, gain, "test a lower dose with measured capacity margin")
            for role, prefix in ((INNER, "inner_wall"), (SPARSE, "sparse_infill")):
                feature = parent["feature_motion"].get(role, {})
                k = f"{prefix}_acceleration"
                current = (_sparse_acceleration({**self.config, **settings}) if role == SPARSE
                           else _first(self.config, k) or _first(self.config, "default_acceleration"))
                proposed = int(min(self.env["acceleration"], current * 1.25)) if current > 0 else 0
                if k in self.config and k not in settings and current > 0 and proposed > current:
                    gain = feature.get("acceleration_s", 0) * (1 - math.sqrt(current / proposed))
                    if gain > parent["tolerance_s"]:
                        add("construction motion", {**settings, k: str(proposed)}, parent, gain,
                            "measured acceleration headroom within machine envelope")
        if not options:
            return None
        # Density correction before the first combination keeps an underfilled raster
        # from driving the joint trial when its native parent has lost capacity.
        corrections = [o for o in options if o[0] == "construction volume match"]
        combined_opening = ("construction combined" not in counts
                            and {"construction raster", "construction bead"} <= counts)
        if combined_opening and corrections and "construction volume match" not in counts:
            return max(corrections, key=lambda o: o[3])[:3]
        for group in ("construction raster", "construction bead", "construction combined"):
            opening = [o for o in options if o[0] == group]
            if opening and group not in counts:
                if group == "construction combined":
                    if len(counts) < 2:
                        continue
                return max(opening, key=lambda o: o[3])[:3]
        if corrections and "construction volume match" not in counts:
            return max(corrections, key=lambda o: o[3])[:3]
        if sum(bool(r.get("construction_search")) for r in history) % 4 == 3:
            used = {(r["family"], r["recipe"].get("settings", {}).get("sparse_infill_pattern")) for r in history}
            unseen = [o for o in options if (o[0], o[1]["settings"].get("sparse_infill_pattern")) not in used]
            if unseen:
                return max(unseen, key=lambda o: o[3])[:3]
        best = max(options, key=lambda o: o[3])
        if best[3] > control["tolerance_s"]:
            return best[:3]
        return None
