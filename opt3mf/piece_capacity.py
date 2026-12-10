import hashlib
import io
import math
from copy import copy

from .runtime import count, cpu_pool, run_stats
from . import geometry
from .gcode import ARC_CHORD_MM, Analysis, _tool_setting, deposition_digest, extrusion_width, road_z
from .geometry_checks import mesh_identity, plate_offset
from .quality import (
    BottomShell, _point_segment, air_regression, bottom_shell_defect, measure, score, shell_regression,
)
from .section_scoring import IDENTITY, PART, mat_vec as _unrotate, prepare_load_cases, section_proxies

SUPPORT = {"Support", "Support interface", "Support transition", "Support ironing"}


def _pos_finite(v):
    return v is not None and math.isfinite(v) and v > 0


def _extrusion_issue(gcode, roles):
    if any(gcode.features[f] in roles for f in gcode.uncertain_extrusion_features):
        return "uncertain part or support deposition"
    if any(gcode.features[f] in roles and _tool_setting(gcode.config, "filament_diameter", t, 0) <= 0
           for f, t in gcode.extrusion_mm_by_feature_tool):
        return "missing filament diameter for deposited roads"


def placements(project, plate):
    ids = [o["id"] for o in project.objects_on_plate(plate)]
    meshes = [(oid, m) for oid, m in geometry.iter_placement_triangles(io.BytesIO(project.data)) if oid in ids]
    if (not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(oid for oid, _ in meshes)
            or project.has_shared_objects_across_plates(plate)):
        raise ValueError("requires unique printable placements exclusive to this plate")
    return dict(meshes)


def require_separation(boxes):
    for oid, (l, r, b, t) in boxes.items():
        if any(other != oid and l <= u and x <= r and b <= v and y <= t for other, (x, u, y, v) in boxes.items()):
            raise ValueError("overlapping placement footprints")


def placement_labels(project, plate, ids):
    from .sliced_package import _plate
    if (root := project._root()) is None:
        return {}
    tags = [(m.get("identify_id"), m.get("object_id"))
            for node in _plate(root, "plater_id", plate).findall("model_instance")
            for m in ({item.get("key"): item.get("value") for item in node.findall("metadata")},)]
    if (len(tags) != len(ids) or {oid for _, oid in tags} != set(ids)
            or any(not lbl or not lbl.isdecimal() for lbl, _ in tags) or len({lbl for lbl, _ in tags}) != len(tags)):
        return {}
    return dict(tags)


def split_roads(gcode, boxes, offset, labels=None, *, relevant=PART | SUPPORT):
    if issue := _extrusion_issue(gcode, relevant):
        raise ValueError(issue)
    stats = run_stats.get()
    ownership = (tuple(sorted(boxes.items())), tuple(offset[:2]), tuple(sorted((labels or {}).items())))
    if stats is not None and (previous := stats.get("road_ownership")) is not None:
        source, identity, roles, groups = previous
        if source is gcode and ownership == identity and relevant <= roles:
            count("road_ownership_hits")
            if relevant == roles:
                return groups
            ids = {i for i, role in enumerate(gcode.features) if role in relevant}
            return {oid: [i for i in roads if gcode.feat[i] in ids] for oid, roads in groups.items()}
    try:
        require_separation(boxes)
        overlapping = False
    except ValueError:
        if not labels or len(labels) != len(boxes) or set(labels.values()) != set(boxes):
            raise
        overlapping = True
    groups, spans = {oid: [] for oid in boxes}, iter(gcode.object_spans if labels else ())
    span = next(spans, None)
    dx, dy = offset[:2]
    for i, feature in enumerate(gcode.feat):
        if (role := gcode.features[feature]) not in relevant:
            continue
        if not _pos_finite(radius := extrusion_width(gcode, i) / 2):
            raise ValueError("missing bead width for ownership")
        x, u = gcode.x0[i] + dx, gcode.x1[i] + dx
        y, v = gcode.y0[i] + dy, gcode.y1[i] + dy
        if u < x:
            x, u = u, x
        if v < y:
            y, v = v, y
        while span and i >= span[1]:
            span = next(spans, None)
        label = span[2] if span and i >= span[0] else None
        if label is None and overlapping:
            raise ValueError(f"unlabeled deposited road {i} on overlapping placements")
        if label is not None and label not in labels:
            raise ValueError(f"unknown native object label {label} for deposited road {i}")
        native = labels[label] if label is not None else None
        if native is not None:
            left, right, front, back = boxes[native]
            if role in SUPPORT or (left - radius <= x <= u <= right + radius
                                   and front - radius <= y <= v <= back + radius):
                groups[native].append(i)
                continue
        swept = radius + ARC_CHORD_MM
        owners = [oid for oid, (l, r, b, t) in boxes.items()
                  if x - swept <= r and u + swept >= l and y - swept <= t and v + swept >= b]
        if native in owners:
            owners = [native]
        if len(owners) != 1 or (native is not None and owners[0] != native):
            raise ValueError(f"ambiguous deposited road {i} (placements: {', '.join(owners) or 'none'})")
        left, right, front, back = boxes[owners[0]]
        if not (left - radius <= x <= u <= right + radius and front - radius <= y <= v <= back + radius):
            raise ValueError(f"deposited road {i} leaves the footprint of placement {owners[0]}")
        groups[owners[0]].append(i)
    if stats is not None:
        stats["road_ownership"] = gcode, ownership, relevant, groups
    return groups


def _loop_owners(point, rings):
    """Bodies whose section loops contain `point` (even-odd rule, 0.1 µm edge tolerance)."""
    return [idx for idx, body_rings in enumerate(rings) if sum(
        geometry._inside_ring(point, r) or any(_point_segment(*point, *a, *b) < 1e-4 for a, b in zip(r, r[1:] + r[:1]))
        for r in body_rings) % 2]


def attribute_body_roads(gcode, bodies, offset=(0, 0, 0), rotation=IDENTITY):
    """Assign each part-deposition road to exactly one disconnected body."""
    inv, rings, groups, (ox, oy, oz) = tuple(zip(*rotation)), {}, {}, offset
    slices = lambda z: [rings[k] if (k := (idx, round(z, 3))) in rings else rings.setdefault(k, geometry._slice_loops(b, z))
                        for idx, b in enumerate(bodies)]
    for i, feature in enumerate(gcode.feat):
        if gcode.features[feature] not in PART:
            continue
        lo, hi = road_z(gcode, i)
        x0, y0, x1, y1 = gcode.x0[i], gcode.y0[i], gcode.x1[i], gcode.y1[i]
        owners = set.intersection(*(
            {o for z in ((lo + hi) / 2, lo - (gcode.height[i] or 0))
             for px, py, pz in (_unrotate(inv, (x + ox, y + oy, z + oz)),)
             for o in _loop_owners((px, py), slices(pz))}
            for x, y in (((x0 + x1) / 2, (y0 + y1) / 2), (x0, y0), (x1, y1))
        ))
        if len(owners) != 1:
            raise ValueError(f"ambiguous deposited road {i} (bodies: {', '.join(map(str, sorted(owners))) or 'none'})")
        groups.setdefault(next(iter(owners)), []).append(i)
    return groups


def _view(gcode, rows):
    result = Analysis()
    result.config, result.features, result.layers = gcode.config, gcode.features, gcode.layers
    breaks = [j for j in range(1, len(rows)) if rows[j] != rows[j - 1] + 1]
    spans = [slice(rows[a], rows[b - 1] + 1) for a, b in zip([0, *breaks], [*breaks, len(rows)])] if rows else []
    result.source_spans = spans
    for field in ("x0", "x1", "y0", "y1", "z0", "z1", "width", "height", "volume", "time", "feat", "layer", "path_length_xy"):
        src, dst = getattr(gcode, field), getattr(result, field)
        for span in spans:
            dst.extend(src[span])
    result.free_strands = {j for j, i in enumerate(rows) if i in gcode.free_strands}
    return result


def _mesh_spans(mesh):
    spans = {a: max(v) - min(v) for a, v in zip("xyz", zip(*(p for t in mesh for p in t)))} if mesh else {}
    return spans if len(spans) == 3 and all(v > 0 for v in spans.values()) else {"x": 0.0, "y": 0.0, "z": 0.0}


def prepare_body_loads(declaration, input_sha, oid, mesh, *, allow_components=False):
    """Prepare load cases for a mesh, splitting disconnected bodies when requested."""
    if allow_components and len(parts := geometry.disconnected_bodies(mesh)) > 1:
        if declaration.exists():
            cases, source = prepare_load_cases(declaration, input_sha, _mesh_spans(mesh), mesh=mesh)
            return cases, source, {"bodies": parts, "cases": None, "status": "load declaration requires explicit per-piece ownership"}
        per_body = [prepare_load_cases(declaration, input_sha, _mesh_spans(b), mesh=b) for b in parts]
        body_cases = [[{**c, "component": f"{oid}~{i}"} for c in cs] for i, (cs, _) in enumerate(per_body)]
        return [c for bc in body_cases for c in bc], per_body[0][1], {"bodies": parts, "cases": body_cases, "status": "measured"}
    return (*prepare_load_cases(declaration, input_sha, _mesh_spans(mesh), mesh=mesh), None)


def measure_body_sections(gcode, cases, rotation, offset, *, components=None, section_cache=None,
                          fingerprint=None, hit_event=None):
    """Measure section proxies for one placement (single body or disconnected components)."""
    from .runtime import count as count_event

    sig = (deposition_digest(gcode) if fingerprint is None else fingerprint, tuple(map(tuple, rotation)), tuple(offset))
    if section_cache is not None and sig in section_cache:
        if hit_event:
            count_event(hit_event)
        return section_cache[sig]
    if components and len(components["bodies"]) > 1:
        bodies, body_cases = components["bodies"], components["cases"]
        comp_cap = {"components": sorted({c["component"] for bc in body_cases for c in bc}) if body_cases else [],
                    "status": components["status"]}
        sections = [None] * len(cases)
        if body_cases is not None:
            try:
                groups = attribute_body_roads(gcode, bodies, tuple(offset), rotation)
            except ValueError as exc:
                comp_cap["status"] = f"unattributable deposition: {exc}"
            else:
                comp_cap.update(status="measured", attributed_roads={str(i): len(r) for i, r in sorted(groups.items())})
                sections = [v for i, bc in enumerate(body_cases)
                            for v in section_proxies(_view(gcode, groups.get(i, [])), bc, rotation, offset)]
        out = (sections, comp_cap)
    else:
        out = (section_proxies(gcode, cases, rotation, offset), None)
    if section_cache is not None:
        section_cache[sig] = out
    return out


def capacity_ratios(oid, reference, sections, floor=0.995):
    ratios = [v / s if _pos_finite(s) and v is not None and math.isfinite(v) else None
              for s, v in zip(reference, sections, strict=True)]
    if floor is not None and any(_pos_finite(s) and (r is None or r < floor) for s, r in zip(reference, ratios)):
        raise ValueError(f"placement {oid} lost comparable load-path capacity")
    return ratios


def _placement_measurement(view, cases, pose, shift, depth, need_sections, need_quality):
    sections = section_proxies(view, cases, pose, shift) if need_sections else None
    quality = measure(view, shell_depth_mm=depth) if need_quality else None
    return sections, quality


def comparison(project, input_sha, plate, baseline, depth, *, baseline_memo=None):
    stock = {} if baseline_memo is None else baseline_memo.setdefault((project, baseline, plate, depth), {})
    meshes = stock["meshes"] if "meshes" in stock else stock.setdefault("meshes", placements(project, plate))
    declaration = project.path.with_suffix(".loads.json")
    if declaration.exists():
        raise ValueError("multi-piece load declarations require explicit per-piece ownership")
    cases = {oid: prepare_load_cases(declaration, input_sha, _mesh_spans(m), mesh=m)[0] for oid, m in meshes.items()}
    minimums = {oid: {f: float(project._setting_text(project.settings_snapshot(oid).get(f"{f}_shell_thickness")) or 0)
                      for f in ("top", "bottom")} for oid in meshes}
    mesh_boxes = {oid: geometry.compute_footprint(m) for oid, m in meshes.items()}
    model_ids = {}
    baseline_geometry = (mesh_identity(project, plate, model_ids)
                         if hasattr(project, "sha256") and hasattr(project, "info") else None)
    sections_by_geom, shell_defects, stock_shells = {}, {}, {}
    quality_by_replay = stock.setdefault("quality_by_replay", {})

    # Keep one set of views across comparators that share this mesh and baseline.
    recent = stock.setdefault("road_views", {})

    def measurements(state, gcode, rotation=None, target=None, *, stock=None):
        signatures = {}
        if stock is not None and "views" in stock:
            (offset, views), current = stock["views"], meshes
        else:
            same_model = (state is project or
                          (baseline_geometry is not None and hasattr(state, "sha256")
                           and not state.has_shared_objects_across_plates(plate)
                           and mesh_identity(state, plate, model_ids) == baseline_geometry))
            current = meshes if same_model else placements(state, plate)
            if current.keys() != meshes.keys():
                raise ValueError("printable placements changed")
            offset = (*plate_offset(state, plate, gcode), 0)
            labels = placement_labels(state, plate, current) if getattr(gcode, "object_spans", ()) else None
            boxes = mesh_boxes if current is meshes else {oid: geometry.compute_footprint(m) for oid, m in current.items()}
            key = None
            if same_model and baseline_geometry is not None:
                if issue := _extrusion_issue(gcode, PART | SUPPORT):
                    raise ValueError(issue)
                key = (deposition_digest(gcode), hashlib.sha256(gcode.width).digest(), offset,
                       tuple(gcode.object_spans), tuple(sorted((labels or {}).items())))
            if key is not None and key == recent.get("key"):
                signatures = recent["signatures"]
                views = {}
                for oid, template in recent["views"].items():
                    view = views[oid] = copy(template)
                    view.config, view.features, view.layers = gcode.config, gcode.features, gcode.layers
                    view.time = gcode.time[:0]
                    for span in template.source_spans:
                        view.time.extend(gcode.time[span])
            else:
                groups = split_roads(gcode, boxes, offset, labels)
                views = {oid: _view(gcode, rows) for oid, rows in groups.items()}
                if key is not None:
                    recent.update(key=key, views=views, signatures=signatures)
            if stock is not None:
                stock["views"] = offset, views
        result, prepared = {}, []
        pool = cpu_pool.get()
        for oid, view in views.items():
            moved = rotation is not None and oid == target
            pose = (rotation or IDENTITY) if moved else IDENTITY
            shift = tuple(d + a - b for d, a, b in zip(offset, geometry.mat_vec(pose, meshes[oid][0][0]), current[oid][0][0])) if moved else offset
            if not any(view.features[f] in PART for f in view.feat):
                raise ValueError(f"no part deposition for placement {oid}")
            if oid not in signatures:
                signatures[oid] = deposition_digest(view), hashlib.sha256(view.width).digest()
            sig = (oid, *signatures[oid], pose, shift)
            # Quality depends on geometry, widths, layers and features (all in sig's
            # deposition digest) plus seam count -- never on timing.
            qkey = (*sig, len(getattr(view, "seam_x", ())))
            if stock is not None and oid in stock.get("sections", {}):
                sections_by_geom[sig] = stock["sections"][oid]
            need_sections = sig not in sections_by_geom
            need_quality = qkey not in quality_by_replay
            future = (pool.submit(_placement_measurement, view, cases.get(oid, ()), pose, shift,
                                  depth, need_sections, need_quality)
                      if pool is not None and (need_sections or need_quality) else None)
            prepared.append((oid, view, pose, shift, sig, qkey, future))
        for oid, view, pose, shift, sig, qkey, future in prepared:
            if future is not None:
                sections, measured = future.result()
                if sections is not None:
                    sections_by_geom[sig] = sections
                if measured is not None:
                    quality_by_replay[qkey] = measured
            if sig not in sections_by_geom:
                sections_by_geom[sig] = section_proxies(view, cases[oid], pose, shift)
            sections = sections_by_geom.get(sig)
            if stock is not None:
                stock.setdefault("sections", {})[oid] = sections
            if qkey not in quality_by_replay:
                quality_by_replay[qkey] = measure(view, shell_depth_mm=depth)
            result[oid] = sections, quality_by_replay[qkey], view, offset[:2], sig
        return result

    reference = measurements(project, baseline, stock=stock if baseline_memo is not None else None)

    def compare(state, gcode, rotation=None, target=None):
        records, worst, failures = {}, [], []
        pieces = (reference if state is project and gcode is baseline and rotation is None
                  else measurements(state, gcode, rotation, target))
        quality_evidence = {}
        for oid, (_, quality, view, offset, sig) in pieces.items():
            _, base_q, stock_view, stock_offset, stock_sig = reference[oid]
            check_bottom = rotation is None and minimums[oid]["bottom"] > 0
            failure = shell_regression({"top": base_q.get("top")} if check_bottom else base_q, quality, minimums[oid])
            defect = None
            if check_bottom and sig != stock_sig:
                skey = sig, offset, str(view.config.get("nozzle_diameter"))
                if skey not in shell_defects:
                    minimum = minimums[oid]["bottom"]
                    ref = stock_shells[oid] if oid in stock_shells else stock_shells.setdefault(oid, BottomShell(stock_view, minimum, stock_offset))
                    shell_defects[skey] = bottom_shell_defect(stock_view, view, minimum, offsets=(stock_offset, offset), reference=ref)
                defect = shell_defects[skey]
            air_failure = air_regression(base_q["air"], quality["air"], reoriented=rotation is not None and oid == target)
            rated = score(quality, base_q)
            hard_failure = failure or air_failure or (None if rated else "no comparable quality score")
            if rejection := hard_failure or (defect and defect["message"]):
                failures.append(f"placement {oid}: {rejection}")
            worst.append(rated["worst"] if rated else None)
            quality_evidence[oid] = worst[-1], defect, hard_failure, air_failure
        worst = min(worst) if worst and None not in worst else None
        for oid, (rating, defect, hard_failure, air_failure) in quality_evidence.items():
            sections, quality, view, _, sig = pieces[oid]
            before, base_q = reference[oid][:2]
            if sections is None:
                sections = sections_by_geom[sig] = section_proxies(view, cases[oid], *sig[-2:])
            ratios = capacity_ratios(oid, before, sections, None)
            missing = [i for i, (s, r) in enumerate(zip(before, ratios)) if s is not None and s > 0 and r is None]
            ratio = None if missing else min((r for r in ratios if r is not None), default=None)
            records[oid] = dict(
                capacity_ratios=ratios, weakest_capacity_ratio=ratio, load_cases=cases[oid], load_source="assumed",
                baseline_sections=before, sections=sections, quality_worst=rating,
                unknown_cases=[i for i, r in enumerate(ratios) if r is None], missing_comparable_cases=missing,
                shell_minimums_mm=minimums[oid], bottom_defect=defect,
                shell_coverage={f: {"baseline": base_q.get(f), "candidate": quality.get(f)} for f in ("top", "bottom")},
                quality_rejection=hard_failure, air_regression=air_failure,
            )
            first_layers, volume, seconds = {}, {}, {}
            for i, layer in enumerate(view.layer):
                role = view.features[view.feat[i]]
                volume[role] = volume.get(role, 0.0) + view.volume[i]
                seconds[role] = seconds.get(role, 0.0) + view.time[i]
                if role in PART and (layer in first_layers or len(first_layers) < 4):
                    first_layers[layer] = first_layers.get(layer, 0.0) + view.time[i]
            records[oid].update(deposited_volume_mm3=volume, deposition_s=sum(seconds.values()),
                                deposition_s_by_feature=seconds, deposition_sha256=sig[1],
                                bottom_layer_s=sum(first_layers.values()) / max(len(first_layers), 1))
        unknown = [oid for oid, row in records.items() if row["weakest_capacity_ratio"] is None]
        limiting = None if unknown else min(records, key=lambda oid: records[oid]["weakest_capacity_ratio"])
        ratio = None if limiting is None else records[limiting]["weakest_capacity_ratio"]
        result = dict(deposited_capacity_pct=None if ratio is None else 100 * ratio, quality_worst=worst,
                      deposited_capacity=dict(by_object=records, limiting_object=limiting,
                                              unknown_placements=unknown, weakest_capacity_ratio=ratio),
                      piece_quality_rejections=failures)
        gcode.placement_road_spans = {oid: piece[2].source_spans for oid, piece in pieces.items()}
        return result

    return compare, None




