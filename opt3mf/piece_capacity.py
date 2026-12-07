import hashlib
import io
import math
from copy import copy

from .runtime import count, cpu_pool, run_stats
from . import geometry
from .gcode import ARC_CHORD_MM, Analysis, _tool_setting, deposition_digest, extrusion_width, road_z
from .geometry_checks import mesh_identity, plate_offset
from .quality import (
    BottomShell, _point_segment, air_regression, bottom_shell_defect, measure, retime_quality, score, shell_regression,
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


def single_capacity(project, input_sha, plate, result, replay, *, report_bending=False):
    from types import SimpleNamespace
    from .runtime import count as count_event, key, placement_offset, read_json_cache, write_json_cache

    try:
        placed = placements(project, plate)
    except ValueError:
        placed = {}
    if len(placed) != 1 or result.gcode_path is None:
        return None, {"unavailable": "requires one attributable printable placement" if len(placed) != 1 else "missing baseline G-code"}
    ((oid, mesh),), sections = placed.items(), {}
    cases, source, _ = prepare_body_loads(project.path.with_suffix(".loads.json"), input_sha, oid, mesh)
    bending = report_bending and source == "declared" and all(c["kind"] == "bending" for c in cases)

    def valid_series(series):
        try:
            return (isinstance(series, list) and len(series) == len(cases)
                    and all(v is None or (type(v) in (int, float) and math.isfinite(v)) for v in series))
        except OverflowError:
            return False

    def measure_sections(state, gcode, rotation=None, *, cache_path=None, cache_key=None):
        if _extrusion_issue(gcode, PART):
            return [None] * len(cases), None
        try:
            offset = placement_offset(state, plate, gcode, oid=oid, rotation=rotation, mesh=mesh)
        except ValueError:
            return [None] * len(cases), None
        rotation = rotation or IDENTITY
        sig = (deposition_digest(gcode), tuple(map(tuple, rotation)), offset)
        if sig in sections:
            count_event("replayed_section_hits")
        else:
            compliance = [] if bending else None
            try:
                values = section_proxies(gcode, cases, rotation, offset, bending_compliance=compliance)
            except ValueError:
                return [None] * len(cases), None
            sections[sig] = values, compliance
        values, compliance = sections[sig]
        if cache_path is not None and valid_series(values) and (compliance is None or valid_series(compliance)):
            write_json_cache(cache_path, {"key": cache_key, "sections": sections[sig]}, allow_nan=False)
        return values, compliance

    reference, base_compliance = measure_sections(project, replay(result.gcode_path))
    stiffness_available = bool(base_compliance and all(_pos_finite(v) for v in base_compliance))
    measured = [i for i, v in enumerate(reference) if _pos_finite(v)]
    evidence = {"load_source": source, "load_cases": cases, "baseline_sections": reference}
    if not measured or (source == "declared" and len(measured) != len(cases)):
        return None, {**evidence, "unavailable": "no comparable deposited baseline for the requested loads"}
    if stiffness_available:
        evidence["baseline_bending_compliance"] = base_compliance

    load_key = key([cases, bending])

    def score_capacity(state, gcode=None, rotation=None, *, summary=None, replay_path=None, cached_slice=None):
        hit = None
        cache_path = cache_key = None
        if plate > 1 and cached_slice is not None and rotation is None:
            path, project_sha, gcode_sha = cached_slice
            if project_sha == state.sha256 and gcode_sha:
                cache_path = path
                cache_key = key([plate, project_sha, gcode_sha, load_key])

                def read_sections(record):
                    if record["key"] != cache_key:
                        return None
                    values, compliance = record["sections"]

                    if valid_series(values) and (valid_series(compliance) if bending else compliance is None):
                        return values, compliance
                    return None

                hit = read_json_cache(cache_path, read_sections, hit_event="persisted_section_hits")
        # Later plates need replayed roads to validate the bed before resolving the grid offset.
        if summary is not None and plate == 1:
            try:
                offset = (*plate_offset(state, plate, SimpleNamespace(config=summary["diagnostics"]["config"])), 0)
                hit = sections.get((summary["deposition_digest"], tuple(map(tuple, rotation or IDENTITY)), offset))
            except ValueError:
                hit = None
            if hit is not None:
                count_event("summary_section_hits")
        if hit is None and gcode is None:
            gcode = replay_path()
        values, compliance = (measure_sections(state, gcode, rotation, cache_path=cache_path, cache_key=cache_key)
                              if hit is None else hit)
        ratios = capacity_ratios(oid, reference, values, floor=None)
        weakest = min(ratios[i] for i in measured) if all(ratios[i] is not None for i in measured) else None
        capacity_pct = None if weakest is None else 100 * weakest
        metrics = {"deposited_capacity_pct": capacity_pct,
                   "deposited_capacity": {**evidence, "sections": values, "capacity_ratios": ratios,
                                          "weakest_capacity_ratio": weakest}}
        if stiffness_available:
            stiffness = (100 * min(b / v for b, v in zip(base_compliance, compliance, strict=True))
                         if compliance and all(_pos_finite(v) for v in compliance) else None)
            metrics.update(bending_stiffness_pct=stiffness,
                           balanced_structure_pct=capacity_pct if stiffness is None else stiffness)
            metrics["deposited_capacity"]["bending_compliance"] = compliance
        return metrics

    return score_capacity, {**evidence, "sections": reference,
                            "capacity_ratios": [1.0 if i in measured else None for i in range(len(cases))],
                            "weakest_capacity_ratio": 1.0}


def capacity_ratios(oid, reference, sections, floor=0.995):
    ratios = [v / s if _pos_finite(s) and v is not None and math.isfinite(v) else None
              for s, v in zip(reference, sections, strict=True)]
    if floor is not None and any(_pos_finite(s) and (r is None or r < floor) for s, r in zip(reference, ratios)):
        raise ValueError(f"placement {oid} lost comparable load-path capacity")
    return ratios


def _placement_measurement(view, cases, pose, shift, depth, need_sections, need_quality):
    sections = section_proxies(view, cases, pose, shift) if need_sections else None
    classification = {}
    quality = measure(view, shell_depth_mm=depth, classification=classification) if need_quality else None
    return sections, quality, classification


def comparison(project, input_sha, plate, baseline, depth, *, quality_only=False, capacity_floor=0.995,
               quality_floor=92, verify_mesh=False, geometry_check=None, measure_only=False, defer_baseline=False,
               baseline_memo=None, translated=False, defer_baseline_geometry=False, diagnose_bottom=False):
    stock = {} if baseline_memo is None else baseline_memo.setdefault((project, baseline, plate, depth), {})
    meshes = stock["meshes"] if "meshes" in stock else stock.setdefault("meshes", placements(project, plate))
    declaration = project.path.with_suffix(".loads.json")
    if not quality_only and declaration.exists():
        raise ValueError("multi-piece load declarations require explicit per-piece ownership")
    cases = {} if quality_only else {oid: prepare_load_cases(declaration, input_sha, _mesh_spans(m), mesh=m)[0] for oid, m in meshes.items()}
    minimums = {oid: {f: float(project._setting_text(project.settings_snapshot(oid).get(f"{f}_shell_thickness")) or 0)
                      for f in ("top", "bottom")} for oid in meshes}
    mesh_boxes = {oid: geometry.compute_footprint(m) for oid, m in meshes.items()}
    model_ids = {}
    baseline_geometry = (mesh_identity(project, plate, model_ids)
                         if hasattr(project, "sha256") and hasattr(project, "info") else None)
    sections_by_geom, shell_defects, stock_shells = {}, {}, {}
    quality_by_replay = stock.setdefault("quality_by_replay", {})
    stock_cls = stock.setdefault("quality_classification", {})

    # Keep one set of views across comparators that share this mesh and baseline.
    recent = stock.setdefault("road_views", {})

    def measurements(state, gcode, rotation=None, target=None, *, stock=None, capacity_only=False, defer_sections=False):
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
                try:
                    groups = split_roads(gcode, boxes, offset, labels)
                except ValueError:
                    if capacity_only and not _extrusion_issue(gcode, PART | SUPPORT):
                        return None
                    raise
                views = {oid: _view(gcode, rows) for oid, rows in groups.items()}
                if key is not None:
                    recent.update(key=key, views=views, signatures=signatures)
            if stock is not None:
                stock["views"] = offset, views
        result, prepared = {}, []
        pool = cpu_pool.get()
        for oid, view in views.items():
            moved = translated or (rotation is not None and oid == target)
            pose = (rotation or IDENTITY) if moved else IDENTITY
            shift = tuple(d + a - b for d, a, b in zip(offset, geometry.mat_vec(pose, meshes[oid][0][0]), current[oid][0][0])) if moved else offset
            if not any(view.features[f] in PART for f in view.feat):
                raise ValueError(f"no part deposition for placement {oid}")
            if oid not in signatures:
                signatures[oid] = deposition_digest(view), hashlib.sha256(view.width).digest()
            sig = (oid, *signatures[oid], pose, shift)
            rkey = sig, hashlib.sha256(view.time).digest()
            if stock is not None and not quality_only and oid in stock.get("sections", {}):
                sections_by_geom[sig] = stock["sections"][oid]
            need_sections = sig not in sections_by_geom and not (quality_only or defer_sections)
            need_quality = rkey not in quality_by_replay and sig not in stock_cls
            future = (pool.submit(_placement_measurement, view, cases.get(oid, ()), pose, shift,
                                  depth, need_sections, need_quality)
                      if pool is not None and (need_sections or need_quality) else None)
            prepared.append((oid, view, pose, shift, sig, rkey, future))
        for oid, view, pose, shift, sig, rkey, future in prepared:
            if future is not None:
                sections, measured, cls = future.result()
                if sections is not None:
                    sections_by_geom[sig] = sections
                if measured is not None:
                    quality_by_replay[rkey] = measured
                    stock_cls[sig] = measured, cls
            if sig not in sections_by_geom and not defer_sections:
                sections_by_geom[sig] = () if quality_only else section_proxies(view, cases[oid], pose, shift)
            sections = sections_by_geom.get(sig)
            if stock is not None and not quality_only:
                stock.setdefault("sections", {})[oid] = sections
            if rkey not in quality_by_replay:
                if sig in stock_cls:
                    quality_by_replay[rkey] = retime_quality(*stock_cls[sig], view.time)
                else:
                    cls = {}
                    measured = measure(view, shell_depth_mm=depth, classification=cls)
                    stock_cls[sig] = measured, cls
                    quality_by_replay[rkey] = measured
            result[oid] = sections, quality_by_replay[rkey], view, (shift[:2] if translated else offset[:2]), sig
        return result

    reference = measurements(project, baseline, stock=stock if baseline_memo is not None else None)
    if not measure_only and not quality_only and (bad := next((o for o, (vs, *_) in reference.items() if not any(_pos_finite(v) for v in vs)), None)):
        raise ValueError(f"no comparable baseline for placement {bad}")

    def compare(state, gcode, rotation=None, target=None, *, capacity_only=False, minimum_quality=None):
        defer_sections = not quality_only and (minimum_quality is not None or not measure_only)
        records, worst, failures = {}, [], []
        pieces = (reference if state is project and gcode is baseline and rotation is None
                  else measurements(state, gcode, rotation, target, capacity_only=capacity_only, defer_sections=defer_sections))
        if pieces is None:
            return {"deposited_capacity_pct": None}
        quality_evidence = {}
        for oid, (_, quality, view, offset, sig) in pieces.items():
            _, base_q, stock_view, stock_offset, stock_sig = reference[oid]
            check_bottom = (verify_mesh or diagnose_bottom) and rotation is None and minimums[oid]["bottom"] > 0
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
            if not measure_only and (rejection or (not (quality_only or capacity_only) and rated["worst"] < quality_floor)):
                raise ValueError(failures[-1] if rejection else f"placement {oid}: below quality floor {quality_floor:g}")
            worst.append(rated["worst"] if rated else None)
            if quality_only:
                records[oid] = worst[-1]; continue
            quality_evidence[oid] = worst[-1], defect, hard_failure, air_failure
        worst = min(worst) if worst and None not in worst else None
        if minimum_quality is not None:
            if failures:
                raise ValueError("; ".join(failures))
            if worst is None or not math.isfinite(worst) or worst < minimum_quality:
                raise ValueError("per-placement quality below goal floor or unknown")
        pool = cpu_pool.get()
        pending = {oid: pool.submit(section_proxies, view, cases[oid], *sig[-2:])
                   for oid, (sections, _, view, _, sig) in pieces.items()
                   if defer_sections and pool is not None and sections is None}
        for oid, (rating, defect, hard_failure, air_failure) in quality_evidence.items():
            sections, quality, view, _, sig = pieces[oid]
            before, base_q = reference[oid][:2]
            if sections is None:
                sections = sections_by_geom[sig] = (pending[oid].result() if oid in pending
                                                    else section_proxies(view, cases[oid], *sig[-2:]))
            ratios = capacity_ratios(oid, before, sections, None if measure_only or capacity_only else capacity_floor)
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
            if measure_only:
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
        if quality_only:
            result = dict(quality_worst=worst, balanced_piece_quality=records, piece_quality_rejections=failures)
        else:
            unknown = [oid for oid, row in records.items() if row["weakest_capacity_ratio"] is None]
            limiting = None if unknown else min(records, key=lambda oid: records[oid]["weakest_capacity_ratio"])
            ratio = None if limiting is None else records[limiting]["weakest_capacity_ratio"]
            result = dict(deposited_capacity_pct=None if ratio is None else 100 * ratio, quality_worst=worst,
                          deposited_capacity=dict(by_object=records, limiting_object=limiting,
                                                  unknown_placements=unknown, weakest_capacity_ratio=ratio),
                          piece_quality_rejections=failures)
        if verify_mesh and not (defer_baseline_geometry and state is project and gcode is baseline):
            from .geometry_checks import check_geometry
            evidence = (geometry_check or check_geometry)(state, plate, gcode)
            closed = evidence.get("closed_sections_by_object", {})
            if set(closed) != set(records) or not all(closed.values()):
                raise ValueError("missing closed mesh sections for one or more placements" if set(closed) != set(records)
                                 else "one or more placements lack a closed mesh section")
            result["piece_geometry"] = evidence
        if measure_only:
            gcode.placement_road_spans = {oid: piece[2].source_spans for oid, piece in pieces.items()}
        return result

    return compare, None if quality_only or defer_baseline else compare(project, baseline)


def rank_pieces(candidates, *, require_stock_gain=True):
    """Rank comparable placements weakest first, normally requiring a stock gain."""
    pool = [(c, sorted(ratios)) for c in candidates
            if (ratios := [p.get("weakest_capacity_ratio")
                           for p in ((c.get("deposited_capacity") or {}).get("by_object") or {}).values()])
            and all(_pos_finite(r) for r in ratios)
            and (not require_stock_gain or (min(ratios) >= 1 and max(ratios) > 1.005))]
    if not pool:
        return None
    for i in range(min(len(r) for _, r in pool)):
        best = max(r[i] for _, r in pool)
        pool = [(c, r) for c, r in pool if r[i] >= best - 0.005]
    return min((c for c, _ in pool), key=lambda c: (c["time_s"], c["grams"], c["effective_recipe_sha256"]))


def verify_pieces(candidates, stock, available_slots, verify):
    # Leave a slice for stock if the next winner fails verification.
    remaining, failures = list(candidates), []
    while available_slots() > 0:
        winner = rank_pieces(remaining)
        if winner is None or (failures and available_slots() <= 1):
            staged = verify(stock)
            staged[1]["stock_retained_reason"] = "; ".join(failures) or "no qualifying modeled capacity gain"
            print("  Strong stock retained.")
            return staged
        remaining = [c for c in remaining if c is not winner]
        try:
            staged = verify(winner)
            if failures:
                staged[1]["strong_fresh_rejections"] = failures
            return staged
        except (ValueError, RuntimeError, OSError) as exc:
            failures.append(str(exc))
    raise ValueError("no multi-piece Strong result passed fresh verification")
