"""A single translation-only trial for a separated plate."""
import io
from copy import deepcopy
from xml.etree import ElementTree as ET

from .geometry import compute_footprint, parse_transform
from .piece_capacity import placements, require_separation
from .project import MODEL_SETTINGS, Project
from .project_rotation import rotation_bed


def compact(project, plate):
    meshes = placements(project, plate)
    if meshes.keys() != project.editable_objects(plate):
        return None
    bed = rotation_bed(project, plate)
    if bed is None:
        return None
    x0, x1, y0, y1, _ = bed
    x, y, row = x0 + 18, y0 + 22, 0
    scene = ET.fromstring(project.scene_xml)
    model = deepcopy(project._root())
    items = scene.findall("./{*}build/{*}item")
    if len(items) != len(meshes) or {i.get("objectid") for i in items} != set(meshes):
        return None
    boxes = {oid: compute_footprint(mesh) for oid, mesh in meshes.items()}
    require_separation(boxes)

    def move(item, dx, dy):
        original = item.get("transform")
        parse_transform(original)
        parts = (original or "1 0 0 0 1 0 0 0 1 0 0 0").split()
        parts[9:11] = [str(float(parts[9]) + dx), str(float(parts[10]) + dy)]
        item.set("transform", " ".join(parts))

    deltas = {}
    for item in items:
        oid = item.get("objectid")
        left, right, front, back = boxes[oid]
        width, depth = right - left, back - front
        if x + width > x1 - 20:
            x, y, row = x0 + 18, y + row + 6, 0
        if x + width > x1 - 20 or y + depth > y1 - 15:
            return None
        delta = (x - left, y - front)
        move(item, *delta)
        for instance in model.findall(f".//assemble_item[@object_id='{oid}'][@instance_id]"):
            move(instance, *delta)
        deltas[oid] = delta
        x += width + 6
        row = max(row, depth)
    if not any(abs(dx) > .001 or abs(dy) > .001 for dx, dy in deltas.values()):
        return None
    for _, (prefix, uri) in ET.iterparse(io.BytesIO(
            project.scene_xml.encode() if isinstance(project.scene_xml, str) else project.scene_xml),
            events=["start-ns"]):
        ET.register_namespace(prefix, uri)
    data = project.repack({project.model_path: ET.tostring(scene),
                           MODEL_SETTINGS: ET.tostring(model)}, strip_plate=plate)
    return Project(project.path, data=data)


def _auxiliary_paths(result, replay):
    travel = replay.time_by_feature()
    return result.support_s or any(travel.get(role, 0) > 0 for role in
                                  ("Brim", "Skirt", "Skirt and brim", "Prime tower", "Wipe tower"))


def trial(project, plate, result, input_sha, depth, floors):
    from .gcode import analyze
    from .routing import MotionLedger, machine_envelope
    from .sliced_package import _plate
    from .deposition import checked_road_metrics
    from .piece_capacity import comparison

    info = project.info()
    plates = [p for p in info["plates"] if p["objects"]]
    if (len(plates) != 1 or len(plates[0]["objects"]) < 2 or len(info["filaments"]) != 1
            or result.gcode_path is None
            or _plate(project._root(), "plater_id", plate).find("metadata[@key='locked'][@value='true']") is not None):
        return None
    ledger = MotionLedger()
    baseline = analyze(result.gcode_path, track_deposition=True, routing=ledger)
    if (baseline.config.get("printer_model") != "Bambu Lab A1 mini"
            or baseline.config.get("print_sequence") != "by layer"
            or baseline.config.get("bed_exclude_area")
            or _auxiliary_paths(result, baseline)):
        return None
    travel = ledger.report(baseline)["categories"].get("between objects", {}).get("travel_s", 0)
    if travel < max(10, 2 * result.tolerance_s):
        return None
    if compact(project, plate) is None:
        return None
    env = machine_envelope(project, baseline)
    if env["machine_bed"].get("bed_exclude_area"):
        return None
    compare, _ = comparison(project, input_sha, plate, baseline, depth,
                            capacity_floor=floors["deposited_capacity_pct"][1] / 100,
                            quality_floor=floors["quality_worst"][1], verify_mesh=True, translated=True)

    def check(slice_result, candidate, replay):
        if _auxiliary_paths(slice_result, replay):
            raise ValueError("layout introduced auxiliary deposition")
        *_, peak = checked_road_metrics(slice_result, replay, env)
        if peak > env["nominal_flow"] * 1.001:
            raise ValueError("layout exceeds the baseline flow limit")
        return compare(candidate, replay)

    return check
