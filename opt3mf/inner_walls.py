from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from io import BytesIO
from itertools import zip_longest
from pathlib import Path

from .runtime import cpu_pool

from .gcode import RevisitSampleLimit, WallTrace, analyze, deposition_digest
from .quality import air_regression, measure, retime_quality, score, shell_regression
from .search import GOAL_PRESETS

MOTION = {b"G0", b"G1", b"G2", b"G3"}
FEED = re.compile(rb"(?<!\S)F([-+]?(?:\d+(?:\.\d*)?|\.\d+))(?=\s|$)")
PROGRESS = re.compile(rb"^(M73\s+)P\d+(\s+)R\d+(?=\s|;|$)")
TIME_HEADER = re.compile(rb"^; model printing time: [^;\r\n]+; total estimated time: [^;\r\n]+")
FLOW_FRACTION = 0.90


def propose(trace, source, multiplier, ceiling, protected, *, flow_fraction=FLOW_FRACTION, protect_cooling=True):
    edits, limits = {}, Counter()
    for line, move in trace.moves.items():
        z = source.layers[move.layer]["z"]
        if any(lo <= z <= hi for lo, hi in protected):
            limits["pinned height range"] += 1
            continue
        flow_ceiling = flow_fraction * move.flow_limit
        caps = {"requested": move.feed * multiplier, "wall speed": ceiling,
                "axis speed": move.axis_limit, "volumetric flow": flow_ceiling}
        if move.cooling_s and protect_cooling:
            wall_s = source.part_layer_s[move.layer, "Inner wall"]
            headroom = max(0, source.layer_time[move.layer] - move.cooling_s)
            if headroom < wall_s:
                caps["layer cooling"] = move.feed * wall_s / (wall_s - headroom)
        bound = min(caps, key=caps.get)
        limits[bound] += 1
        # Round down in G-code units so formatting never takes a move above its cap.
        feed = math.floor(caps[bound] * 60)
        if feed > move.feed * 60 + 1e-6 or move.feed * 60 > flow_ceiling * 60 + 1e-6:
            if feed <= 0:
                raise ValueError(f"no positive whole G-code feedrate fits the limits at line {line + 1}")
            edits[line] = feed
    return edits, dict(limits)


def verify_edits(edits, trace, source, ceiling, protected, *, flow_fraction=FLOW_FRACTION):
    """Validate the source moves and targets before using them to check modal feeds."""
    slowed = 0
    for line, target in edits.items():
        move = trace.moves.get(line)
        if move is None or any(lo <= source.layers[move.layer]["z"] <= hi for lo, hi in protected):
            raise ValueError(f"ineligible inner-wall edit at source line {line + 1}")
        flow_ceiling = flow_fraction * move.flow_limit
        highest = math.floor(60 * min(ceiling, move.axis_limit, flow_ceiling))
        if not 0 < target <= highest:
            raise ValueError(f"feedrate outside inner-wall limits at source line {line + 1}")
        if target < move.feed * 60:
            if move.feed * 60 <= flow_ceiling * 60 + 1e-6 or target != highest:
                raise ValueError(f"invalid inner-wall slowdown at source line {line + 1}")
            slowed += 1
    return len(edits) - slowed, slowed


def rewrite(lines, edits):
    out = []
    original_feed = emitted_feed = None
    for index, raw in enumerate(lines):
        code, _, _ = raw.partition(b";")
        match = None
        if b"F" in code:
            command = code.split(None, 1)
            if command and command[0] in MOTION:
                match = FEED.search(code)
        if match:
            original_feed = match[1]
        if index in edits:
            if original_feed is None:
                raise ValueError(f"unknown source feed at line {index + 1}")
            target = str(edits[index]).encode()
            if match:
                raw = raw[:match.start(1)] + target + raw[match.end(1):]
            elif target != emitted_feed:
                pos = len(code.rstrip())
                raw = raw[:pos] + b" F" + target + raw[pos:]
            emitted_feed = target
        elif match:
            emitted_feed = original_feed
        elif original_feed != emitted_feed:
            out.append(b"G1 F" + original_feed + b"\n")
            emitted_feed = original_feed
        out.append(raw)
    if original_feed != emitted_feed:
        out.append(b"G1 F" + original_feed + b"\n")
    return b"".join(out)


def _commands(lines):
    """Compare actual operands and effective modal feeds. Ignore feed-only setters."""
    feed = None
    for index, raw in enumerate(lines):
        code = raw.split(b";", 1)[0].split()
        if not code:
            continue
        if code[0] in MOTION:
            args = []
            for token in code[1:]:
                if token.startswith(b"F"):
                    feed = float(token[1:])
                else:
                    args.append(token)
            if args or code[0] != b"G1":
                yield index, (code[0], *args), feed
        else:
            if PROGRESS.match(raw):
                code = PROGRESS.sub(rb"\1P#\2R#", raw).split(b";", 1)[0].split()
            yield index, tuple(code), feed


def verify_moves(lines, candidate, edits):
    for before, after in zip_longest(_commands(lines), _commands(candidate.splitlines())):
        if before is None or after is None:
            raise ValueError("ordered command count changed")
        line, command, source_feed = before
        if line in edits and (source_feed is None or edits[line] == source_feed):
            raise ValueError(f"expected a feedrate change at source line {line + 1}")
        if after[1] != command or after[2] != edits.get(line, source_feed):
            raise ValueError(f"command or effective feed differs at source line {line + 1}")


def _duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {seconds}s".encode()


def same_motion_lines(original, final):
    # Routing offsets count blank lines and comments too.
    for before, after in zip_longest(original, BytesIO(final)):
        if before == after:
            continue
        if before is None or after is None:
            return False
        for pattern in (TIME_HEADER, PROGRESS):
            old = pattern.match(before)
            new = pattern.match(after)
            if (old and new and b"\r" not in old[0] and b"\r" not in new[0]
                    and before[old.end():] == after[new.end():]):
                break
        else:
            return False
    return True


def update_estimates(data, analysis, trace):
    total = analysis.total_s
    elapsed = 0.0
    lines = data.splitlines(keepends=True)
    last_progress = next((i for i in range(len(lines) - 1, -1, -1)
                          if lines[i].startswith(b"M73") and PROGRESS.match(lines[i])), None)
    if last_progress is None or not any(raw.startswith(b"; model printing time:") and TIME_HEADER.match(raw)
                                        for raw in lines):
        raise ValueError("missing Bambu time header or M73 progress")
    for i, raw in enumerate(lines):
        if raw.startswith(b"; model printing time:") and TIME_HEADER.match(raw):
            header = (b"; model printing time: " + _duration(total - analysis.prepare_s)
                      + b"; total estimated time: " + _duration(total))
            lines[i] = TIME_HEADER.sub(header, raw)
        elif raw.lstrip().startswith(b"M73"):
            fields = raw.split(b";", 1)[0].split()
            if PROGRESS.match(raw):
                if len(fields) != 3:
                    raise ValueError("unsupported additional M73 time fields")
                pct = min(99, int(100 * elapsed / total))
                remaining = max(0, round((total - elapsed) / 60))
                if i == last_progress and re.match(rb"^M73\s+P100\s+R0\b", raw):
                    pct, remaining = 100, 0
                lines[i] = PROGRESS.sub(f"M73 P{pct} R{remaining}".encode(), raw)
            elif fields[0] == b"M73" and any(t[:1] != b"L" for t in fields[1:]):
                raise ValueError("unsupported M73 time estimate")
        elapsed = trace.end_times.get(i, elapsed)
    return b"".join(lines)


def _metrics(a):
    return {"time_s": a.total_s, "inner_wall_s": a.time_by_feature().get("Inner wall", 0.0),
            "near_cap_s": a.near_cap_s}


def _record_revisits(record, scan):
    try:
        visits = scan()
    except RevisitSampleLimit as exc:
        fields = {"revisit_status": "skipped", "revisit_reason": str(exc)}
    else:
        fields = {"short_revisits": visits["short_revisits"], "revisit_samples": visits["samples"]}
    record.update(fields)
    return fields


def native_trial(before):
    return {"increase_pct": 0, "saved_s": 0., "faster_moves": 0, "slower_moves": 0, **before}


def defer_revisits(before, trial, source, selected):
    def prepare(analysis, *records):
        try:
            return analysis.prepare_thermal_revisits()
        except RevisitSampleLimit as exc:
            for record in records:
                record.update(revisit_status="skipped", revisit_reason=str(exc))
            return None

    same = selected is source
    before_scan = prepare(source, before, trial) if same else prepare(source, before)
    after_scan = None if same else prepare(selected, trial)

    def finish():
        if before_scan is not None:
            fields = _record_revisits(before, before_scan)
            if same:
                trial.update(fields)
        if after_scan is not None:
            _record_revisits(trial, after_scan)

    return finish


def _junction_changes(before, after):
    if len(before) != len(after):
        raise ValueError("modeled motion block count changed")
    faster = slower = 0
    max_delta = 0.0
    for old, new in zip(before, after):
        delta = new - old
        faster += delta > 1e-6
        slower += delta < -1e-6
        max_delta = max(max_delta, abs(delta))
    return {"faster": faster, "slower": slower, "max_abs_delta_mm_s": max_delta}


def _replay_wall_trial(path, data, track_deposition):
    path.write_bytes(data)
    return _analyze_wall_trial(path, track_deposition)


def _analyze_wall_trial(path, track_deposition):
    trace = WallTrace()
    return analyze(path, track_deposition=track_deposition, wall_trace=trace), trace


def run(verified, work, ceiling, protected, quality_base, goal, minimums, reoriented, record, *, shell_depth=0.0, replay=None, report_revisits=True, fast_minimums=None, include_native=False, selected_replay=None):
    path = verified.gcode_path
    if path is None or path.suffix != ".gcode":
        raise ValueError("fresh verification G-code is unavailable")
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    record["source_gcode_sha256"] = hashlib.sha256(raw).hexdigest()
    if replay is None:
        trace = WallTrace()
        source = analyze(path, track_deposition=report_revisits, wall_trace=trace)
    else:
        source, trace = replay
    unavailable = record.get("edit_unavailable")
    if source.config.get("print_sequence") == "by object":
        unavailable = "per-object first layers cannot be attributed"
    if unavailable is None and (not math.isfinite(ceiling) or ceiling <= 0):
        unavailable = "inner-wall speed ceiling is unavailable"
    if unavailable:
        if not include_native:
            raise ValueError(unavailable)
        record["edit_unavailable"] = unavailable
    geometry = deposition_digest(source)
    record["before"] = _metrics(source)
    fraction = 1.0 if goal == "yolo" else FLOW_FRACTION
    record["flow_ceiling_fraction"] = fraction
    record["eligible_linear_moves"] = len(trace.moves)
    record["deposition_sha256"] = geometry
    trials = record["trials"] = []
    best = None
    seen = {}
    classification = {}
    measured = None
    prepared = []
    pool = cpu_pool.get()
    for pct in (() if unavailable else (10, 25, 40)):
        edits, limits = propose(trace, source, 1 + pct / 100, ceiling, protected,
                                flow_fraction=fraction, protect_cooling=goal != "yolo")
        faster, slower = verify_edits(edits, trace, source, ceiling, protected, flow_fraction=fraction)
        trial = {"increase_pct": pct, "changed_moves": len(edits), "faster_moves": faster,
                 "slower_moves": slower, "limits": limits,
                 "changed_layers": len({trace.moves[line].layer for line in edits})}
        trials.append(trial)
        if not edits:
            trial["reason"] = "no eligible feedrate changes within the configured limits"
            continue
        data = rewrite(lines, edits)
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            trial["duplicate_of_pct"] = seen[digest]
            continue
        seen[digest] = pct
        verify_moves(lines, data, edits)
        if pool is None:
            prepared.append((trial, data, edits, None))
        else:
            stage = work / f"trial-{pct}.gcode"
            stage.write_bytes(data)
            future = pool.submit(_analyze_wall_trial, stage, report_revisits)
            prepared.append((trial, data, edits, future))
    for trial, data, edits, future in prepared:
        a, candidate_trace = (future.result() if future is not None
                              else _replay_wall_trial(work / "trial.gcode", data, report_revisits))
        if deposition_digest(a) != geometry:
            raise ValueError("ordered deposition fingerprint changed")
        if (a.features != source.features or a.layers != source.layers
                or a.feat != source.feat or a.width != source.width or a.height != source.height):
            raise ValueError("feedrate trial changed quality geometry inputs")
        trial.update(_metrics(a))
        trial["saved_s"] = source.total_s - a.total_s
        trial["inner_wall_saved_s"] = record["before"]["inner_wall_s"] - trial["inner_wall_s"]
        trial["junction_changes"] = _junction_changes(trace.entry_speeds, candidate_trace.entry_speeds)
        reason = None
        if measured is None or not classification:
            measured = q = measure(a, shell_depth_mm=shell_depth, classification=classification)
        else:
            q = retime_quality(measured, classification, a.time)
        if goal == "yolo":
            trial["quality"] = q
        else:
            if fast_minimums is not None:
                from .quality import fast_construction_regression
                reason = fast_construction_regression(quality_base, q, fast_minimums)
                rated = score(q, quality_base, measured_shell=True)
            else:
                rated = score(q, quality_base)
                reason = shell_regression(quality_base, q, minimums) or air_regression(
                    quality_base.get("air") or {}, q.get("air") or {}, reoriented=reoriented)
            floor = GOAL_PRESETS[goal][1]["quality_worst"][1]
            if rated:
                trial.update(quality_index=rated["index"], quality_floor_terms=rated["floor_terms"])
            if not rated or rated["worst"] < floor:
                reason = f"quality {rated['worst'] if rated else 'unmeasured'} below {goal} floor {floor}"
        cooling_layers = {(trace.moves[i].layer, trace.moves[i].cooling_s) for i in edits if trace.moves[i].cooling_s}
        if cooling_layers:
            trial["min_cooling_margin_s"] = min(a.layer_time[layer] - cooling for layer, cooling in cooling_layers)
        for layer, cooling in sorted(cooling_layers):
            if goal != "yolo" and a.layer_time[layer] + 1e-6 < cooling:
                reason = f"layer {layer} would take {a.layer_time[layer]:.4f}s below cooling floor {cooling:g}s"
                break
        if reason is None and not trial["saved_s"] > 0:
            reason = f"no modeled time saved ({trial['saved_s']:.4f}s)"
        if reason:
            trial["reason"] = reason
        elif best is None or a.total_s < best[0]["time_s"]:
            best = trial, data, edits, a, candidate_trace
    if best is None:
        if not include_native:
            raise ValueError(", ".join(f"+{t['increase_pct']}% {t['reason']}" for t in trials if "reason" in t))
        trial = native_trial(record["before"])
        trials.insert(0, trial)
        data, edits, selected, selected_trace = raw, {}, source, trace
    else:
        trial, data, edits, selected, selected_trace = best
    final = update_estimates(data, selected, selected_trace)
    finish_revisits = (defer_revisits(record["before"], trial, source, selected)
                       if report_revisits else None)
    record["selected_pct"] = trial["increase_pct"]
    record["final_gcode_sha256"] = hashlib.sha256(final).hexdigest()
    # The winning edit was already verified before updating time and progress.
    same_motion = (best is not None or selected_replay is not None) and same_motion_lines(BytesIO(data), final)
    if best is None or not same_motion:
        verify_moves(lines, final, edits)
    if same_motion and selected_replay is not None:
        selected_replay.append(selected)
    return final, source, trial, edits, finish_revisits


def wall_limits(state, base_project, plate, cal_caps, default_speed=None):
    ids = {o["id"] for o in state.objects_on_plate(plate)}
    if not ids or ids != state.editable_objects(plate):
        raise ValueError("plate contains locked, painted or shared objects")
    if any("inner_wall_speed" in base_project.object_overrides(oid) for oid in ids):
        raise ValueError("inner_wall_speed is pinned on a selected object")
    if any(state.get_effective("enable_height_slowdown", oid) == "1" for oid in ids):
        raise ValueError("height-dependent wall speed is configured")
    if any(float(state.get_effective("small_perimeter_threshold", oid) or 0) > 0 for oid in ids):
        raise ValueError("small-perimeter speed applies to unidentified loops")
    from .sliced_package import _plate
    selected = _plate(state._root(), "plater_id", plate)
    if selected.find("metadata[@key='locked'][@value='true']") is not None:
        raise ValueError("selected plate is locked")
    speeds = [float(state.get_effective("inner_wall_speed", oid) or default_speed or 0) for oid in ids]
    if not all(math.isfinite(speed) and speed > 0 for speed in speeds):
        raise ValueError("inner-wall speed ceiling is unavailable")
    ceiling = min(speeds)
    if "inner_wall_speed" in cal_caps:
        ceiling = min(ceiling, (math.ceil(cal_caps["inner_wall_speed"] * 60) - 1) / 60)
    from .regions import structural_ranges

    ranges = structural_ranges(state)
    protected = [(lo, hi) for oid in ids for lo, hi, opts in ranges.get(oid, ())
                 if "inner_wall_speed" in opts or "enable_height_slowdown" in opts]
    return ceiling, protected
