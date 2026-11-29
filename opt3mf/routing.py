"""Identify interruptions between deposited roads using the motion planner's own clock."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from .gcode import (
    EXTRUDE, PART_ROLES, RETRACT, TOOLCHANGE, TRAVEL, UNRETRACT, WIPE,
    _tool_setting,
)

_EVENT_KINDS = {
    WIPE: "wipe", RETRACT: "retract", UNRETRACT: "prime",
    TOOLCHANGE: "tool", EXTRUDE: "service extrusion",
}
_PERIMETERS = {"Inner wall", "Outer wall", "Overhang wall"}


class MotionLedger:
    def __init__(self):
        self.previous = None
        self.pending = Counter()
        self.events = []
        self.service = False
        self.distance = self.travel_s = self.deposited_s = self.wait_s = 0.0
        self.run_mm = self.longest_mm = self.deposited_mm = 0.0
        self.runs = self.owner_switches = 0
        self.layer_owners = defaultdict(set)

    def close(self, endpoint):
        if self.pending:
            self.events.append((self.previous, endpoint, self.pending, self.distance, self.service, self.travel_s))
            self.pending = Counter()
            self.distance = self.travel_s = self.run_mm = 0.0
            self.service = False
        self.previous = endpoint

    def record(self, b, seconds, wait, role):
        self.wait_s += wait
        owner, service, dz = b.routing or (None, True, 0.0)
        owner = owner or None
        build = role in PART_ROLES or role.startswith("Support") or role in ("Brim", "Skirt")
        if b.mtype == EXTRUDE and build and not service and b.seg >= 0:
            if owner is not None:
                self.layer_owners[b.layer].add(owner)
                if self.previous and self.previous[0] == b.layer and self.previous[1] not in (None, owner):
                    self.owner_switches += 1
            self.close((b.layer, owner, role, b.seg))
            self.previous = (b.layer, owner, role, b.seg + max(1, b.nseg) - 1)
            if not self.run_mm:
                self.runs += 1
            self.run_mm += b.dist
            self.longest_mm = max(self.longest_mm, self.run_mm)
            self.deposited_mm += b.dist
            self.deposited_s += seconds
            return
        if b.mtype == TRAVEL and not b.prepare:
            # Match time_by_feature()["Travel"], including planner-associated waits.
            self.travel_s += seconds + wait
        self.service |= service or b.mtype in (TOOLCHANGE, EXTRUDE)
        self.pending[_EVENT_KINDS.get(b.mtype, "Z motion" if dz else "XY travel")] += seconds
        if b.mtype not in (TOOLCHANGE, RETRACT, UNRETRACT):
            self.distance += b.dist

    def report(self, analysis, island=None):
        self.close(None)
        rows, perimeter_layers = {}, {}
        attributed_counts, attributed_seconds = Counter(), Counter()
        limits = tuple(_tool_setting(analysis.config, "machine_max_speed_" + axis, 0, 0.0) for axis in "xyz")
        has_limits = min(limits) > 0 and hasattr(analysis, "z0")
        for left, right, times, distance, service, travel in self.events:
            if service or not left or not right:
                category = "machine service"
            elif left[1] != right[1] and None not in (left[1], right[1]):
                category = "between objects"
            elif left[0] != right[0]:
                category = "between layers"
            elif left[2].startswith("Support") or right[2].startswith("Support"):
                category = "support"
            else:
                pieces = [island(i) for i in (left[3], right[3])] if island else ()
                if pieces and None not in pieces and pieces[0] != pieces[1]:
                    category = "between islands"
                elif left[2] != right[2]:
                    category = "between features"
                else:
                    category = "within " + left[2]
            same_layer = bool(left and right and left[0] == right[0] and not service)
            if same_layer and "Z motion" in times:
                times = times.copy()
                times["same-layer Z hop"] = times.pop("Z motion")
            seconds = sum(times.values())
            if same_layer and left[2] in _PERIMETERS and right[2] in _PERIMETERS:
                layer = left[0]
                hotspot = perimeter_layers.setdefault(
                    layer, dict(layer=layer, z_mm=analysis.layers[layer]["z"],
                                interruptions=0, seconds=0.0, components_s=Counter()),
                )
                hotspot["interruptions"] += 1
                hotspot["seconds"] += seconds
                hotspot["components_s"].update(times)
                if left[1] and left[1] == right[1] and seconds > 0:
                    attributed_counts[layer] += 1
                    attributed_seconds[layer] += seconds
            row = rows.setdefault(
                category,
                dict(travel_s=0.0, seconds=0.0, interruptions=0, crossing_layer_boundaries=0,
                     cross_layer_travel_s=0.0, distance_mm=0.0, components_s=Counter(),
                     fixed_endpoint_minimum_travel_s=0.0, opposing_road_headings=0),
            )
            if left and right and left[0] != right[0]:
                row["crossing_layer_boundaries"] += 1
                row["cross_layer_travel_s"] += travel
            row["travel_s"] += travel
            if left and right and not service:
                i, j = left[3], right[3]
                if has_limits:
                    span = (analysis.x0[j] - analysis.x1[i], analysis.y0[j] - analysis.y1[i],
                            analysis.z0[j] - analysis.z1[i])
                    row["fixed_endpoint_minimum_travel_s"] += min(seconds, max(abs(d) / v for d, v in zip(span, limits)))
                ax, ay = analysis.x1[i] - analysis.x0[i], analysis.y1[i] - analysis.y0[i]
                bx, by = analysis.x1[j] - analysis.x0[j], analysis.y1[j] - analysis.y0[j]
                if ax * bx + ay * by < -math.hypot(ax, ay) * math.hypot(bx, by) * math.sqrt(0.5):
                    row["opposing_road_headings"] += 1
            row["interruptions"] += 1
            row["seconds"] += seconds
            row["distance_mm"] += distance
            row["components_s"].update(times)
        total_travel = analysis.time_by_feature()["Travel"]
        for name, row in rows.items():
            row["share_of_travel_pct"] = 100 * row["travel_s"] / total_travel if total_travel else 0.0
            if not has_limits:
                row["fixed_endpoint_minimum_travel_s"] = None
            min_t = row["fixed_endpoint_minimum_travel_s"]
            row["fixed_endpoint_screening_ceiling_s"] = (
                0.0 if name == "machine service" else None if min_t is None else row["seconds"] - min_t
            )
        accounted = self.deposited_s + self.wait_s + sum(r["seconds"] for r in rows.values())
        busiest = lambda layers: sorted(layers, key=lambda r: (-r["seconds"], r["layer"]))[:10]
        seconds = sum(attributed_seconds.values())
        share = 100 * seconds / analysis.total_s if analysis.total_s > 0 else 0.0
        recurring = sum(count >= 3 for count in attributed_counts.values())
        layers = sorted(attributed_seconds, key=lambda layer: (-attributed_seconds[layer], layer))[:3]
        advice = (
            f"Inspect layers {', '.join(map(str, layers))} in Studio for separate wall loops or disconnected "
            "islands that could share a continuous wall path."
        ) if seconds >= 30 and share >= 3 and recurring >= 5 else None
        return dict(
            travel_s=total_travel, replay_s=analysis.total_s,
            deposited_s=self.deposited_s, waits_s=self.wait_s,
            unaccounted_s=analysis.total_s - accounted,
            same_layer_object_switches=self.owner_switches,
            minimum_same_layer_object_switches=sum(len(ids) - 1 for ids in self.layer_owners.values()),
            runs=self.runs, longest_run_mm=self.longest_mm,
            mean_run_mm=self.deposited_mm / max(1, self.runs),
            categories=dict(sorted(rows.items(), key=lambda item: -item[1]["travel_s"])),
            perimeter_continuity=dict(
                interruptions=sum(attributed_counts.values()), seconds=seconds,
                share_of_replay_pct=share, affected_layers=len(attributed_counts),
                recurring_layers=recurring, busiest_layers=layers, recommendation=advice,
            ),
            layer_hotspots={
                "perimeter_interruptions": busiest(perimeter_layers.values()),
                **{
                    role: busiest(
                        dict(layer=layer, z_mm=analysis.layers[layer]["z"], seconds=secs)
                        for (layer, feature), secs in analysis.part_layer_s.items()
                        if feature == role and secs > 0
                    )
                    for role in ("Bridge", "Gap infill")
                },
            },
        )


def islands(project, plate, analysis):
    import io

    from . import geometry
    from .geometry_checks import plate_offset

    dx, dy = plate_offset(project, plate, analysis)
    selected = {o["id"] for o in project.objects_on_plate(plate)}
    tris = defaultdict(list)
    for oid, mesh in geometry.iter_placement_triangles(io.BytesIO(project.data)):
        if oid in selected:
            for tri in mesh:
                heights = [v[2] for v in tri]
                for level in range(math.floor(min(heights)), math.floor(max(heights)) + 1):
                    tris[level].append(tri)

    @lru_cache(maxsize=8)
    def sections(z):
        return [
            (min(p[0] for p in loop), max(p[0] for p in loop),
             min(p[1] for p in loop), max(p[1] for p in loop), loop)
            for loop in geometry._slice_loops(tris[math.floor(z)], z)
        ]

    def locate(i):
        x, y = (analysis.x0[i] + analysis.x1[i]) / 2 + dx, (analysis.y0[i] + analysis.y1[i]) / 2 + dy
        z = round(analysis.z1[i] - analysis.height[i] / 2, 5)
        hits = tuple(
            j for j, (x0, x1, y0, y1, ring) in enumerate(sections(z))
            if x0 <= x <= x1 and y0 <= y <= y1 and geometry._inside_ring((x, y), ring)
        )
        return hits if len(hits) % 2 else None

    return locate


def machine_envelope(project, base):
    from .gcode import envelope

    machine, _, _ = resolve_machine_preset(project.info()["printer"], base.config)
    return envelope(base.config, machine, 0.0)


def resolve_machine_preset(printer, config):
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
