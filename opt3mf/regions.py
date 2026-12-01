"""Read and apply per-object layer profiles and regional settings."""

import io
import math
import re
import zipfile
from xml.etree import ElementTree as ET

from . import geometry
from .project import (
    LAYER_HEIGHTS, LAYER_RANGES, Project, layer_config_ranges_xml, layer_heights_profile_txt,
)


def _region_overrides(project: Project, triangles_by_obj: dict,
                      protected: set[int] = frozenset(), *, goal="fast",
                      sections=None, caps=None, overrides=None, surface_error_mm=None, experimental=False) -> dict[str, bytes]:
    profiles: dict[int, list] = {}
    bands_by_index: dict[int, list] = {}
    # Bambu resolves layer_config_ranges / layer_heights_profile by the 1-based
    # *position* of the printable object, not by its object id.
    indices = project.object_indices()
    for obj_id, triangles in triangles_by_obj.items():
        if project.is_object_locked(obj_id):
            continue
        index = indices.get(str(obj_id))
        if index is None or index in protected:
            continue
        pinned = (overrides or {}).get(obj_id, {})
        if "layer_height" in pinned or (goal == "strong" and "wall_loops" in pinned):
            continue
        height = float(project.get_effective("layer_height", obj_id) or 0.2)
        if goal == "strong":
            walls = int(project.get_effective("wall_loops", obj_id) or 2)
            reinforced = (geometry.reinforcement_bands((sections or {}).get(obj_id, []), height, walls, experimental=experimental)
                          if walls + 1 < (caps or {}).get("wall_loops", math.inf) else [])
            if reinforced:
                bands_by_index[index] = reinforced
            continue
        minimum = float(project.get_effective("min_layer_height", obj_id) or height) or height
        maximum = float(project.get_effective("max_layer_height", obj_id) or height) or height
        first = float(project.get_effective("initial_layer_print_height", obj_id) or height)
        profile = geometry.compute_adaptive_layers(
            triangles, height, maximum, min_h=minimum, first_h=first,
            surface_error_mm=surface_error_mm, fine_surfaces=goal == "quality",
        )
        if not profile:
            if surface_error_mm is not None:
                print(f"  Skipped adaptive layers for object {obj_id}: no profile meets the surface-error budget")
            continue
        profiles[index] = profile
        bands = geometry.compute_z_bands(triangles, object_id=index, profile=profile)
        for _, _, _, options in bands[index]:
            for setting in options.keys() - {"layer_height"}:
                old = project.get_effective(setting, obj_id)
                if setting in pinned or old is None or old.endswith("%"):
                    del options[setting]
                    continue
                cap = (caps or {}).get(setting, math.inf)
                proposed = min(float(options[setting]), float(old), math.ceil(cap) - 1 if math.isfinite(cap) else math.inf)
                if proposed > 0:
                    options[setting] = f"{proposed:g}"
                else:
                    del options[setting]
        bands_by_index.update(bands)
    result: dict[str, bytes] = {}
    if profiles:
        result[LAYER_HEIGHTS] = layer_heights_profile_txt(profiles)
    if bands_by_index:
        result[LAYER_RANGES] = layer_config_ranges_xml(bands_by_index)
    return result


def existing_regions(project: Project) -> tuple[bytes, ET.Element, set[int]]:
    with zipfile.ZipFile(io.BytesIO(project.data)) as archive:
        names = set(archive.namelist())
        profiles = archive.read(LAYER_HEIGHTS) if LAYER_HEIGHTS in names else b""
        try:
            ranges = ET.fromstring(archive.read(LAYER_RANGES)) if LAYER_RANGES in names else ET.Element("objects")
            protected = {int(m) for m in re.findall(rb"(?m)^\s*object_id=(\d+)\s*\|", profiles)}
            protected.update(int(obj.attrib["id"]) for obj in ranges.findall("object"))
        except (ET.ParseError, KeyError, ValueError) as exc:
            raise ValueError("invalid existing region metadata") from exc
    return profiles, ranges, protected


def with_regions(project: Project, plate: int = 1, *, goal="fast", sections=None, caps=None,
                  surface_error_mm=None, experimental=False) -> Project | None:
    profiles, ranges, protected = existing_regions(project)
    allowed = project.editable_objects(plate)
    triangles = geometry.extract_triangles(io.BytesIO(project.data))
    changes = _region_overrides(project, {oid: tris for oid, tris in triangles.items() if oid in allowed},
                                protected, goal=goal, sections=sections, caps=caps,
                                overrides={} if experimental else {oid: project.object_overrides(oid) for oid in allowed},
                                surface_error_mm=surface_error_mm, experimental=experimental)
    if not changes:
        return None
    if LAYER_HEIGHTS in changes and profiles:
        changes[LAYER_HEIGHTS] = profiles.rstrip(b"\r\n") + b"\n" + changes[LAYER_HEIGHTS]
    if LAYER_RANGES in changes and len(ranges):
        ranges.extend(ET.fromstring(changes[LAYER_RANGES]))
        changes[LAYER_RANGES] = ET.tostring(ranges, encoding="utf-8", xml_declaration=True)
    return Project(project.path, data=project.repack(changes, strip_plate=plate))


def coarser_layer_trial(project: Project, plate: int, oid: str, ceiling: float, surface_error_mm=None):
    """Build editable Z ranges for a measured coarser height on one wide-wall recipe."""
    if oid not in project.editable_objects(plate):
        return None
    _, ranges, protected = existing_regions(project)
    index = project.object_indices()[oid]
    if index in protected or "layer_height" in project.object_overrides(oid):
        return None
    height = float(project.get_effective("layer_height", oid) or 0)
    maximum = min(ceiling, float(project.get_effective("max_layer_height", oid) or 0))
    if not 0 < height < maximum:
        return None
    mesh = geometry.extract_triangles(io.BytesIO(project.data)).get(oid, [])
    profile = geometry.compute_adaptive_layers(
        mesh, height, maximum, min_h=float(project.get_effective("min_layer_height", oid) or 0) or height,
        first_h=float(project.get_effective("initial_layer_print_height", oid) or height),
        surface_error_mm=surface_error_mm)
    # Studio applies editable Z ranges on projects where the profile alone slices at stock height.
    bands = [(z, end, min(h, next_h), {}) for (z, h), (end, next_h) in zip(profile, profile[1:])
             if min(h, next_h) != height]
    peak = max((h for _, _, h, _ in bands), default=height)
    if peak <= height:
        return None
    data = layer_config_ranges_xml({index: bands})
    if len(ranges):
        ranges.extend(ET.fromstring(data))
        data = ET.tostring(ranges, encoding="utf-8", xml_declaration=True)
    return Project(project.path, data=project.repack({LAYER_RANGES: data}, strip_plate=plate)), peak


def structural_ranges(project: Project) -> dict:
    _, ranges, _ = existing_regions(project)
    ids = {str(index): oid for oid, index in project.object_indices().items()}
    return {ids[obj.get("id")]: [
        (float(band.attrib["min_z"]), float(band.attrib["max_z"]),
         {item.get("opt_key"): item.text for item in band.findall("option")})
        for band in obj.findall("range")
    ] for obj in ranges.findall("object") if obj.get("id") in ids}
