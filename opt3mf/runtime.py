"""Per-run performance counters and shared helpers for optimizer stages."""
from copy import copy
import hashlib
import io
import json
import logging
import math
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

cpu_pool = ContextVar("cpu_pool", default=None)

run_stats = ContextVar("optimizer_runtime", default=None)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_positive_finite(flag: str, value) -> None:
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ValueError(f"{flag} must be positive and finite")


def bed_dimensions(bed):
    return (bed[1] - bed[0], bed[3] - bed[2], bed[4])


def distinct_normal(normal, seen, *, threshold=0.98) -> bool:
    return not any(sum(a * b for a, b in zip(normal, prior)) > threshold for prior in seen)


def verify_package(package, data, seconds, material=None):
    from . import sliced_package

    if material is not None:
        material = {"grams": material.grams, "filament_g": material.filament_g}
    return sliced_package.verify(package, data, seconds, material=material)


def write_json_atomic(path: Path, payload, *, indent=None, allow_nan=True) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=indent, allow_nan=allow_nan)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json_cache(path: Path, parse, *, hit_event=None):
    try:
        value = parse(json.loads(path.read_bytes()))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.getLogger(__name__).debug("Ignoring cache %s: %s", path, exc)
        return None
    if value is not None and hit_event:
        count(hit_event)
    return value


def write_json_cache(path: Path, payload, *, allow_nan=True) -> None:
    try:
        write_json_atomic(path, payload, allow_nan=allow_nan)
    except OSError as exc:
        logging.getLogger(__name__).debug("Could not write cache %s: %s", path, exc)


def measure_toolpath(source, shell_depth=None, *, replay=None, fingerprint=None, reuse_quality=None):
    from . import gcode as motion, quality

    if isinstance(source, Path):
        with timed("motion_replay_s"):
            analysis = (replay or motion.analyze)(source)
    else:
        analysis = source
    if fingerprint is None:
        fingerprint = motion.deposition_digest(analysis)
    if shell_depth is None:
        shell_depth = max(motion._first(analysis.config, k) for k in ("top_shell_thickness", "bottom_shell_thickness"))
    if reuse_quality is None:
        stats = run_stats.get()
        reuse_quality = stats is not None and "geometry" in stats
    with timed("quality_measurement_s"):
        measured_quality = quality.cached_quality(analysis, shell_depth, fingerprint, reuse=reuse_quality)
    return analysis, fingerprint, measured_quality


def placement_offset(state, plate, analysis, *, oid=None, rotation=None, mesh=None):
    from . import geometry
    from .geometry_checks import plate_offset

    offset = (*plate_offset(state, plate, analysis), 0)
    if rotation is None:
        return offset
    moved = [m for obj, m in geometry.iter_placement_triangles(io.BytesIO(state.data)) if obj == oid]
    if len(moved) != 1 or not moved[0]:
        raise ValueError("rotated placement mesh unavailable")
    original = geometry.mat_vec(rotation, mesh[0][0])
    return tuple(d + a - b for d, a, b in zip(offset, original, moved[0][0][0]))


def replay_with_paths(path, *, analyze=None, **kwargs):
    from . import gcode as motion

    trace, paths, native_uncertainty = motion.WallTrace(), [], set()
    traced = (analyze or motion.analyze)(
        path, track_deposition=True, wall_trace=trace, path_trace=paths,
        native_uncertainty=native_uncertainty, **kwargs,
    )
    native = copy(traced)
    native.uncertain_extrusion_features = native_uncertainty
    return native, trace, traced, paths


def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def count(key, amount=1):
    stats = run_stats.get()
    if stats is not None:
        stats["runtime"][key] = stats["runtime"].get(key, 0) + amount


@contextmanager
def timed(*keys):
    if run_stats.get() is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        for key in keys:
            count(key, elapsed)


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02}m {seconds:02}s" if hours else f"{minutes}m {seconds:02}s"


def savings(original_s, original_grams, verified_s, verified_grams):
    seconds = round(original_s - verified_s, 1)
    grams = round(original_grams - verified_grams, 2)
    clock = duration(abs(seconds))
    time_change = (f"{abs(seconds):.1f} s ({clock}) {'saved' if seconds > 0 else 'longer'}"
                   if seconds else f"time unchanged (0.0 s, {clock})")
    mass_change = (f"{abs(grams):.2f} g {'less' if grams > 0 else 'more'} filament"
                   if grams else "filament unchanged (0.00 g)")
    return f"{time_change}, {mass_change}"
