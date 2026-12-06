"""Run the slicer CLI and cache slice results."""

from __future__ import annotations

import fcntl, gzip, hashlib, io, json, logging, math, os, plistlib, re, shutil, subprocess, tempfile, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Condition, Event

from .project import _copy_member, primary_model_path
from .runtime import run_stats, timed, write_json_atomic

slice_processes = ContextVar("slice_processes", default=None)
CACHE_DIR = Path(os.environ.get("OPT3MF_CACHE", Path.home() / ".cache" / "opt3mf"))
SLICES_DIR = CACHE_DIR / "slices"
MASS_TOLERANCE_G = 0.01
MAX_PROJECT_SIZE = 500 * 1024 * 1024  # 500 MB
_VERSION_RE = re.compile(r"BambuStudio[-_ ]v?(\d[\w.\-]*)", re.IGNORECASE)

APP_PATHS = [
    Path("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio"),
    Path("/Applications/Bambu Studio.app/Contents/MacOS/Bambu Studio"),
]
CLI_PATHS = [
    Path("/Applications/BambuStudio.app/Contents/MacOS/bambu-studio-cli"),
    Path("/usr/local/bin/bambu-studio-cli"),
    Path("/usr/bin/bambu-studio-cli"),
    Path.home() / ".local" / "bin" / "bambu-studio-cli",
]


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and bool(path.stat().st_size)


def _finite(val, *, positive: bool = False, strict: bool = False) -> bool:
    ok_type = type(val) in (int, float) if strict else isinstance(val, (int, float))
    return ok_type and math.isfinite(val) and (val > 0 if positive else val >= 0)


def cached_gcode_path(folder: Path | None, plate: int, compressed_only=None) -> Path | None:
    if folder is None:
        return None
    raw = folder / f"plate_{plate}.gcode"
    if compressed_only is not False and _nonempty_file(gz := raw.with_suffix(".gcode.gz")):
        return gz
    return raw if compressed_only is not True and _nonempty_file(raw) else None


def read_verified_gcode(path, expected_sha256, *, read=True):
    if path is None or expected_sha256 is None:
        raise ValueError("cached toolpath or its measured hash is unavailable")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        data = stream.read() if read else None
        digest = hashlib.sha256(data) if read else hashlib.file_digest(stream, "sha256")
    if digest.hexdigest() != expected_sha256:
        raise ValueError("cached G-code differs from the measured slice")
    return data


def find_bambu_studio() -> Path | None:
    if override := os.environ.get("BAMBU_STUDIO_CLI"):
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError("BAMBU_STUDIO_CLI must be an absolute path")
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"BAMBU_STUDIO_CLI is not an executable file: {path}")
        return path
    return next((p for p in APP_PATHS + CLI_PATHS if _nonempty_file(p) and os.access(p, os.X_OK)), None)


def _bundle_version(app: Path) -> str | None:
    plist = app.parent.parent / "Info.plist"
    try:
        data = plistlib.loads(plist.read_bytes()) if plist.exists() else None
        ver = data.get("CFBundleShortVersionString") if isinstance(data, dict) else None
        return str(ver) if ver else None
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None


def _executable_stamp(app: Path) -> tuple[int, int, int, int, int]:
    s = app.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=8)
def _detect_version(app: Path, stamp: tuple, *, orca=False) -> str:
    for arg in (("--help",) if orca else ("--help", "--version")):
        try:
            with tempfile.TemporaryDirectory(prefix="opt3mf-version-") as work:
                out = subprocess.run([str(app.resolve()), arg], cwd=work, capture_output=True, text=True, timeout=15)
            output = f"{out.stdout or ''}\n{out.stderr or ''}"
            if orca:
                match = re.search(r"(?m)^OrcaSlicer[- ]v?(\d[\w.\-]*):", output)
                if match and "--export-statistics" in output:
                    return "OrcaSlicer-" + match[1]
            elif match := _VERSION_RE.search(output):
                return match[1]
        except (OSError, subprocess.SubprocessError):
            continue
    if orca:
        raise RuntimeError("OrcaSlicer CLI must support --export-statistics")
    return _bundle_version(app) or "unknown"


@lru_cache(maxsize=8)
def _executable_digest(app: Path, stamp: tuple) -> str:
    with app.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def studio_version(app: Path | None = None) -> str:
    """Get Bambu Studio version, cached. Returns 'unknown' if not found."""
    if (app := app or find_bambu_studio()) is None:
        return "unknown"
    app = app.resolve()
    return _detect_version(app, _executable_stamp(app))


def sparse_density_digits(version: str) -> int:
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", version) and tuple(map(int, version.split("."))) >= (2, 9, 2, 62):
        return 2
    return 0


def cli_path() -> Path:
    if app := find_bambu_studio():
        return app
    raise RuntimeError("Bambu Studio not found. Install Bambu Studio or set BAMBU_STUDIO_CLI env var.")


def orca_path() -> Path:
    if override := os.environ.get("ORCA_SLICER_CLI"):
        path = Path(override).expanduser()
        if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError("ORCA_SLICER_CLI must be an absolute path to an executable file")
        return path
    app = Path("/Applications/OrcaSlicer.app/Contents/MacOS/OrcaSlicer")
    if app.is_file() and os.access(app, os.X_OK):
        return app
    if executable := shutil.which("orca-slicer"):
        return Path(executable)
    raise RuntimeError("OrcaSlicer not found. Install OrcaSlicer or set ORCA_SLICER_CLI.")


def orca_identity() -> tuple[str, str]:
    app = orca_path().resolve()
    stamp = _executable_stamp(app)
    return _detect_version(app, stamp, orca=True), _executable_digest(app, stamp)


def sliced_by_orca(record: dict) -> bool:
    version = record.get("slicer_version")
    return isinstance(version, str) and version.startswith("OrcaSlicer-")


ORCA_PACKAGE = "native.gcode.3mf"
ORCA_STATISTICS_SCHEMA = 1
_ORCA_SHELL_MAPPING = 'value "enabled" for ensure_vertical_shell_thickness is not valid, using "ensure_all" instead'


def _orca_result(stats: dict, plate: int, log: str = "") -> dict:
    """Normalize Orca statistics for the shared slice result and cache."""
    try:
        if (type(stats["version"]) is not int or stats["version"] != ORCA_STATISTICS_SCHEMA
                or not stats["generator"].startswith("OrcaSlicer ")
                or stats["units"]["time"] != "s" or stats["units"]["weight"] != "g"):
            raise ValueError("unsupported statistics format")
        summary = stats["summary"]
        changes = summary["filament_changes"]
        if type(changes) is not int or changes < 0:
            raise ValueError("invalid filament change count")
        total, prepare = summary["time"], summary["prepare_time"]
        if not _finite(prepare, strict=True) or prepare >= total:
            raise ValueError("invalid time")
        filaments = summary["filaments"]
        if any(type(f["id"]) is not int or f["id"] < 1
               for f in filaments):
            raise ValueError("invalid filament")
        features = {name: values["time"] for name, values in summary["features"].items()}
        entry = dict(id=plate, total_predication=total, main_predication=total - prepare,
                     filaments=[dict(id=f["id"], total_used_g=f["weight"]) for f in filaments],
                     feature_type_times=features, filament_change_times=changes)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise _InvalidSliceResult(f"invalid Orca statistics on plate {plate}: {exc}") from exc

    warnings = re.findall(r"(?im)^.*?\bwarning:\s*([^\r\n]+)", log)
    # Orca prefixes import warnings with the temporary input path.
    warnings = [re.sub(r"^.*?\binput\.3mf:\s*", "", w.strip()) for w in warnings]
    if unexpected := [w for w in warnings if w != _ORCA_SHELL_MAPPING and re.search(
            r"\bis not valid,\s*using\b|\busing another preset\b|\b(?:settings|presets?)\b.*\breplaced\b", w, re.I)]:
        raise RuntimeError(f"OrcaSlicer warning on plate {plate}: " + "; ".join(unexpected))
    entry["warning_message"] = "\n".join(dict.fromkeys(warnings))
    return {"sliced_plates": [entry]}


@dataclass
class SliceResult:
    plate: int
    sha256: str
    version: str
    return_code: int
    total_s: float
    model_s: float
    grams: float
    feature_s: dict[str, float] = field(default_factory=dict)
    objects: list[dict] = field(default_factory=list)
    wall_s: float = 0.0
    cached: bool = False
    warning: str = ""
    folder: Path | None = field(default=None, repr=False)
    samples: int = 1
    noise_s: float | None = None
    noise_g: float | None = None
    filament_g: dict[int, float] = field(default_factory=dict)
    replaced_by_presets: list[str] = field(default_factory=list)
    runs: int = 0
    gcode_sha256: str | None = None
    gcode_compressed: bool | None = None
    native_diagnostics: dict = field(default_factory=dict)
    filament_changes: int | float | None = None

    @property
    def support_s(self) -> float:
        return sum(v for k, v in self.feature_s.items() if k.startswith("Support"))

    @property
    def gcode_path(self) -> Path | None:
        return cached_gcode_path(self.folder, self.plate, self.gcode_compressed)

    @property
    def tolerance_s(self) -> float:
        return max(0.5, 0.002 * self.total_s, 3 * (self.noise_s or 0))

    def timing_verdict(self, reference_s: float, candidate_s: float) -> str:
        gain = reference_s - candidate_s
        return "tie" if abs(gain) <= max(self.tolerance_s, 0.002 * reference_s) else ("faster" if gain > 0 else "slower")


class _InvalidSliceResult(RuntimeError):
    pass


def _plate_entry(result: dict, plate: int) -> dict:
    if not isinstance(result, dict):
        raise _InvalidSliceResult(f"invalid result.json on plate {plate}: expected an object")
    plates = result.get("sliced_plates", [])
    if not isinstance(plates, list) or any(not isinstance(p, dict) for p in plates):
        raise _InvalidSliceResult(f"invalid sliced_plates on plate {plate}: expected a list of objects")
    if (entry := next((p for p in plates if p.get("id") == plate), None)) is None:
        raise _InvalidSliceResult(f"result.json has no plate {plate}: {result.get('error_string')}")
    return entry


def _validated_filament_grams(entry: dict, plate: int) -> dict[int, float]:
    def fail(msg: str):
        raise _InvalidSliceResult(f"plate {plate}: {msg}")

    filaments = entry.get("filaments")
    if not isinstance(filaments, list) or not filaments:
        fail("filaments list is empty or missing")
    out: dict[int, float] = {}
    for i, f in enumerate(filaments):
        if not isinstance(f, dict):
            fail(f"filaments[{i}] is not a dict")
        if (raw_id := f.get("id")) is None:
            fail(f"filaments[{i}] missing 'id'")
        try:
            fid = int(raw_id)
            if isinstance(raw_id, bool) or (isinstance(raw_id, float) and raw_id != fid):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            fail(f"filaments[{i}] id '{raw_id}' is not int-convertible")
        if "total_used_g" not in f:
            fail(f"filaments[{i}] missing 'total_used_g'")
        try:
            if isinstance(f["total_used_g"], bool):
                raise ValueError
            grams = float(f["total_used_g"])
        except (TypeError, ValueError):
            fail(f"filaments[{i}] total_used_g '{f['total_used_g']}' is not numeric")
        if not math.isfinite(grams) or grams < 0:
            fail(f"filaments[{i}] total_used_g is invalid ({grams})")
        if fid in out:
            fail(f"duplicate filament id {fid}")
        out[fid] = grams
    return out


def _sample(entry: dict, plate: int, wall_s: float) -> tuple[dict, dict[int, float]]:
    try:
        total = entry["total_predication"]
        if isinstance(total, bool):
            raise ValueError
        total_s = float(total)
    except (KeyError, TypeError, ValueError) as exc:
        raise _InvalidSliceResult(f"invalid slice metrics on plate {plate}") from exc
    filaments = _validated_filament_grams(entry, plate)
    grams = sum(filaments.values())
    if not (_finite(total_s, positive=True) and _finite(grams, positive=True)):
        raise _InvalidSliceResult(f"invalid slice metrics on plate {plate}: {total_s}s, {grams}g")
    features = entry.get("feature_type_times", {})
    try:
        if not isinstance(features, dict):
            raise ValueError
        feature_s = {}
        for name, value in features.items():
            if isinstance(value, bool) or not _finite(seconds := float(value)):
                raise ValueError
            name = "Bridge" if name == "Internal Bridge" else name
            feature_s[name] = feature_s.get(name, 0.0) + seconds
    except (TypeError, ValueError, OverflowError) as exc:
        raise _InvalidSliceResult(f"invalid feature times on plate {plate}") from exc
    return {"total_s": total_s, "grams": grams, "wall_s": round(wall_s, 2),
            "feature_s": feature_s}, filaments


def _restore_warnings(result: dict, plate: int, log: str) -> None:
    # Studio retains only the last warning in result.json.
    entry = _plate_entry(result, plate)
    warning = entry.get("warning_message") or ""
    warning = warning if isinstance(warning, str) else json.dumps(warning, sort_keys=True)
    messages = re.findall(rf"\bplate {plate}: found (?:NON_CRITICAL )?slicing warnings: ([^\r\n]*)", log)
    messages = [re.sub(r", no_check=[01]\s*$", "", message).strip() for message in messages]
    entry["warning_message"] = "\n".join(dict.fromkeys([*filter(None, messages), *warning.splitlines()]))


def _from_result(result: dict, plate: int, sha: str, cached: bool, folder: Path | None,
                 measurement: tuple[dict, dict[int, float]], version: str) -> SliceResult:
    if cached and folder is not None and (log_path := folder / "cli.log").is_file():
        _restore_warnings(result, plate, log_path.read_text())
    entry = _plate_entry(result, plate)
    measured, filament_data = measurement
    total_s = measured["total_s"]
    warning = entry.get("warning_message") or ""
    changes = entry.get("filament_change_times")
    def native_number(value):
        return value >= 0 if type(value) is int else type(value) is float and _finite(value)

    native = {}
    for label, times in (("task_times_ms", result.get("times")), ("plate_times_ms", entry.get("times"))):
        if isinstance(times, dict):
            native[label] = {name: value for name, value in times.items() if native_number(value)}
    if native_number(rss := result.get("peak_rss_mb")):
        native["peak_rss_mb"] = rss
    if native:
        native["source"] = "original_cached_slice" if cached else "fresh_slice"
    return SliceResult(
        plate=plate, total_s=total_s, model_s=float(entry.get("main_predication", total_s) or total_s),
        grams=measured["grams"], feature_s=measured["feature_s"],
        objects=[{"name": o.get("name"), "bbox": o.get("bbox")} for o in entry.get("objects", [])],
        sha256=sha, return_code=0, wall_s=measured["wall_s"], cached=cached,
        warning=warning if isinstance(warning, str) else json.dumps(warning, sort_keys=True),
        folder=folder, filament_g=filament_data, version=version, native_diagnostics=native,
        filament_changes=changes if _finite(changes, strict=True) else None,
        replaced_by_presets=(result.get("settings_replaced_by_presets")
                             or entry.get("settings_replaced_by_presets") or []),
    )


def _with_samples(result: SliceResult, samples: list[dict], runs: int) -> SliceResult:
    result.samples, result.runs = len(samples), runs
    if len(samples) > 1:
        times = [s["total_s"] for s in samples]
        grams = [s["grams"] for s in samples]
        result.noise_s, result.noise_g = max(times) - min(times), max(grams) - min(grams)
    return result


def cache_folder_name(data: bytes, plate: int, version: str, *, sha: str | None = None) -> str:
    sha = sha or hashlib.sha256(data).hexdigest()
    return f"{sha[:24]}-p{plate}-{''.join(c if c.isalnum() or c in '._-' else '_' for c in version)}"


class SliceProcesses:
    """Track active worker slicers so an interrupted search can stop them."""

    def __init__(self, max_slicers):
        self.lock, self.active, self.stopped, self.peak = Condition(), set(), Event(), 0
        self.max_slicers = max_slicers

    def acquire_cache(self, stream):
        while not self.stopped.is_set():
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                self.stopped.wait(0.1)
        raise RuntimeError("parallel search stopped")

    def start(self, command, **kwargs):
        with self.lock:
            with timed("slicer_slot_wait_s"):
                self.lock.wait_for(lambda: self.stopped.is_set() or len(self.active) < self.max_slicers)
            if self.stopped.is_set():
                raise RuntimeError("parallel search stopped")
            with timed("slicer_launch_s"):
                process = subprocess.Popen(command, **kwargs)
            self.active.add(process)
            self.peak = max(self.peak, len(self.active))
            return process

    def finished(self, process):
        with self.lock:
            self.active.discard(process)
            self.lock.notify()

    def stop(self):
        with self.lock:
            self.stopped.set()
            self.lock.notify_all()
            for process in self.active:
                process.kill()


@contextmanager
def parallel_slices(workers):
    # Leave worker slots for replay while Studio is still slicing.
    processes = SliceProcesses(min(workers, 4))
    with ThreadPoolExecutor(max_workers=workers + processes.max_slicers) as pool:
        try:
            yield pool, processes
        except BaseException:
            processes.stop()
            pool.shutdown(cancel_futures=True)
            raise


def _tail(proc: subprocess.CompletedProcess | str, n: int = 400) -> str:
    text = proc if isinstance(proc, str) else (proc.stdout or "") + (proc.stderr or "")
    return "\n".join(l for l in text.splitlines() if "Invalid T command (T65535)" not in l)[-n:]


def _with_application_tag(data: bytes) -> bytes | None:
    if not data.startswith(b"PK"):
        return None
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        try:
            name = primary_model_path(archive, set(archive.namelist()))
        except ValueError:
            return None
        if name is None or not name.endswith(".model"):
            return None
        scene = archive.read(name).decode("utf-8")
    match = re.search(r"<metadata\b[^>]*\bname=[\"']Application[\"'][^>]*>([^<]*)</metadata>", scene)
    if match and re.search(r"\d", match.group(1)):
        return None
    tag = studio_version()
    addition = f'<metadata name="Application">BambuStudio-{tag}</metadata>'
    if re.search(r"<metadata\b[^>]*\bname=[\"']BambuStudio:3mfVersion[\"'][^>]*>", scene) is None:
        addition += '<metadata name="BambuStudio:3mfVersion">1</metadata>'
    if match:
        scene = scene[:match.start()] + addition + scene[match.end():]
    else:
        opening = re.search(r"<model\b[^>]*>", scene)
        if opening is None:
            return None
        scene = scene[:opening.end()] + addition + scene[opening.end():]
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            if info.filename == name:
                target.writestr(info, scene.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
            elif info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                target.writestr(info, source.read(info), compress_type=zipfile.ZIP_DEFLATED)
            else:
                _copy_member(source, target, info, data, set())
    return buf.getvalue()


def _run_cli(data: bytes, plate: int, timeout: float, *, orca=False, package=False) -> tuple[Path, dict, str, tuple[dict, dict[int, float]]]:
    SLICES_DIR.mkdir(parents=True, exist_ok=True)
    app = orca_path() if orca else cli_path()
    work = Path(tempfile.mkdtemp(prefix="work-", dir=SLICES_DIR))
    try:
        src, data_dir = work / "input.3mf", work / "settings"
        src.write_bytes(data if orca else (_with_application_tag(data) or data))
        data_dir.mkdir()
        flags = ["--export-statistics", "--strict", "--allow-newer-file"] if orca else []
        if package:
            flags.extend(["--export-3mf", ORCA_PACKAGE])
        processes = slice_processes.get()
        with (nullcontext() if processes else timed("slicer_launch_s")):
            popen = (processes.start if processes else subprocess.Popen)(
                [str(app.resolve()), "--datadir", str(data_dir), "--slice", str(plate), "--outputdir", str(work), *flags, str(src)],
                cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        t0 = time.monotonic()
        try:
            metrics = ("slicer_subprocess_s",) + (() if (run_stats.get() or {}).get("in_export") else ("search_slicer_subprocess_s",))
            with timed(*metrics):
                out, err = popen.communicate(timeout=timeout)
        except BaseException as exc:
            popen.kill()
            popen.communicate()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError(f"slicing plate {plate} took longer than {timeout:.0f} s") from exc
            raise
        finally:
            if processes is not None:
                processes.finished(popen)
        log, rpath, wall = (out or "") + (err or ""), work / "result.json", time.monotonic() - t0
        engine = "OrcaSlicer" if orca else "Bambu Studio"
        result_path = work / f"plate_{plate}.statistics.json" if orca else rpath
        if orca and popen.returncode:
            raise RuntimeError(f"OrcaSlicer failed on plate {plate} (exit {popen.returncode}): {_tail(log)}")
        if not result_path.exists():
            if popen.returncode < 0:
                raise RuntimeError(f"slicing plate {plate} was stopped")
            raise RuntimeError(f"{engine} wrote no result (exit {popen.returncode}): {_tail(log)}")
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"invalid {result_path.name} on plate {plate}") from exc
        if orca:
            result = _orca_result(result, plate, log)
            result_path.unlink()
        else:
            if not isinstance(result, dict):
                raise _InvalidSliceResult(f"invalid result.json on plate {plate}: expected an object")
            if popen.returncode != 0 or result.get("return_code", 0) != 0:
                raise RuntimeError(f"Bambu Studio failed on plate {plate}: {result.get('error_string')} {_tail(log)}")
            _restore_warnings(result, plate, log)
        measurement = _sample(_plate_entry(result, plate), plate, wall)
        if not _nonempty_file(work / f"plate_{plate}.gcode"):
            raise RuntimeError(f"{engine} wrote no G-code for plate {plate}")
        if package and not _nonempty_file(work / ORCA_PACKAGE):
            raise RuntimeError(f"{engine} wrote no sliced package for plate {plate}")
        rpath.write_text(json.dumps(result))
        src.unlink()
        shutil.rmtree(data_dir, ignore_errors=True)
        return work, result, log, measurement
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def slice_bytes(data: bytes, plate: int, *, use_cache: bool = True, repeats: int = 1,
                timeout: float = 1800, gcode_dir: Path | None = None, cache_only: bool = False,
                before_fresh=None, orca=False, package=False) -> SliceResult | None:
    if repeats < 1:
        raise ValueError("at least one slice is required")
    if package and (not orca or use_cache or cache_only or gcode_dir is None or repeats != 1):
        raise ValueError("native package export requires one fresh Orca slice and a destination")
    sha = hashlib.sha256(data).hexdigest()
    version, executable = orca_identity() if orca else (studio_version(), None)

    def repeat_sample(result: dict, first: dict, measurement, expected) -> dict:
        entry, first_entry = _plate_entry(result, plate), _plate_entry(first, plate)
        if (w := entry.get("warning_message") or "") and w != (first_entry.get("warning_message") or ""):
            raise RuntimeError(f"new warning on repeated slice of plate {plate}: {w}")
        if subs := (result.get("settings_replaced_by_presets") or entry.get("settings_replaced_by_presets")):
            raise RuntimeError(f"settings replaced by presets on repeated slice of plate {plate}: {subs}")
        sample, actual = measurement
        if actual.keys() != expected.keys():
            raise RuntimeError(f"filament IDs changed on repeated slice of plate {plate}")
        return sample

    def run_fresh():
        if before_fresh is not None:
            before_fresh()
        return _run_cli(data, plate, timeout, orca=orca, package=package)

    def add_repeat(samples: list[dict], first: dict, filaments) -> None:
        work, current, _, measurement = run_fresh()
        try:
            samples.append(repeat_sample(current, first, measurement, filaments))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    if not use_cache and not cache_only:
        work, result, _, measurement = run_fresh()
        try:
            samples = [measurement[0]]
            if gcode_dir is not None:
                shutil.copyfile(work / f"plate_{plate}.gcode", gcode_dir / f"plate_{plate}.gcode")
            if package:
                shutil.move(work / ORCA_PACKAGE, gcode_dir / ORCA_PACKAGE)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        while len(samples) < repeats:
            add_repeat(samples, result, measurement[1])
        measured = _from_result(result, plate, sha, False, gcode_dir, measurement, version)
        measured.gcode_compressed = False
        return _with_samples(measured, samples, repeats)

    if orca:
        cache_identity = f"orca-result-2-statistics-{ORCA_STATISTICS_SCHEMA}-{version}-{executable}"
    else:
        app = cli_path().resolve()
        cache_identity = f"{version}-{_executable_digest(app, _executable_stamp(app))}"
    folder = SLICES_DIR / cache_folder_name(data, plate, cache_identity, sha=sha)
    SLICES_DIR.mkdir(parents=True, exist_ok=True)
    with (SLICES_DIR / f".{folder.name}.lock").open("a") as lock:
        if (processes := slice_processes.get()) is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            processes.acquire_cache(lock)
        meta_path, samples, compressed = folder / "meta.json", [], True
        try:
            meta, result_bytes = json.loads(meta_path.read_text()), (folder / "result.json").read_bytes()
            result, saved = json.loads(result_bytes), meta["samples"]
            if (meta.get("schema") == 4 and meta["sha256"] == sha and meta["plate"] == plate
                    and meta["version"] == version and result.get("return_code", 0) == 0
                    and meta["result_sha256"] == hashlib.sha256(result_bytes).hexdigest()
                    and isinstance(saved, list) and saved
                    and all(_finite(s[k], positive=True) for s in saved for k in ("total_s", "grams"))
                    and all(_finite(s["wall_s"]) for s in saved)):
                measurement = _sample(_plate_entry(result, plate), plate, saved[0]["wall_s"])
                checked = _from_result(result, plate, sha, True, folder, measurement, version)
                if (gcode := checked.gcode_path) and checked.total_s == saved[0]["total_s"] and checked.grams == saved[0]["grams"]:
                    gcode_sha = meta["gcode_sha256"]
                    read_verified_gcode(gcode, gcode_sha, read=False)
                    samples, compressed = saved, gcode.suffix == ".gz"
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, _InvalidSliceResult, AttributeError,
                OverflowError, EOFError, zlib.error) as exc:
            logging.getLogger(__name__).debug("Ignoring slice cache %s: %s", folder, exc)

        cached, previous_samples = bool(samples), len(samples)
        if cache_only and len(samples) < repeats:
            return None
        if not cached:
            work, result, log, measurement = run_fresh()
            try:
                result_bytes, gcode, content = (work / "result.json").read_bytes(), work / f"plate_{plate}.gcode", hashlib.sha256()
                with open(gcode, "rb") as fi, gzip.open(work / f"plate_{plate}.gcode.gz", "wb", compresslevel=1) as fo:
                    while chunk := fi.read(1024 * 1024):
                        content.update(chunk)
                        fo.write(chunk)
                gcode_sha = content.hexdigest()
                gcode.unlink()
                (work / "cli.log").write_text(log)
                samples.append(measurement[0])
                if folder.exists():
                    shutil.rmtree(folder)
                os.replace(work, folder)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        while len(samples) < repeats:
            add_repeat(samples, result, measurement[1])
        if len(samples) != previous_samples:
            write_json_atomic(meta_path, {
                "schema": 4, "sha256": sha, "result_sha256": hashlib.sha256(result_bytes).hexdigest(),
                "plate": plate, "version": version, "gcode_sha256": gcode_sha,
                "created": time.time(), "samples": samples,
            })
        measured = checked if cached else _from_result(result, plate, sha, False, folder, measurement, version)
        measured.gcode_sha256, measured.gcode_compressed = gcode_sha, compressed
        return _with_samples(measured, samples, len(samples) - previous_samples)


def slice_file(path: str | os.PathLike, plate: int, **kw) -> SliceResult:
    p = Path(path)
    if (size := p.stat().st_size) > MAX_PROJECT_SIZE:
        raise ValueError(f"Project file too large: {size} bytes (max {MAX_PROJECT_SIZE})")
    return slice_bytes(p.read_bytes(), plate, **kw)


def slice_issues(result: SliceResult, expected_warning: str) -> list[str]:
    issues = ([f"slicer exit code {result.return_code}"] if result.return_code else [])
    if result.replaced_by_presets:
        issues.append(f"settings replaced by presets: {result.replaced_by_presets}")
    new_warnings = set((result.warning or "").splitlines()) - set((expected_warning or "").splitlines())
    if any(w.strip() for w in new_warnings):
        issues.append("new slicer warning: " + " ".join(sorted(new_warnings)).strip())
    return issues


class SliceTimeMismatch(RuntimeError):
    pass


def check_fresh_slice(result: SliceResult, record: dict) -> None:
    if not isinstance(warning := record.get("warning", ""), str):
        raise ValueError("invalid slicer warning in provenance")
    issues = slice_issues(result, warning)
    if (version := record.get("slicer_version")) is not None and result.version != version:
        issues.append(f"slicer version {result.version} differs from {version}")
    if "filament_g" in record:
        expected = record["filament_g"]
        if not isinstance(expected, dict) or any(not _finite(g, strict=True) for g in expected.values()):
            raise ValueError("invalid per-filament grams in provenance")
        if set(map(str, expected)) != set(map(str, result.filament_g)):
            issues.append("filament IDs differ from provenance")
    if issues:
        raise RuntimeError(f"verification failed on plate {result.plate}: " + ", ".join(issues))


def check_slice(result: SliceResult, record: dict) -> None:
    if not isinstance(warning := record.get("warning", ""), str):
        raise ValueError("invalid slicer warning in provenance")
    issues = slice_issues(result, warning)
    if (version := record.get("slicer_version")) is not None and result.version != version:
        issues.append(f"slicer version {result.version} differs from {version}")
    if not _finite(tolerance := record.get("tolerance_s", result.tolerance_s), strict=True):
        raise ValueError("invalid time tolerance in provenance")
    time_issue = None
    for key, actual, tol, unit in (("time_s", result.total_s, tolerance, "s"), ("grams", result.grams, MASS_TOLERANCE_G, "g")):
        if not _finite(expected := record.get(key), positive=True, strict=True):
            raise ValueError(f"invalid {key} in provenance")
        low = high = expected
        if key == "time_s" and "time_range_s" in record:
            tr = record["time_range_s"]
            if not (isinstance(tr, list) and len(tr) == 2
                    and all(_finite(v, positive=True, strict=True) for v in tr) and tr[0] <= expected <= tr[1]):
                raise ValueError("invalid time range in provenance")
            low, high = tr
        if (diff := max(low - actual, actual - high, 0)) > tol:
            msg = f"{key} differs by {diff:.3f}{unit} (tolerance {tol:g}{unit})"
            if key == "time_s":
                time_issue = msg
            else:
                issues.append(msg)
    if "filament_g" in record:
        expected = record["filament_g"]
        if not isinstance(expected, dict) or any(not _finite(g, strict=True) for g in expected.values()):
            raise ValueError("invalid per-filament grams in provenance")
        exp, act = {str(k): g for k, g in expected.items()}, {str(k): g for k, g in result.filament_g.items()}
        if exp.keys() != act.keys():
            issues.append("filament IDs differ from provenance")
        issues.extend(f"filament {k} usage differs from provenance" for k in exp.keys() & act.keys()
                      if not math.isfinite(act[k]) or abs(exp[k] - act[k]) > MASS_TOLERANCE_G)
    if issues:
        raise RuntimeError(f"verification failed on plate {result.plate}: " + ", ".join(issues))
    if time_issue:
        raise SliceTimeMismatch(f"verification failed on plate {result.plate}: {time_issue}")
