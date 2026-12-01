"""Empirical calibration from logged real prints."""

from __future__ import annotations

import fcntl
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from .runtime import write_json_atomic


def log_root() -> Path:
    return Path(os.environ.get("OPT3MF_CACHE", Path.home() / ".cache" / "opt3mf")) / "prints"


def record(entry: dict) -> Path:
    sha, plate = entry.get("sha256"), entry.get("plate")
    if sha is None or plate is None:
        raise ValueError("entry must contain 'sha256' and 'plate'")
    root = log_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{sha[:12]}_p{plate}.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        logs = json.loads(path.read_text()) if path.exists() else []
        logs = [logs] if isinstance(logs, dict) else logs
        if not isinstance(logs, list):
            raise ValueError(f"invalid print log {path}")
        logs.append(entry)
        write_json_atomic(path, logs, indent=2)
    return path


def load_all() -> list[dict]:
    if not (root := log_root()).exists():
        return []
    entries: list[dict] = []
    for p in sorted(root.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except (ValueError, OSError) as exc:
            print(f"Skipping print log {p.name}: {exc}", file=sys.stderr)
            continue
        for entry in (data if isinstance(data, list) else [data]):
            temps = entry.get("temperatures") if isinstance(entry, dict) else None
            valid_temps = temps is None or (
                isinstance(temps, dict) and all(
                    isinstance(vs, list) and all(not isinstance(v, bool) and isinstance(v, (int, float))
                                                 and _as_number(v) is not None for v in vs)
                    for vs in temps.values()))
            if not isinstance(entry, dict) or not valid_temps:
                print(f"Skipping malformed print log entry in {p.name}", file=sys.stderr)
                continue
            entries.append(entry)
    return sorted(entries, key=lambda e: tuple(str(e.get(k, "")) for k in ("timestamp", "sha256", "plate")))


def nozzle_of(settings: dict) -> str:
    value = settings.get("nozzle_diameter", "0.4")
    if isinstance(value, list):
        value = value[0] if value else "0.4"
    return str(value)


def parse_dimensions(text: str | None) -> tuple[float, float, float] | None:
    if text is None:
        return None
    norm = text.lower().replace("×", "x")
    for sep in ("x", " ", ","):
        parts = norm.replace(sep, " ").split() if sep != " " else norm.split()
        if len(parts) == 3:
            try:
                nums = tuple(float(p) for p in parts)
                if all(math.isfinite(n) and n > 0 for n in nums):
                    return nums
            except ValueError:
                continue
    return None


def _norm_issue(text: str) -> str:
    return text.strip().lower().replace(" ", "-").replace("_", "-")


def _as_number(raw) -> float | None:
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    try:
        value = float(raw.rstrip("%") if isinstance(raw, str) else raw)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


_BED_KEYS = {
    "cool plate": "cool_plate_temp", "engineering plate": "eng_plate_temp",
    "high temp plate": "hot_plate_temp", "smooth pei plate": "hot_plate_temp",
    "textured pei plate": "textured_plate_temp", "supertack plate": "supertack_plate_temp",
    "bambu cool plate supertack": "supertack_plate_temp",
}


def profile_temperatures(settings: dict) -> dict:
    keys = {"nozzle": "nozzle_temperature", "first_nozzle": "nozzle_temperature_initial_layer"}
    if bed_key := _BED_KEYS.get(str(settings.get("curr_bed_type") or "").strip().casefold()):
        keys.update(bed=bed_key, first_bed=bed_key + "_initial_layer")
    temps = {}
    for name, key in keys.items():
        if (raw := settings.get(key)) is not None:
            nums = [_as_number(v) for v in (raw if isinstance(raw, (list, tuple)) else [raw])]
            if nums and all(v is not None for v in nums):
                temps[name] = nums
    return temps


def _fuzzy_match(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    return al in bl or bl in al


def matches(entry: dict, printer: str | None = None, nozzle: str | None = None, filament: str | None = None) -> bool:
    if printer is not None and not ((ep := str(entry.get("printer") or "")) and _fuzzy_match(printer, ep)):
        return False
    if nozzle is not None:
        en, nn = str(entry.get("nozzle", "")).strip(), str(nozzle).strip()
        try:
            if abs(float(en) - float(nn)) > 1e-6:
                return False
        except (ValueError, TypeError):
            if en != nn:
                return False
    if filament is not None:
        ef = [ef] if isinstance(ef := entry.get("filaments"), str) else ef
        if not isinstance(ef, (list, tuple)) or not ef or not any(_fuzzy_match(filament, str(f)) for f in ef):
            return False
    return True


def matches_all(entries: list[dict], printer: str | None = None, nozzle: str | None = None,
                filament: str | None = None) -> list[dict]:
    return [e for e in entries if matches(e, printer, nozzle, filament)]


def setup_key(printer, nozzle, filaments, machine=None, temperatures=None) -> tuple:
    filaments = [filaments] if isinstance(filaments, str) else (filaments if isinstance(filaments, (list, tuple)) else [])
    temp_key = (tuple(sorted((k, tuple(v)) for k, v in temperatures.items() if isinstance(v, (list, tuple))))
                if isinstance(temperatures, dict) else ())
    return (str(printer or "").strip().casefold(), _as_number(nozzle),
            tuple(str(f).strip().casefold() for f in filaments), str(machine or "").strip().casefold(), temp_key)


def _entry_setup(entry: dict) -> tuple:
    return setup_key(entry.get("printer"), entry.get("nozzle"), entry.get("filaments"),
                     entry.get("machine"), entry.get("temperatures"))


def matching_setup(entries: list[dict], printer, nozzle, filaments, machine=None, temperatures=None) -> list[dict]:
    key = setup_key(printer, nozzle, filaments, machine, temperatures)
    return [e for e in entries if _entry_setup(e) == key]


def optimizer_setup(entries, project, info, machine, *, require_exact_inference):
    printer, filaments = info["printer"], info["filaments"]
    nozzle, temps = nozzle_of(project.settings_snapshot()), profile_temperatures(project.print_settings)
    if not machine:
        setup = setup_key(printer, nozzle_of(project.print_settings), filaments)[:3]
        names = {e["machine"] for e in entries if e.get("machine") and _entry_setup(e)[:3] == setup}
        if len(names) == 1:
            inferred = names.pop()
            matched = matching_setup(entries, printer, nozzle, filaments, inferred, temps)
            if matched or not require_exact_inference:
                return inferred, matched
    return machine, matching_setup(entries, printer, nozzle, filaments, machine, temps)


def validated_flow(entries: list[dict]) -> float:
    """Highest logged cap reached by sliced paths on a completed, identified print."""
    return max((cap for e in entries if e.get("flow_evidence_version") == 2 and e.get("machine")
                and e.get("outcome") == "ok" and all(e.get(key, "") in ("", []) for key in ("issue", "issues"))
                and (_as_number(e.get("real_time_s")) or 0) > 0
                and (_as_number(e.get("flow_near_cap_s")) or 0) >= 5 and (cap := _as_number(e.get("flow_cap"))) is not None),
               default=0.0)


def _ratios(entries: list[dict], actual: str, predicted: str) -> list[float]:
    return [real / est for e in entries
            if e.get("prediction_setup_verified") and e.get("outcome", "ok") == "ok"
            and (real := _as_number(e.get(actual))) and (est := _as_number(e.get(predicted)))
            and real > 0 and est > 0 and math.isfinite(real / est)]


def _scale(ratios: list[float], min_samples: int, lo: float = 0.5, hi: float = 2.0) -> dict:
    n = len(ratios)
    calibrated = n >= max(1, min_samples)
    return {"scale": round(max(lo, min(hi, median(ratios))), 3) if calibrated else 1.0,
            "samples": n, "tier": "PHYSICAL_CALIBRATED" if calibrated else "UNCALIBRATED",
            "median_error_pct": round(100.0 * median(abs(r - 1) for r in ratios), 3) if n else None}


def time_scale(entries: list[dict], min_samples: int = 1) -> dict:
    return _scale(_ratios(entries, "real_time_s", "predicted_time_s"), min_samples)


def filament_scale(entries: list[dict], min_samples: int = 3) -> dict:
    return _scale(_ratios(entries, "real_total_grams", "predicted_grams"), min_samples)


def time_holdout(entries: list[dict]) -> dict:
    return _holdout(entries, "real_time_s", "predicted_time_s")


def _holdout(entries: list[dict], actual: str, estimate: str) -> dict:
    previous, raw, calibrated = {}, [], []
    for e in sorted(entries, key=lambda item: str(item.get("timestamp", ""))):
        if ratio := _ratios([e], actual, estimate):
            train = previous.setdefault(_entry_setup(e), [])
            if len(train) >= 3:
                raw.append(abs(1 - ratio[0]) * 100)
                calibrated.append(abs(_scale(train, 3)["scale"] - ratio[0]) * 100)
            train.extend(ratio)
    return {"samples": len(raw), "raw_median_error_pct": round(median(raw), 2) if raw else None,
            "calibrated_median_error_pct": round(median(calibrated), 2) if raw else None}


def prediction_scales(entries: list[dict]) -> tuple[dict, dict]:
    """Disable a correction if forward-held-out predictions got worse."""
    outputs = []
    for scale, actual, predicted in (
        (time_scale(entries, min_samples=3), "real_time_s", "predicted_time_s"),
        (filament_scale(entries), "real_total_grams", "predicted_grams"),
    ):
        holdout = _holdout(entries, actual, predicted)
        if holdout["samples"] and holdout["calibrated_median_error_pct"] > holdout["raw_median_error_pct"]:
            scale = {**scale, "scale": 1.0, "applied": False, "tier": "UNCALIBRATED"}
        outputs.append({**scale, "holdout": holdout})
    return outputs[0], outputs[1]


def _dimensions(values):
    if isinstance(values, (list, tuple)) and len(values) == 3:
        dims = tuple(map(_as_number, values))
        return dims if all(v and v > 0 for v in dims) else None
    return None


def experiment_results(entries: list[dict]) -> list[dict]:
    """Compare logged baseline and optimized runs on the same declared setup."""
    pairs = {}
    for e in entries:
        if (exp := e.get("experiment")) and (var := e.get("variant")) in ("baseline", "optimized"):
            pairs.setdefault((exp, _entry_setup(e)), {}).setdefault(var, []).append(e)

    def summarize(group):
        completed = [e for e in group if e.get("outcome") == "ok"]
        errors = [tuple(a - b for a, b in zip(act, exp)) for e in completed
                  if e.get("prediction_setup_verified") and (act := _dimensions(e.get("dimensions_mm")))
                  and (exp := _dimensions(e.get("predicted_dimensions_mm")))]
        return {
            "runs": len(group), "failures": sum(e.get("outcome") != "ok" for e in group),
            "defective": sum(bool(_issues(e)) for e in group),
            **{m: median(vs) if (vs := [v for e in completed if (v := _as_number(e.get(m))) and v > 0]) else None
               for m in ("real_time_s", "real_grams", "real_total_grams", "failure_load_n")},
            "deposition_measurements": [
                {"strategy": e["toolpath_strategy"], "gcode_sha256": e["sliced_package"]["gcode_sha256"],
                 "thermal_history": e.get("thermal_history"), "failure_load_n": e.get("failure_load_n"),
                 "load_cases": e.get("load_cases"), "outcome": e.get("outcome")}
                for e in group if e.get("toolpath_strategy") and e.get("prediction_setup_verified")
                and (e.get("sliced_package") or {}).get("gcode_sha256")],
            "dimension_error_mm": [round(median(axis), 3) for axis in zip(*errors)],
        }

    return [{"experiment": name, "machine": key[3], **{k: summarize(v) for k, v in variants.items()}}
            for (name, key), variants in pairs.items() if set(variants) == {"baseline", "optimized"}]


def dimension_scale(entries: list[dict], min_samples: int = 1) -> dict:
    ratios = [actual[idx] / predicted[idx] for e in entries
              if e.get("prediction_setup_verified") and e.get("outcome", "ok") == "ok"
              and (actual := _dimensions(e.get("dimensions_mm")))
              and (predicted := _dimensions(e.get("predicted_dimensions_mm")))
              for idx in (max(range(3), key=lambda i: predicted[i]),)]
    return _scale(ratios, min_samples, 0.8, 1.2)


def _issues(entry: dict) -> list:
    values = entry.get("issues") or entry.get("issue") or []
    return [values] if isinstance(values, str) else values if isinstance(values, list) else []


def defect_caps(entries: list[dict]) -> dict[str, float]:
    """Apply a ceiling only after a declared single-setting paired experiment."""
    from .search import A1_MINI_CATALOG

    object_keys = {k["key"] for k in A1_MINI_CATALOG if k["scope"] == "object"}
    controls = {}
    for e in entries:
        if (e.get("experiment") and e.get("variant") == "baseline" and e.get("outcome") == "ok"
                and not _issues(e) and e.get("machine") and e.get("temperatures")):
            controls.setdefault((e["experiment"], _entry_setup(e)), []).append(e)
    caps = {}
    for e in entries:
        key, oid = e.get("confirmed_knob"), e.get("confirmed_object_id")
        if (not key or not _issues(e) or e.get("variant") != "optimized"
                or e.get("changed_settings") != [key] or (key in object_keys and not isinstance(oid, str))):
            continue
        val_of = (lambda rec: _as_number((rec.get("object_knobs") or {}).get(oid, {}).get(key))
                  if key in object_keys else _as_number((rec.get("knobs") or {}).get(key)))
        if (value := val_of(e)) is not None:
            for ctrl in controls.get((e.get("experiment"), _entry_setup(e)), ()):
                if (before := val_of(ctrl)) is not None and before < value:
                    caps[key] = min(caps.get(key, value), value)
    return caps


def format_caps(caps: dict[str, float]) -> str:
    return ", ".join(f"{k}<{caps[k]:g}" for k in sorted(caps))


def apply_caps(catalog: list[dict], caps: dict[str, float]) -> tuple[list[dict], list[str]]:
    new_catalog, notes = [], []
    for knob in catalog:
        if (key := knob.get("key", "")) not in caps:
            new_catalog.append(dict(knob))
            continue
        cap = caps[key]
        vals = knob.get("values", [])
        numeric = sorted((fv, v) for v in vals if (fv := _as_number(str(v))) is not None and fv < cap)
        kept = [v for v in vals if _as_number(str(v)) is None] + [v for _, v in numeric]
        if kept:
            new_catalog.append({**knob, "values": kept})
            notes.append(f"calibration: {key} capped below {cap:g} (logged defect)")
        else:
            notes.append(f"calibration: {key} has no trial values below {cap:g} (logged defect)")
    return new_catalog, sorted(notes)


def predict(time_s: float, grams: float | None, scale: dict, mass: dict | None = None) -> dict:
    s = scale.get("scale", 1.0)
    return {
        "calibrated_time_s": round(time_s * s, 1),
        "calibrated_grams": round(grams * mass["scale"], 2) if grams is not None and mass and mass["samples"] >= 3 else None,
        "scale": s, "samples": scale.get("samples", 0), "tier": scale.get("tier", "UNCALIBRATED"),
    }


def summary(entries: list[dict] | None = None, **match) -> dict:
    filtered = matches_all(load_all() if entries is None else entries, **match)
    issues = Counter(_norm_issue(str(raw)) for e in filtered for raw in _issues(e))
    return {
        "samples": len(filtered), **{k: sum(e.get("outcome") == k for e in filtered) for k in ("ok", "partial", "failed")},
        "time_scale": time_scale(filtered), "time_holdout": time_holdout(filtered),
        "filament_scale": filament_scale(filtered), "filament_holdout": _holdout(filtered, "real_total_grams", "predicted_grams"),
        "experiments": experiment_results(filtered), "dimension_scale": dimension_scale(filtered),
        "issues": dict(sorted(issues.items())), "caps": defect_caps(filtered),
    }
