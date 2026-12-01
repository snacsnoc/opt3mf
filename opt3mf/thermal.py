"""Estimate local cooling and reheating from motion replay."""

import hashlib
import json
import math
from bisect import bisect_right
from statistics import median

from .gcode import road_z
from .runtime import timed
from .section_scoring import PART


@timed("thermal_history_s")
def history(a, trace, tau=(2.0, 8.0), ambient=25.0):
    if a.deposit_start_s is None:
        raise ValueError("thermal history requires timed deposition")
    fan_tau = 0.5

    def advance(ev, t):
        prev, temp, target, fan, duty, clock = ev
        dt = max(0.0, t - prev)
        ramp = -math.expm1(-dt / fan_tau)
        return (target + (temp - target) * math.exp(-dt / 6.0),
                fan + (duty - fan) * ramp,
                clock + dt + 0.8 * (dt * duty + (fan - duty) * fan_tau * ramp) / 255)

    events = [(0.0, ambient, ambient, 0.0, 0.0, 0.0)]
    for t, kind, value in a.process_events:
        prev = events[-1]
        temp, fan, clock = advance(prev, t)
        events.append((t, temp, value if kind == "temperature" else prev[2],
                       fan, value if kind == "fan" else prev[4], clock))
    times = [r[0] for r in events]

    tau = tuple(tau)
    nt = len(tau)
    cells = {}
    thermal_contact, hot, interlayer_heat, lateral_hot = ([0.] * nt for _ in range(4))
    interlayer_length = length = deposited_length = 0.
    for index, m in enumerate(trace):
        if (m.feature not in PART or m.layer < 1 or m.first_segment >= len(a.feat)
                or m.end[3] <= m.start[3] or m.temperature is None):
            continue
        i = m.first_segment
        if a.features[a.feat[i]] != m.feature or a.deposit_start_s[i] < 0:
            continue
        end = trace[index + 1].first_segment if index + 1 < len(trace) else len(a.feat)
        for j in range(i, end):
            now, dist = a.deposit_start_s[j], a.path_length_xy[j]
            z0, z1 = road_z(a, j)
            n = max(1, math.ceil(dist / 0.8))
            step = dist / n
            for k in range(n):
                f = (k + 0.5) / n
                x = a.x0[j] + (a.x1[j] - a.x0[j]) * f
                y = a.y0[j] + (a.y1[j] - a.y0[j]) * f
                cx, cy = math.floor(x / 0.8), math.floor(y / 0.8)
                t, top = now + f * a.time[j], z0 + f * (z1 - z0)
                deposited_length += step
                nozzle, _, clock = advance(events[bisect_right(times, t) - 1], t)
                contacts = []
                keys = [((cx + dx, cy + dy), m.layer) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
                keys.append(((cx, cy), m.layer - 1))
                for key in keys:
                    road = cells.get(key)
                    if road is None:
                        continue
                    stamp, temps, z, along, time, px, py = road
                    distance = math.hypot(x - px, y - py)
                    if distance > 0.8:
                        continue
                    stacking = abs(top - a.height[j] - z) <= 0.02
                    if not stacking and (key[1] != m.layer or abs(z - top) > 0.02
                                         or (deposited_length - along < 0.8 and t - time < 0.25)):
                        continue
                    contacts.append((max(0., clock - stamp), temps, stacking, distance))

                mixed = []
                for idx, base in enumerate(tau):
                    stacked = lateral = -math.inf
                    for elapsed, temps, stacking, distance in contacts:
                        prior = ambient + (temps[idx] - ambient) * math.exp(-elapsed / base)
                        if stacking:
                            stacked = max(stacked, prior)
                        else:
                            lateral = max(lateral, ambient + (prior - ambient) * (1 - distance / 0.8))
                    contact = max(stacked, lateral) if contacts else ambient
                    mixed.append(0.5 * (contact + nozzle))
                    if lateral > 80:
                        lateral_hot[idx] += step
                    if stacked != -math.inf:
                        interlayer_heat[idx] += (stacked - ambient) * step
                    if contacts:
                        thermal_contact[idx] += (contact - ambient) * step
                        if contact > 80:
                            hot[idx] += step
                if contacts:
                    length += step
                    if any(stacking for _, _, stacking, _ in contacts):
                        interlayer_length += step
                cells[((cx, cy), m.layer)] = (clock, mixed, top, deposited_length, t, x, y)

    return dict(
        model="lumped exponential cooling, mixed bead contact, lagged nozzle setpoint",
        calibrated=False, ambient_C=ambient, nozzle_tau_s=6.0, fan_tau_s=fan_tau,
        sensitivity=[dict(
            cooling_tau_s=base, contact_length_mm=length,
            mean_prior_C=ambient + thermal_contact[i] / length if length else None,
            prior_above_80C_mm=hot[i], lateral_above_80C_mm=lateral_hot[i],
            interlayer_contact_mm=interlayer_length,
            mean_interlayer_prior_C=ambient + interlayer_heat[i] / interlayer_length if interlayer_length else None,
        ) for i, base in enumerate(tau)],
    )


def compare(parent, candidate):
    """Compare paired proxies across cooling assumptions without assigning a strength."""
    baseline = parent["sensitivity"]
    if not baseline or len(baseline) != len(candidate["sensitivity"]):
        return "unresolved"
    rows = list(zip(baseline, candidate["sensitivity"]))
    if any(x["mean_interlayer_prior_C"] is None or y["mean_interlayer_prior_C"] is None for x, y in rows):
        return "unresolved"
    if any(y["mean_interlayer_prior_C"] < x["mean_interlayer_prior_C"] - 1
           or y["interlayer_contact_mm"] < 0.99 * x["interlayer_contact_mm"]
           or y["lateral_above_80C_mm"] > x["lateral_above_80C_mm"] + 0.8 for x, y in rows):
        return "modeled tradeoff"
    return "within modeled limits"


def native_settings_changed(stock, candidate):
    return any(stock.print_settings.get(k) != candidate.print_settings.get(k) for k in (
        "slow_down_layer_time", "slow_down_for_layer_cooling", "fan_min_speed", "fan_max_speed",
        "nozzle_temperature", "nozzle_temperature_initial_layer"))


def native_comparator(stock_path, taus):
    from functools import cache
    from .runtime import replay_with_paths

    @cache
    def stock_history():
        _, _, traced, paths = replay_with_paths(stock_path)
        return history(traced, paths, taus)

    def compare_native(path, traced=None, paths=None):
        if stock_path is None or path is None:
            return "unresolved"
        if traced is None:
            _, _, traced, paths = replay_with_paths(path)
        return compare(stock_history(), history(traced, paths, taus))

    return compare_native


def cooling_observation(path, gcode_sha, machine):
    """Fit effective cooling on a measured, constant-fan interval after deposition."""
    if not path.is_file():
        return None
    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or not machine or not gcode_sha
            or data.get("machine") != machine or data.get("gcode_sha256") != gcode_sha):
        raise ValueError("thermal trace does not match this printed G-code and physical printer")
    try:
        ambient, fan = float(data["ambient_C"]), float(data["constant_fan_pwm"])
        samples = [(float(t), float(temp)) for t, temp in data["cooling_samples_s_C"]]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid thermal trace fields: expected ambient_C, constant_fan_pwm and cooling_samples_s_C pairs") from exc
    if (len(samples) < 3 or not math.isfinite(ambient) or not 0 <= fan <= 255
            or not all(math.isfinite(t) and t >= 0 and math.isfinite(v) and v > ambient for t, v in samples)
            or any(a[0] >= b[0] for a, b in zip(samples, samples[1:]))):
        raise ValueError("thermal trace requires ordered finite observations above ambient")
    ts, ys = zip(*((t, math.log(v - ambient)) for t, v in samples))
    tm, ym = sum(ts) / len(ts), sum(ys) / len(ys)
    slope = sum((t - tm) * (y - ym) for t, y in zip(ts, ys)) / sum((t - tm) ** 2 for t in ts)
    if slope >= 0:
        raise ValueError("recorded surface temperatures do not show a cooling interval")
    residual = sum((y - ym - slope * (t - tm)) ** 2 for t, y in zip(ts, ys))
    return dict(
        tau_still_air_s=-(1 + 0.8 * fan / 255) / slope, ambient_C=ambient, constant_fan_pwm=fan,
        samples=len(samples), r_squared=1 - residual / sum((y - ym) ** 2 for y in ys),
        gcode_sha256=gcode_sha, trace_sha256=hashlib.sha256(raw).hexdigest(),
    )


def matched_cooling(entries):
    rates = [
        obs["tau_still_air_s"]
        for e in entries
        if e.get("outcome") == "ok" and e.get("prediction_setup_verified") and e.get("machine")
        and (obs := e.get("cooling_observation")) and obs.get("gcode_sha256")
        and obs["gcode_sha256"] == (e.get("sliced_package") or {}).get("gcode_sha256")
        and isinstance(obs.get("r_squared"), (int, float)) and 0.9 <= obs["r_squared"] <= 1
        and isinstance(obs.get("tau_still_air_s"), (int, float)) and 0 < obs["tau_still_air_s"] < math.inf
    ]
    return (tuple(sorted({min(rates), median(rates), max(rates)})), len(rates)) if rates else ((2.0, 8.0), 0)
