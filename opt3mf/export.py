"""Publish verified output files together and restore prior files on failure."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _owns_companion(destination, sidecar, existing_sha):
    try:
        prior = json.loads(sidecar.read_text())
        records = (prior.get(k) or {} for k in
                   ("sliced_package", "inner_walls", "raw_gcode", "raw_gcode_provenance"))
        return any(previous.get("package") == destination.name
                   and previous.get("package_sha256") == existing_sha for previous in records)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _owns_report(report, artifact):
    try:
        prior = json.loads(report.read_text())
        return type(prior.get("plate")) is int and prior.get("output_sha256") == _file_hash(artifact)
    except (OSError, ValueError, AttributeError):
        return False


def _pending_receipt(destination):
    return destination.with_name(f".{destination.name}.opt3mf.pending")


def _check_destination(destination, owns):
    if destination.is_symlink():
        return False, None
    if not destination.exists():
        return True, None
    if not destination.is_file():
        return False, None
    sha = _file_hash(destination)
    try:
        known = _pending_receipt(destination).read_text().splitlines()
    except FileNotFoundError:
        known = ()
    return sha in known or owns(sha), sha


def check_output_companions(companions, reports=()):
    prior_hashes = {}

    def check(destination, owns, kind):
        allowed, sha = _check_destination(destination, owns)
        if not allowed:
            raise ValueError(f"refusing to replace unrelated {kind} {destination}")
        if sha is not None:
            prior_hashes[destination] = sha

    for companion, report in companions:
        check(companion, lambda sha: _owns_companion(companion, report, sha), "companion")
    for report, artifact in reports:
        check(report, lambda _: _owns_report(report, artifact), "provenance")
    return prior_hashes


def publish_files(files: list[tuple[Path, Path]], obsolete=(), *, companions=(), reports=()) -> None:
    with ExitStack() as stack:
        destinations = [dst for _, dst in files] + [dst for dst, _, _ in obsolete]
        locks = {dst: dst.with_name(f".{dst.name}.opt3mf.lock") for dst in destinations}
        for path in sorted({lock.parent.resolve() / lock.name for lock in locks.values()}):
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)

        pending = {dst: _pending_receipt(dst) for dst in locks}
        prior_hashes = check_output_companions(companions, reports)

        backups = {}
        for staged, destination in files:
            backup = staged.with_name(staged.name + ".previous")
            if destination.exists() or destination.is_symlink():
                os.link(destination, backup, follow_symlinks=False)
                backups[destination] = backup
        stale = {}
        for destination, sidecar, backup in obsolete:
            key = destination.parent.resolve() / destination.name
            stale.setdefault(key, []).append((destination, sidecar, backup))
        owned = []
        for claims in stale.values():
            destination, _, backup = claims[0]
            if not destination.is_file() or destination.is_symlink():
                continue
            allowed, sha = _check_destination(destination, lambda sha: any(
                _owns_companion(destination, sidecar, sha) for _, sidecar, _ in claims
            ))
            if allowed and sha is not None:
                prior_hashes[destination] = sha
                os.link(destination, backup)
                backups[destination] = backup
                owned.append(destination)
            else:
                print(f"  Existing file at {destination} belongs to an earlier or separate run.")
        protected = {path for path, _ in (*companions, *reports)}
        for staged, destination in files:
            if destination not in protected:
                continue
            # A retry may see either version before the matching files are in place.
            receipt = staged.with_name(staged.name + ".pending")
            receipt.write_text(f"{prior_hashes.get(destination, '')}\n{_file_hash(staged)}\n")
            receipt.replace(pending[destination])
        published = []
        try:
            for destination in owned:
                destination.unlink()
                published.append(destination)
            for staged, destination in files:
                staged.replace(destination)
                published.append(destination)
        except BaseException:
            for destination in reversed(published):
                if destination in backups:
                    os.replace(backups[destination], destination)
                else:
                    destination.unlink()
            raise
        for receipt in pending.values():
            receipt.unlink(missing_ok=True)


def output_provenance(path: Path) -> Path:
    if path.suffix.lower() == ".gcode":
        return path.with_name(path.name + ".provenance.json")
    return path.with_suffix(".provenance.json")


def replay_breakdown(stock_s, stock_features, winner_s, winner_features):
    if stock_s is None or winner_s is None or not stock_features or not winner_features:
        return None
    total = round((winner_s - stock_s) * 10)
    changes = {name: round((winner_features.get(name, 0) - stock_features.get(name, 0)) * 10)
               for name in stock_features.keys() | winner_features.keys()}
    ordered = sorted(changes, key=lambda name: (changes[name], name))
    savings = [name for name in ordered if changes[name] < 0][:2]
    regressions = [name for name in reversed(ordered) if changes[name] > 0][:2]
    shown = savings + regressions
    # Derive the remainder at display precision so the printed lines add up.
    return {"stock_s": stock_s, "winner_s": winner_s, "delta_s": total / 10,
            "feature_deltas_s": {name: changes[name] / 10 for name in shown},
            "remaining_delta_s": (total - sum(changes[name] for name in shown)) / 10}


def print_replay_breakdown(report):
    if not report:
        return
    print("Replay time change (stock → verified winner)")
    for name, change in report["feature_deltas_s"].items():
        print(f"  {name}: {change:+.1f} s")
    print(f"  All remaining time: {report['remaining_delta_s']:+.1f} s")
    print(f"  Total: {report['delta_s']:+.1f} s")


def stage_baseline(work, output, project_bytes, provenance):
    project = work / "baseline.3mf"
    report = work / "baseline.provenance.json"
    project.write_bytes(project_bytes)
    report.write_text(json.dumps(provenance, indent=2) + "\n")
    return [(project, output), (report, output_provenance(output))]


def baseline_provenance(plate, goal, experiment, output_sha, result, machine, **extra):
    return {
        "plate": plate, "goal": goal, "experiment": experiment, "variant": "baseline",
        "output_sha256": output_sha, "time_s": result.total_s, "grams": result.grams,
        "tolerance_s": result.tolerance_s, "warning": result.warning,
        "slicer_version": result.version, "filament_g": result.filament_g,
        "calibration": {"machine": machine}, **extra,
    }


def publish_outputs(files, *, input_path, outputs, companions=(), raw_companions_for=None, input_target=None):
    staged = {destination: source for source, destination in files}
    primary = [(output_provenance(output), output) for output in outputs]
    occupied = {input_path.resolve(), *(path.resolve() for path in staged)}
    if input_target is not None:
        occupied.add(input_target)
    occupied.update(path.resolve() for pair in primary for path in pair)
    reports = [(report, output) for report, output in primary if report in staged and output in staged]
    obsolete = []
    for report, output in reports:
        if output.suffix.lower() == ".gcode":
            continue
        siblings = [output.with_suffix(suffix) for suffix in (".inner-walls.gcode.3mf", ".gcode.3mf")]
        if output == raw_companions_for:
            raw = output.with_suffix(".gcode")
            siblings.extend((raw, output_provenance(raw)))
        for i, sibling in enumerate(siblings):
            if sibling.resolve() not in occupied:
                staged_report = staged[report]
                backup = staged_report.with_name(f"{staged_report.name}.obsolete-{i}")
                obsolete.append((sibling, report, backup))
    publish_files(files, obsolete, companions=companions, reports=reports)


def default_output_path(source: Path, goal: str) -> Path:
    return source.with_name(f"{source.stem}_{goal.upper()}.3mf")


def validate_output_paths(source: Path, destinations: list[Path]) -> None:
    resolved = {path.resolve() for path in destinations}
    if source.resolve() in resolved:
        raise ValueError("refusing to overwrite input file")
    if len(resolved) != len(destinations):
        raise ValueError("project and provenance paths must be distinct")
    if any(path.is_dir() or not path.parent.is_dir() for path in destinations):
        raise ValueError("each output must be a file in an existing directory")
