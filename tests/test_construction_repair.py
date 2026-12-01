
from opt3mf import construction_repair, regions


def test_repair_requires_a_unique_placement_and_preserves_sibling(tmp_path, monkeypatch):
    from copy import deepcopy
    from xml.etree import ElementTree as ET

    import pytest
    from tests.placement_fixture import native_asymmetric
    from opt3mf import geometry, optimize, piece_capacity, slicer
    from opt3mf.gcode import analyze
    from opt3mf.project import Change, PLAIN_MODEL, Project
    from types import SimpleNamespace

    monkeypatch.setattr(slicer, "SLICES_DIR", tmp_path / "slices")
    project = Project(native_asymmetric(tmp_path))
    target, sibling = sorted(project.editable_objects(1))
    repair = {"overlap": {target: (0, 1.16, "40%")}, "bottom_layers": {target: "6"}}
    from zipfile import ZipFile
    with ZipFile(project.path) as archive:
        scene = ET.fromstring(archive.read(PLAIN_MODEL))
    build = scene.find("{*}build")
    build.append(deepcopy(next(item for item in build if item.get("objectid") == target)))
    repeated = Project(project.path, data=project.repack({PLAIN_MODEL: ET.tostring(scene)}))
    with pytest.raises(optimize._RepairRejected, match="cannot edit"):
        optimize._candidate_project(repeated, 1, [], repair)
    with pytest.raises(ValueError, match="cannot remove print-wide"):
        optimize._candidate_project(project, 1, [Change("wall_loops", None)], repair)

    changes = [Change("inner_wall_speed", "123", target)]
    edited = Project(project.path, data=project.repack_changes(changes, strip_plate=1))
    assert optimize._candidate_project(project, 1, []) is project
    assert optimize._candidate_project(project, 1, changes).data == edited.data
    for settings, parent in (([], project), (changes, edited)):
        built = optimize._candidate_project(project, 1, settings, repair)
        assert built.data == construction_repair.apply(parent, 1, repair).data
        winner = dict(project=project, changes=settings, construction_repair=repair,
                      result=SimpleNamespace(sha256=built.sha256))
        assert optimize._checked_project(winner, 1).data == built.data
        winner["result"].sha256 = project.sha256
        with pytest.raises(RuntimeError, match="differ from the measured candidate"):
            optimize._checked_project(winner, 1)

    path = tmp_path / "repaired.3mf"
    path.write_bytes(optimize._candidate_project(project, 1, [], repair).data)
    repaired = Project(path)
    assert repaired.get_effective("bottom_shell_layers", target) == "6"
    assert repaired.object_overrides(sibling) == project.object_overrides(sibling)
    _, ranges, protected = regions.existing_regions(repaired)
    assert protected == {project.object_indices()[target]}
    assert float(ranges.find(".//range").get("max_z")) == 1.16
    with pytest.raises(ValueError, match="cannot edit"):
        construction_repair.apply(repaired, 1, repair)

    if not slicer.find_bambu_studio():
        pytest.skip("requires Studio for independent sibling deposition comparison")
    def sibling_paths(state):
        folder = tmp_path / state.path.stem
        folder.mkdir()
        result = slicer.slice_file(state.path, 1, use_cache=False, gcode_dir=folder)
        if state is repaired:
            rebuilt = optimize._checked_project(
                dict(project=project, changes=[], construction_repair=repair, result=result), 1)
            assert rebuilt.data == state.path.read_bytes()
        g = analyze(result.gcode_path)
        meshes = piece_capacity.placements(state, 1)
        groups = piece_capacity.split_roads(g, {oid: geometry.compute_footprint(m) for oid, m in meshes.items()},
            piece_capacity.plate_offset(state, 1, g), piece_capacity.placement_labels(state, 1, meshes))
        return sorted((g.features[g.feat[i]], g.x0[i], g.y0[i], g.x1[i], g.y1[i], g.z1[i], g.width[i])
                      for i in groups[sibling])
    assert sibling_paths(project) == sibling_paths(repaired)
