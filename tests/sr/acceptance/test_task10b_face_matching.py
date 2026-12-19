import os
from time import perf_counter

import netCDF4
import numpy as np
import pytest
from shapely.geometry import Polygon

from test_task10_template import pulse_inputs, write_map
from tool.scripts import landuse_fields as fields
from tool.scripts import sr_common as common
from tool.scripts import sr_template as template


@pytest.mark.parametrize("defect", ["none", "shifted", "stray", "double", "missing"])
def test_sample_containment_requires_exactly_one_per_face(pulse_inputs, defect):
    _, _, net, _ = pulse_inputs
    samples = fields.read_faces(net)
    order = np.random.default_rng(31).permutation(len(samples))
    shuffled = samples[order].copy()
    with netCDF4.Dataset(net, "a") as ds:
        ds["mesh2d_face_x"][:] += 17
        ds["mesh2d_face_y"][:] -= 17
        if defect == "shifted":
            ds["mesh2d_node_x"][:] += 7
    if defect == "stray":
        shuffled[2] += 200
    elif defect == "double":
        shuffled[2] = shuffled[1] + 0.1
    elif defect == "missing":
        shuffled = shuffled[:-1]
    if defect == "none":
        np.testing.assert_array_equal(order[template.match_samples_to_faces(net, shuffled)], np.arange(len(samples)))
    else:
        with pytest.raises(common.StageError, match="do not match"):
            template.match_samples_to_faces(net, shuffled)


def test_pulse_rejects_changed_control_mesh_even_if_each_sample_fits(pulse_inputs, monkeypatch):
    config, _, _, _ = pulse_inputs

    def run(argv, *, name, log_path, evidence_path):
        fm = log_path.parent / "dflowfm"
        control = name.endswith("control")
        terminal = 0.051 if control else 0.05075
        write_map(fm, 0.05, terminal, [0, 900], "seconds since 2026-01-01 00:00:00")
        if control:
            with netCDF4.Dataset(fm / "output" / "DFM_map.nc", "a") as ds:
                ds["mesh2d_node_x"][:] = 1020 + 0.9 * (ds["mesh2d_node_x"][:] - 1020)
        return {"returncode": 0}

    monkeypatch.setattr(template.sr_engine, "run_container", run)
    assert template.main(["--config", str(config), "pulse"]) == 1


def write_polygon(path, vertices, order):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("node", len(vertices))
        ds.createDimension("face", 1)
        ds.createDimension("vertex", len(order))
        ds.createVariable("mesh2d_node_x", "f8", ("node",))[:] = vertices[:, 0]
        ds.createVariable("mesh2d_node_y", "f8", ("node",))[:] = vertices[:, 1]
        ds.createVariable("mesh2d_face_nodes", "i4", ("face", "vertex"))[0] = order


def test_map_face_edges_must_match_published_polygon(tmp_path):
    vertices = np.array([(0., 0.), (10., 0.), (0., 10.), (2., 2.)])
    original_order = [0, 1, 2, 3]
    reordered_winding = [2, 1, 0, 3]
    changed_edges = [0, 1, 3, 2]
    net = tmp_path / "published.nc"
    map_path = tmp_path / "map.nc"

    original = Polygon(vertices[original_order])
    changed = Polygon(vertices[changed_edges])
    assert original.is_valid and changed.is_valid
    assert (original.area, changed.area) == (40.0, 20.0)
    write_polygon(net, vertices, original_order)
    write_polygon(map_path, vertices, reordered_winding)
    np.testing.assert_array_equal(template.match_map_faces_to_mesh(map_path, net), [0])
    write_polygon(map_path, vertices, changed_edges)
    with pytest.raises(common.StageError):
        template.match_map_faces_to_mesh(map_path, net)


@pytest.mark.parametrize("published_vertices", [3, 4])
def test_map_face_vertex_count_mismatch_reports_stage_error(tmp_path, published_vertices):
    triangle = np.array([(0., 0.), (9., 0.), (0., 9.)])
    quadrilateral = np.array([(1., 1.), (5., 1.), (5., 5.), (1., 5.)])
    ordered = (triangle, quadrilateral) if published_vertices == 3 else (quadrilateral, triangle)
    net, map_path = tmp_path / "published.nc", tmp_path / "map.nc"
    for path, vertices in zip((net, map_path), ordered, strict=True):
        write_polygon(path, vertices, np.arange(len(vertices)))
    with pytest.raises(common.StageError, match="published mesh"):
        template.match_map_faces_to_mesh(map_path, net)


def test_fine_scale_face_matching(pulse_inputs):
    if os.getenv("HYD_QA_FACE_SCALE") != "1":
        pytest.skip("set HYD_QA_FACE_SCALE=1 for the fine-scale timing")
    _, _, net, _ = pulse_inputs
    face_count = 676_456
    cols = 1000
    rows = (face_count + cols - 1) // cols
    node = np.arange((cols + 1) * (rows + 1), dtype=np.int32)
    face = np.arange(face_count, dtype=np.int32)
    row, col = np.divmod(face, cols)
    first = row * (cols + 1) + col
    with netCDF4.Dataset(net, "w") as ds:
        ds.createDimension("node", len(node))
        ds.createDimension("face", face_count)
        ds.createDimension("vertex", 4)
        ds.createVariable("mesh2d_node_x", "f8", ("node",))[:] = node % (cols + 1)
        ds.createVariable("mesh2d_node_y", "f8", ("node",))[:] = node // (cols + 1)
        connectivity = ds.createVariable("mesh2d_face_nodes", "i4", ("face", "vertex"))
        connectivity.start_index = 1
        connectivity[:] = np.column_stack((first, first + 1, first + cols + 2, first + cols + 1)) + 1
    samples = np.column_stack((col + 0.5, row + 0.5))
    for name, order in (("natural", face), ("reordered", np.roll(face, 173))):
        start = perf_counter()
        matched = template.match_samples_to_faces(net, samples[order])
        elapsed = perf_counter() - start
        np.testing.assert_array_equal(order[matched], face)
        print(f"{name} {face_count:,} faces: {elapsed:.2f} s")
    start = perf_counter()
    matched = template.match_map_faces_to_mesh(net, net)
    elapsed = perf_counter() - start
    np.testing.assert_array_equal(matched, face)
    print(f"polygon verification {face_count:,} faces: {elapsed:.2f} s")
