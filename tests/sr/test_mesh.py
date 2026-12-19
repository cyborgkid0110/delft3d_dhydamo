import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, box

from tool.scripts import sr_common as sc
from tool.scripts import sr_mesh

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "houston" / "build_triangular_mesh.py"
CRS = 32140
X0, Y0 = 300000.0, 3300000.0
FILL = -2147483647


def load_generator():
    spec = importlib.util.spec_from_file_location("btm_under_test", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


btm = load_generator()


# ---- synthetic nets ------------------------------------------------------


def quad_grid(nx, ny, h):
    xs, ys = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h)
    x, y = xs.ravel() + X0, ys.ravel() + Y0
    node = lambda i, j: j * (nx + 1) + i
    faces = [[node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)] for j in range(ny) for i in range(nx)]
    return x, y, faces


def tri_grid(nx, ny, h):
    x, y, quads = quad_grid(nx, ny, h)
    return x, y, [t for q in quads for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])]


def write_net(path, x, y, faces, extra_edges=(), start=1, fill=FILL):
    ring = lambda f: list(zip(f, f[1:] + f[:1]))
    edges = sorted({tuple(sorted(e)) for f in faces for e in ring(f) if FILL not in e and -1 not in e})
    edges += [tuple(e) for e in extra_edges]
    k = max(len(f) for f in faces)
    fn = np.full((len(faces), k), fill, dtype=np.int32)
    for i, f in enumerate(faces):
        fn[i, : len(f)] = np.asarray(f) + start
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("mesh2d_nNodes", len(x))
        ds.createDimension("mesh2d_nEdges", len(edges))
        ds.createDimension("mesh2d_nFaces", len(faces))
        ds.createDimension("Two", 2)
        ds.createDimension("max_nmesh2d_face_nodes", k)
        ds.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))[:] = x
        ds.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))[:] = y
        en = ds.createVariable("mesh2d_edge_nodes", "i4", ("mesh2d_nEdges", "Two"), fill_value=FILL)
        en.start_index = start
        en[:] = np.asarray(edges, dtype=np.int32).reshape(-1, 2) + start
        v = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "max_nmesh2d_face_nodes"), fill_value=fill)
        v.start_index = start
        v[:] = fn


def write_faces(path, land=None, channel=None):
    rows = [("block", g) for g in (land or [])] + [("channel", g) for g in (channel or [])]
    gpd.GeoDataFrame({"cls": [c for c, _ in rows], "zone": "aoi", "h": 16.0},
                     geometry=[g for _, g in rows], crs=CRS).to_file(path, layer="faces", driver="GPKG")


def make_pair(tmp_path, name, grid, land):
    d = tmp_path / name
    d.mkdir()
    write_net(d / "mesh2d_net.nc", *grid)
    write_faces(d / "mesh_boundaries.gpkg", land=[land])
    return d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg"


def land_box(w, h=None):
    return box(X0, Y0, X0 + w, Y0 + (h or w))


# ---- generator: target-size scaling --------------------------------------


@pytest.mark.parametrize("cls,zone", [(c, z) for c in ("road", "block") for z in ["aoi", *range(7)]])
def test_face_size_factor_one_keeps_existing_targets(cls, zone):
    base = btm.H_AOI[cls] if zone == "aoi" else btm.H_OUT[cls][zone]
    assert btm.face_size(cls, zone) == base
    assert btm.face_size(cls, zone, 1.0) == base


@pytest.mark.parametrize("cls,zone", [(c, z) for c in ("road", "block") for z in ["aoi", *range(7)]])
def test_face_size_factor_four_scales_every_land_length_once(cls, zone):
    assert btm.face_size(cls, zone, 4.0) == 4 * btm.face_size(cls, zone)


def test_channel_has_no_target_size_at_any_scale():
    assert np.isnan(btm.face_size("channel", "aoi", 4.0))


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_invalid_size_scale_is_rejected(bad):
    with pytest.raises(ValueError):
        btm.face_size("road", "aoi", bad)


def test_cli_rejects_invalid_size_scale():
    r = subprocess.run([sys.executable, str(GENERATOR), "--size-scale", "0"], capture_output=True, text=True)
    assert r.returncode == 2
    assert "size scale" in r.stderr


def synthetic_partition(scale):
    reg = box(0, 0, 1200, 300)
    aoi = box(0, 0, 200, 300)
    roads = box(0, 100, 1200, 140)
    chan = box(100, 0, 110, 300)
    return btm.build_partition(reg, aoi, roads, chan, size_scale=scale)


@pytest.fixture(scope="module")
def partitions():
    return synthetic_partition(1.0), synthetic_partition(4.0)


def test_partition_scales_land_targets_by_the_factor_once(partitions):
    f1, f4 = partitions
    assert set(zip(f1.cls, f1.zone)) == set(zip(f4.cls, f4.zone))
    assert {"road", "block", "channel"} <= set(f4.cls) and {"aoi", "0", "1"} <= set(f4.zone)
    for f, s in ((f1, 1.0), (f4, 4.0)):
        for cls, zone, h in zip(f.cls, f.zone, f.h):
            want = btm.face_size(cls, "aoi" if zone == "aoi" else int(zone), s)
            assert (np.isnan(h) and np.isnan(want)) or h == want


def test_triangle_area_limits_scale_by_factor_squared(partitions):
    f1, f4 = partitions
    a1 = set(np.round(btm.pslg(f1)[2][:, 3], 6))
    a4 = set(np.round(btm.pslg(f4)[2][:, 3], 6))
    assert a4 == {round(16 * a, 6) for a in a1}


def test_bank_cap_and_channel_exclusion_survive_scaling(partitions):
    f1, f4 = partitions
    ring = lambda g: np.asarray(g.exterior.coords)
    seg = lambda f: np.concatenate([np.hypot(*np.diff(ring(g), axis=0).T) for g in f[f.cls == "channel"].geometry])
    assert seg(f4).max() <= btm.H_BANK * 1.1
    assert (f4.cls == "channel").sum() == (f1.cls == "channel").sum()
    land = f4[f4.cls != "channel"].geometry
    assert max(np.hypot(*np.diff(ring(g), axis=0).T).max() for g in land) > 40


def test_from_faces_rejects_faces_built_with_another_scale(partitions):
    f1, f4 = partitions
    btm.check_faces_scale(f1, 1.0)
    btm.check_faces_scale(f4, 4.0)
    with pytest.raises(SystemExit, match="size-scale"):
        btm.check_faces_scale(f1, 4.0)
    with pytest.raises(SystemExit, match="size-scale"):
        btm.check_faces_scale(f4, 1.0)


# ---- mesh_stats ----------------------------------------------------------


def test_stats_of_a_clean_quad_mesh(tmp_path):
    net, faces = make_pair(tmp_path, "m", quad_grid(4, 4, 2.0), land_box(8))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["faces"] == 16 and s["quads"] == 16 and s["triangles"] == 0
    assert s["size_p50"] == pytest.approx(2.0)
    assert s["max_abs_cos"] == pytest.approx(0, abs=1e-9)
    assert s["inverted_cells"] == s["non_manifold_edges"] == s["edges_without_face"] == s["invalid_faces"] == 0
    assert s["coverage_ratio"] == pytest.approx(1.0)
    assert s["uncovered_m2"] == pytest.approx(0, abs=1e-6)
    assert all(sr_mesh.mesh_gates(s).values())


def test_stats_size_is_median_sqrt_of_face_area(tmp_path):
    net, faces = make_pair(tmp_path, "m", tri_grid(4, 4, 2.0), land_box(8))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["triangles"] == 32 and s["quads"] == 0
    assert s["size_p50"] == pytest.approx(np.sqrt(2.0))
    assert s["land_area_m2"] == pytest.approx(64.0)


def test_stats_handle_mixed_triangle_and_quad_cells(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    mixed = [quads[0], [quads[1][0], quads[1][1], quads[1][2]], [quads[1][0], quads[1][2], quads[1][3]]]
    net, faces = make_pair(tmp_path, "m", (x, y, mixed), land_box(4, 2))
    s = sr_mesh.mesh_stats(net, faces)
    assert (s["faces"], s["triangles"], s["quads"], s["invalid_faces"]) == (3, 2, 1, 0)
    assert s["coverage_ratio"] == pytest.approx(1.0)
    assert all(sr_mesh.mesh_gates(s).values())


def test_inverted_cell_fails_its_gate(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    quads[1] = quads[1][::-1]
    net, faces = make_pair(tmp_path, "m", (x, y, quads), land_box(4, 2))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["inverted_cells"] == 1
    assert sr_mesh.mesh_gates(s)["no_inverted_cells"] is False


@pytest.mark.parametrize("face", [[0, -1, 2, 3], [0, 1, 2, 999], [0, 1, 1, 3]])
def test_fill_or_bad_indices_in_a_face_are_invalid_connectivity(tmp_path, face):
    x, y, quads = quad_grid(2, 1, 2.0)
    bad = [quads[0], quads[1]]
    net, faces = make_pair(tmp_path, "m", (x, y, bad), land_box(4, 2))
    with netCDF4.Dataset(net, "r+") as ds:
        ds.set_auto_mask(False)
        row = np.array([FILL if v == -1 else v + 1 for v in face], dtype=np.int32)
        ds["mesh2d_face_nodes"][1, :] = row
    s = sr_mesh.mesh_stats(net, faces)
    assert s["invalid_faces"] == 1
    assert s["max_abs_cos"] is None
    gates = sr_mesh.mesh_gates(s)
    assert gates["valid_connectivity"] is False and gates["orthogonality"] is False


def test_trailing_fill_in_a_triangle_row_is_valid(tmp_path):
    net, faces = make_pair(tmp_path, "m", tri_grid(2, 2, 2.0), land_box(4))
    assert sr_mesh.mesh_stats(net, faces)["invalid_faces"] == 0


def test_non_manifold_edge_and_edge_without_face(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    third = [quads[0][1], quads[0][2], quads[1][2], quads[1][1]]
    net, faces = make_pair(tmp_path, "m", (x, y, [*quads, third]), land_box(4, 2))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["non_manifold_edges"] == 1 and s["max_abs_cos"] is None
    assert sr_mesh.mesh_gates(s)["no_non_manifold_edges"] is False
    d = tmp_path / "n"
    d.mkdir()
    write_net(d / "mesh2d_net.nc", *quad_grid(2, 1, 2.0), extra_edges=[(0, 5)])
    write_faces(d / "mesh_boundaries.gpkg", land=[land_box(4, 2)])
    s = sr_mesh.mesh_stats(d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg")
    assert s["edges_without_face"] == 1
    assert sr_mesh.mesh_gates(s)["no_edges_without_face"] is False


def test_missing_land_fails_coverage_gate(tmp_path):
    net, faces = make_pair(tmp_path, "m", quad_grid(2, 4, 2.0), land_box(8))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["coverage_ratio"] == pytest.approx(0.5)
    assert s["uncovered_m2"] == pytest.approx(32.0)
    assert sr_mesh.mesh_gates(s)["land_coverage"] is False


def test_mesh_over_a_channel_hole_is_outside_the_land_mask(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_net(d / "mesh2d_net.nc", *quad_grid(4, 4, 2.0))
    hole = box(X0 + 2, Y0 + 2, X0 + 6, Y0 + 6)
    write_faces(d / "mesh_boundaries.gpkg", land=[land_box(8).difference(hole)], channel=[hole])
    s = sr_mesh.mesh_stats(d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg")
    assert s["outside_m2"] == pytest.approx(16.0)
    assert sr_mesh.mesh_gates(s)["land_coverage"] is False


def test_faces_layer_without_land_fails_instead_of_crashing(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_net(d / "mesh2d_net.nc", *quad_grid(2, 2, 2.0))
    write_faces(d / "mesh_boundaries.gpkg", channel=[land_box(4)])
    s = sr_mesh.mesh_stats(d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg")
    assert sr_mesh.mesh_gates(s)["land_coverage"] is False


def test_one_bad_link_fails_the_orthogonality_gate(tmp_path):
    x = np.array([0, 1, 1, 0, 2, 2], float) + X0
    y = np.array([0, 0, 1, 1, 5, 6], float) + Y0
    net, faces = make_pair(tmp_path, "m", (x, y, [[0, 1, 2, 3], [2, 1, 4, 5]]), Polygon([(X0, Y0), (X0 + 1, Y0), (X0 + 2, Y0 + 5), (X0 + 2, Y0 + 6), (X0 + 1, Y0 + 1), (X0, Y0 + 1)]))
    s = sr_mesh.mesh_stats(net, faces)
    assert s["max_abs_cos"] > 0.5 and s["links_over_cos"] == 1
    assert sr_mesh.mesh_gates(s)["orthogonality"] is False


# ---- compare_pair --------------------------------------------------------


def stats_for(tmp_path, name, nx, h):
    net, faces = make_pair(tmp_path, name, quad_grid(nx, nx, h), land_box(nx * h))
    return sr_mesh.mesh_stats(net, faces)


def test_pair_with_ratio_four_passes(tmp_path):
    fine, coarse = stats_for(tmp_path, "f", 16, 1.0), stats_for(tmp_path, "c", 4, 4.0)
    pair = sr_mesh.compare_pair(fine, coarse)
    assert pair["size_ratio"] == pytest.approx(4.0)
    assert pair["face_ratio"] == pytest.approx(16.0)
    assert all(v is True for v in pair["gates"].values()) and pair["gates"]


@pytest.mark.parametrize("nx,h", [(8, 2.0), (2, 8.0)])
def test_pair_with_wrong_ratio_fails(tmp_path, nx, h):
    fine, coarse = stats_for(tmp_path, "f", 16, 1.0), stats_for(tmp_path, "c", nx, h)
    pair = sr_mesh.compare_pair(fine, coarse)
    assert pair["gates"]["size_ratio"] is False


def test_pair_fails_when_one_mesh_has_a_bad_link(tmp_path):
    fine = stats_for(tmp_path, "f", 16, 1.0)
    coarse = stats_for(tmp_path, "c", 4, 4.0)
    coarse["max_abs_cos"], coarse["links_over_cos"] = 0.7, 1
    pair = sr_mesh.compare_pair(fine, coarse)
    assert pair["gates"]["coarse.orthogonality"] is False
    assert pair["gates"]["fine.orthogonality"] is True


def test_pair_fails_when_land_masks_differ(tmp_path):
    fine = stats_for(tmp_path, "f", 16, 1.0)
    coarse = stats_for(tmp_path, "c", 4, 4.0)
    coarse["uncovered_frac"] = 0.01
    assert sr_mesh.compare_pair(fine, coarse)["gates"]["land_mask"] is False


def test_pair_fails_on_an_explicit_symmetric_difference(tmp_path):
    fine, coarse = stats_for(tmp_path, "f", 16, 1.0), stats_for(tmp_path, "c", 4, 4.0)
    assert sr_mesh.compare_pair(fine, coarse, 0.0)["gates"]["land_mask"] is True
    assert sr_mesh.compare_pair(fine, coarse, 0.5)["gates"]["land_mask"] is False


def test_coverage_is_measured_against_the_given_mask_not_the_own_faces(tmp_path):
    net, faces = make_pair(tmp_path, "m", quad_grid(4, 4, 2.0), land_box(8))
    island = box(X0 + 8, Y0, X0 + 8 + 60, Y0 + 20)
    mask = land_box(8).union(island)
    s = sr_mesh.mesh_stats(net, faces, mask=mask)
    assert s["mask"] == "reference" and s["land_area_m2"] == pytest.approx(64 + 1200)
    assert s["uncovered_m2"] == pytest.approx(1200) and s["max_uncovered_piece_m2"] == pytest.approx(1200)
    assert sr_mesh.mesh_gates(s)["land_coverage"] is False
    assert sr_mesh.mesh_stats(net, faces)["mask"] == "faces_layer"


def test_a_shifted_mesh_of_equal_area_fails_against_the_mask(tmp_path):
    net, faces = make_pair(tmp_path, "m", quad_grid(4, 4, 2.0), land_box(8))
    shifted = box(X0 + 100, Y0, X0 + 108, Y0 + 8)
    s = sr_mesh.mesh_stats(net, faces, mask=shifted)
    assert s["coverage_ratio"] == pytest.approx(0.0, abs=1e-9) and s["outside_m2"] == pytest.approx(64.0)
    assert sr_mesh.mesh_gates(s)["land_coverage"] is False


def test_one_based_zero_index_is_invalid_not_fill(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    net, faces = make_pair(tmp_path, "m", (x, y, quads), land_box(4, 2))
    with netCDF4.Dataset(net, "r+") as ds:
        ds.set_auto_mask(False)
        row = ds["mesh2d_face_nodes"][1, :].copy()
        row[3] = 0
        ds["mesh2d_face_nodes"][1, :] = row
    assert sr_mesh.mesh_stats(net, faces)["invalid_faces"] == 1


def test_fill_value_comes_from_the_variable(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    d = tmp_path / "m"
    d.mkdir()
    write_net(d / "mesh2d_net.nc", x, y, [quads[0], quads[1][:3], [quads[1][0], quads[1][2], quads[1][3]]], fill=-1)
    write_faces(d / "mesh_boundaries.gpkg", land=[land_box(4, 2)])
    net, faces = d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg"
    assert sr_mesh.mesh_stats(net, faces)["invalid_faces"] == 0


# ---- CLI: build and verify ----------------------------------------------

CONFIG = "dataset: ..\nroi_layer: wob_regions.gpkg:white_oak_sub1\nscale: 4\n"


def fake_generator(calls, fine_n=16, coarse_n=4):
    def run(args):
        opts = dict(zip(args[::2], args[1::2]))
        calls.append(opts)
        out = Path(opts["--out-dir"])
        scale = float(opts["--size-scale"])
        n, h = (fine_n, 1.0) if scale == 1 else (coarse_n, 16.0 / coarse_n)
        write_net(out / "mesh2d_net.nc", *quad_grid(n, n, h))
        write_faces(out / "mesh_boundaries.gpkg", land=[land_box(16)])
        Path(opts["--qa-json"]).write_text(json.dumps({"size_scale": scale, "counts": {"faces": n * n}}), encoding="utf-8")
        return 0

    return run


@pytest.fixture
def host(dataset, make_config):
    for name in ("OSM_Roads.gpkg", "Stormdrain.gpkg", "FloodManagement.gpkg"):
        (dataset / name).write_bytes(name.encode())
    gpd.GeoDataFrame(geometry=[land_box(16)], crs=CRS).to_file(dataset / "wob_regions.gpkg", layer="white_oak_sub1", driver="GPKG")
    return make_config(CONFIG)


def test_build_runs_generator_with_roi_and_scale_and_publishes_validated_stage(host, dataset, monkeypatch):
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator(calls))
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 0
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "fine"]) == 0
    (coarse, fine) = calls
    assert coarse["--size-scale"] == "4" and fine["--size-scale"] == "1"
    assert coarse["--roi"] == "wob_regions.gpkg:white_oak_sub1"
    assert Path(coarse["--data"]) == dataset.resolve()
    root = dataset / "sr" / "mesh" / "coarse"
    assert {p.name for p in root.iterdir()} == {"mesh2d_net.nc", "mesh_boundaries.gpkg", "qa.json", sc.SUCCESS}
    assert sc.valid_stage(root, sr_mesh.stage_key(sc.load_config(host), "coarse"))


def test_second_build_reuses_the_validated_stage(host, dataset, monkeypatch):
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator(calls))
    args = ["--config", str(host), "build", "--mesh", "coarse"]
    assert sr_mesh.main(args) == 0
    root = dataset / "sr" / "mesh" / "coarse"
    before = {p.name: p.stat().st_mtime_ns for p in root.iterdir()}
    assert sr_mesh.main(args) == 0
    assert len(calls) == 1
    assert {p.name: p.stat().st_mtime_ns for p in root.iterdir()} == before


def test_build_failure_publishes_nothing_and_keeps_the_previous_product(host, dataset, monkeypatch):
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator([]))
    args = ["--config", str(host), "build", "--mesh", "coarse"]
    assert sr_mesh.main(args) == 0
    root = dataset / "sr" / "mesh" / "coarse"
    (dataset / "OSM_Roads.gpkg").write_bytes(b"changed")
    monkeypatch.setattr(sr_mesh, "run_generator", lambda a: 3)
    assert sr_mesh.main(args) == 1
    assert (root / "mesh2d_net.nc").exists() and not (dataset / "sr" / "mesh" / ".coarse.stage").exists()


def test_build_rejects_qa_with_the_wrong_scale(host, dataset, monkeypatch):
    def run(args):
        opts = dict(zip(args[::2], args[1::2]))
        fake_generator([])(args)
        Path(opts["--qa-json"]).write_text(json.dumps({"size_scale": 1.0, "counts": {"faces": 16}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(sr_mesh, "run_generator", run)
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 1
    assert not (dataset / "sr" / "mesh" / "coarse").exists()


def test_build_rejects_roi_that_escapes_the_dataset(dataset, make_config, monkeypatch):
    cfg = make_config("dataset: ..\nroi_layer: ../../secret.gpkg:x\nscale: 4\n")
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator([]))
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 1


def build_both(host, monkeypatch, **kw):
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator([], **kw))
    for m in ("coarse", "fine"):
        assert sr_mesh.main(["--config", str(host), "build", "--mesh", m]) == 0


def test_verify_writes_pair_report_and_passes(host, dataset, monkeypatch):
    build_both(host, monkeypatch)
    assert sr_mesh.main(["--config", str(host), "verify"]) == 0
    rep = json.loads((dataset / "sr" / "checks" / "mesh_pair.json").read_text(encoding="utf-8"))
    assert rep["pair"]["size_ratio"] == pytest.approx(4.0)
    assert set(rep) >= {"coarse", "fine", "pair", "gates"}
    assert rep["gates"] and all(v is True for v in rep["gates"].values())


def test_verify_fails_on_wrong_ratio_but_still_writes_evidence(host, dataset, monkeypatch):
    build_both(host, monkeypatch, coarse_n=8)
    assert sr_mesh.main(["--config", str(host), "verify"]) == 1
    rep = json.loads((dataset / "sr" / "checks" / "mesh_pair.json").read_text(encoding="utf-8"))
    assert rep["gates"]["size_ratio"] is False


def test_verify_fails_when_the_coarse_mesh_is_shifted_off_the_roi(host, dataset, monkeypatch):
    def run(args):
        opts = dict(zip(args[::2], args[1::2]))
        out, scale = Path(opts["--out-dir"]), float(opts["--size-scale"])
        n, h, dx = (16, 1.0, 0) if scale == 1 else (4, 4.0, 100)
        x, y, faces = quad_grid(n, n, h)
        write_net(out / "mesh2d_net.nc", x + dx, y, faces)
        write_faces(out / "mesh_boundaries.gpkg", land=[land_box(16)])
        Path(opts["--qa-json"]).write_text(json.dumps({"size_scale": scale, "counts": {"faces": n * n}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(sr_mesh, "run_generator", run)
    for m in ("coarse", "fine"):
        assert sr_mesh.main(["--config", str(host), "build", "--mesh", m]) == 0
    assert sr_mesh.main(["--config", str(host), "verify"]) == 1
    rep = json.loads((dataset / "sr" / "checks" / "mesh_pair.json").read_text(encoding="utf-8"))
    assert rep["gates"]["land_mask"] is False and rep["gates"]["coarse.land_coverage"] is False
    assert rep["gates"]["fine.land_coverage"] is True


def test_reference_mask_is_the_roi_minus_the_channels(host):
    cfg = sc.load_config(host)
    channel = box(X0 + 4, Y0, X0 + 8, Y0 + 16)
    assert sr_mesh.reference_mask(cfg, channel).area == pytest.approx(256 - 64)


def test_unreadable_roi_is_a_stage_error(host, dataset):
    (dataset / "wob_regions.gpkg").write_bytes(b"not a gpkg")
    with pytest.raises(sc.StageError):
        sr_mesh.reference_mask(sc.load_config(host), shapely.Polygon())


def test_verify_requires_both_published_meshes(host, monkeypatch, capsys):
    monkeypatch.setattr(sr_mesh, "run_generator", fake_generator([]))
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 0
    assert sr_mesh.main(["--config", str(host), "verify"]) == 1
    assert "fine" in capsys.readouterr().err


def test_verify_rejects_a_tampered_mesh(host, dataset, monkeypatch):
    build_both(host, monkeypatch)
    with (dataset / "sr" / "mesh" / "fine" / "mesh2d_net.nc").open("ab") as f:
        f.write(b"x")
    assert sr_mesh.main(["--config", str(host), "verify"]) == 1


# ---- real generator on a synthetic ROI -----------------------------------


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory):
    d = tmp_path_factory.mktemp("houston_white_oak_bayou")
    roi = box(X0, Y0, X0 + 480, Y0 + 480)
    gpd.GeoDataFrame(geometry=[roi], crs=CRS).to_file(d / "wob_regions.gpkg", layer="white_oak_sub1", driver="GPKG")
    gpd.GeoDataFrame({"highway": ["residential"], "oneway": ["no"], "lanes": ["2"], "name": [""]},
                     geometry=[LineString([(X0, Y0 + 120), (X0 + 480, Y0 + 120)])], crs=CRS).to_file(d / "OSM_Roads.gpkg", driver="GPKG")
    gpd.GeoDataFrame({"WIDTH": [30.0]}, geometry=[LineString([(X0 + 300, Y0), (X0 + 300, Y0 + 480)])],
                     crs=CRS).to_file(d / "Stormdrain.gpkg", layer="open_drains", driver="GPKG")
    gpd.GeoDataFrame(geometry=[LineString([(X0 + 290, Y0), (X0 + 290, Y0 + 480)]), LineString([(X0 + 310, Y0), (X0 + 310, Y0 + 480)])],
                     crs=CRS).to_file(d / "FloodManagement.gpkg", layer="hcfcd_contours", driver="GPKG")
    (d / "sr").mkdir()
    (d / "sr" / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return d


def run_generator_cli(data, out, *extra):
    cmd = [sys.executable, str(GENERATOR), "--data", str(data), "--roi", "wob_regions.gpkg:white_oak_sub1",
           "--out-dir", str(out), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_real_generator_writes_machine_readable_qa(synthetic_dataset, tmp_path):
    r = run_generator_cli(synthetic_dataset, tmp_path / "o", "--size-scale", "4", "--qa-json", str(tmp_path / "o" / "qa.json"))
    assert r.returncode == 0, r.stderr[-2000:]
    qa = json.loads((tmp_path / "o" / "qa.json").read_text(encoding="utf-8"))
    assert qa["size_scale"] == 4.0
    assert qa["counts"]["faces"] > 0 and qa["counts"]["partition_faces"]["channel"] >= 1
    assert qa["links"]["len_p50"] > 0 and qa["coverage"]["ratio"] == pytest.approx(1.0, abs=0.02)
    assert set(qa["checks"]) >= {"non_manifold_edges", "edges_without_face", "inverted_cells"}


def test_real_generator_rejects_stale_faces_for_another_scale(synthetic_dataset, tmp_path):
    out = tmp_path / "o"
    assert run_generator_cli(synthetic_dataset, out, "--size-scale", "4").returncode == 0
    r = run_generator_cli(synthetic_dataset, out, "--from-faces")
    assert r.returncode != 0 and "size-scale" in r.stderr
    assert run_generator_cli(synthetic_dataset, out, "--from-faces", "--size-scale", "4").returncode == 0


def test_real_pair_is_about_four_times_coarser_and_passes_mesh_gates(synthetic_dataset):
    cfg = synthetic_dataset / "sr" / "config.yaml"
    for m in ("coarse", "fine"):
        assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", m]) == 0
    sr_mesh.main(["--config", str(cfg), "verify"])
    rep = json.loads((synthetic_dataset / "sr" / "checks" / "mesh_pair.json").read_text(encoding="utf-8"))
    for m in ("coarse", "fine"):
        assert all(v for k, v in rep["gates"].items() if k.startswith(m + ".")), rep["gates"]
    assert rep["pair"]["face_ratio"] > 8
    assert 3.0 < rep["pair"]["size_ratio"] < 5.0


# ---- generator: free roads and scaled geometric limits (Task 6b) ------------

CHAN = box(100, 0, 110, 300)
STRIP = box(0, 100, 1200, 112)  # 12 m wide: narrower than the coarse road target (16 m), wider than the sliver limit


def strip_partition(scale, **kw):
    return btm.build_partition(box(0, 0, 1200, 300), box(0, 0, 200, 300), STRIP, CHAN, size_scale=scale, **kw)


@pytest.fixture(scope="module")
def strip_partitions():
    return strip_partition(4.0), strip_partition(4.0, free_roads=False), strip_partition(4.0, free_roads=True)


def test_default_partition_is_unchanged_by_the_free_roads_option(strip_partitions):
    plain, explicit_off, _ = strip_partitions
    assert (plain.cls == "road").any()
    assert list(plain.cls) == list(explicit_off.cls) and np.array_equal(plain.h, explicit_off.h, equal_nan=True)
    assert plain.geometry.union_all().symmetric_difference(explicit_off.geometry.union_all()).area == 0
    assert all(a.equals(b) for a, b in zip(plain.geometry, explicit_off.geometry))


def test_free_roads_do_not_cut_the_partition(strip_partitions):
    plain, _, free = strip_partitions
    assert "road" not in set(free.cls) and {"block", "channel"} <= set(free.cls)
    edges = shapely.union_all(free.boundary.values)
    for y in (100, 112):
        assert edges.intersection(LineString([(10, y), (90, y)])).length == 0
    assert len(free) < len(plain)
    assert free.area.sum() == pytest.approx(plain.area.sum())


def test_free_roads_keep_the_channel_hole_and_bank_cap(strip_partitions):
    plain, _, free = strip_partitions
    chan = lambda f: shapely.union_all(f[f.cls == "channel"].geometry.values)
    assert chan(free).symmetric_difference(chan(plain)).area < 1.0
    assert chan(free).symmetric_difference(CHAN).area < 1.0
    seg = lambda g: np.hypot(*np.diff(np.asarray(g.exterior.coords), axis=0).T)
    assert max(seg(g).max() for g in free[free.cls == "channel"].geometry) <= btm.H_BANK * 1.1


def test_free_roads_land_faces_get_the_block_size_only(strip_partitions):
    _, _, free = strip_partitions
    land = free[free.cls != "channel"]
    assert set(land.h) <= {4.0 * btm.H_AOI["block"]} | {4.0 * h for h in btm.H_OUT["block"]}
    assert land.h.min() == 4.0 * btm.H_AOI["block"]


@pytest.mark.parametrize("s,want", [(1.0, (2.0, 2.0, 2.0)), (4.0, (4.0, 2.0, 8.0)), (9.0, (6.0, 2.0, 18.0))])
def test_scaled_limits_snap_by_sqrt_area_by_scale_and_min_seg_kept(s, want):
    assert btm.scaled_limits(2.0, 2.0, 2.0, s, True) == pytest.approx(want)


@pytest.mark.parametrize("s", [1.0, 4.0])
def test_limits_are_untouched_without_scale_geometry(s):
    assert btm.scaled_limits(2.0, 3.0, 5.0, s, False) == (2.0, 3.0, 5.0)


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_scaled_limits_reject_invalid_scales(bad):
    with pytest.raises(ValueError):
        btm.scaled_limits(2.0, 2.0, 2.0, bad, True)


@pytest.fixture(scope="module")
def road_field(strip_partitions):
    import triangle

    free = strip_partitions[2]
    verts, seg, regions, holes = btm.pslg(free)
    tri = triangle.triangulate({"vertices": verts, "segments": seg, "regions": regions, "holes": holes}, "pq28aAQ")
    return free, tri, btm.refine_to_roads(tri, btm.road_areas(free, 4.0), STRIP)


def tri_polys(tri):
    return shapely.polygons(tri["vertices"][tri["triangles"]])


def test_road_areas_follow_the_zone_road_target(strip_partitions):
    free = strip_partitions[2]
    a = btm.road_areas(free, 4.0)
    assert np.isinf(a[0]) and len(a) == len(free) + 1
    assert set(a[1:]) <= {btm.AREA_FACTOR * (4.0 * h) ** 2 for h in [btm.H_AOI["road"], *btm.H_OUT["road"]]}


def test_size_field_gives_a_road_narrower_than_the_target_its_target_size(road_field):
    free, before, after = road_field
    polys = tri_polys(after)
    hit = shapely.intersects(polys, STRIP)
    limit = btm.AREA_FACTOR * (4.0 * btm.H_AOI["road"]) ** 2
    zone0 = shapely.within(polys, box(0, 0, 200, 300))
    assert (hit & zone0).sum() > 0 and (shapely.area(polys)[hit & zone0] <= limit * (1 + 1e-6)).all()


def test_size_field_keeps_blocks_coarse_and_the_total_area(road_field):
    free, before, after = road_field
    polys = tri_polys(after)
    far = shapely.distance(polys, STRIP) > 120
    assert far.sum() > 0 and shapely.area(polys)[far].max() > 4 * btm.AREA_FACTOR * (4.0 * btm.H_AOI["road"]) ** 2
    assert shapely.area(polys).sum() == pytest.approx(shapely.area(tri_polys(before)).sum())
    assert len(after["triangles"]) < 6 * len(before["triangles"]) + 2000


def test_size_field_leaves_the_channel_a_hole(road_field):
    _, _, after = road_field
    polys = tri_polys(after)
    assert not shapely.intersects(shapely.centroid(polys), CHAN.buffer(-0.5)).any()


def test_from_faces_rejects_road_faces_when_roads_are_free(strip_partitions):
    plain, _, free = strip_partitions
    btm.check_faces_roads(free, True)
    btm.check_faces_roads(plain, False)
    with pytest.raises(SystemExit, match="free-roads"):
        btm.check_faces_roads(plain, True)


def test_cli_rejects_a_scale_geometry_run_without_a_valid_size_scale():
    r = subprocess.run([sys.executable, str(GENERATOR), "--size-scale", "-1", "--scale-geometry"], capture_output=True, text=True)
    assert r.returncode == 2


def cell_sizes(net):
    d = sr_mesh._read_net(net)
    idx, valid = sr_mesh._face_table(*d["faces"], d["x"].size)
    cells = sr_mesh._cells(d["x"], d["y"], idx[valid])
    return cells, np.sqrt(shapely.area(cells))


ROAD_LINE = LineString([(X0, Y0 + 120), (X0 + 480, Y0 + 120)])


@pytest.fixture(scope="module")
def wide_road_dataset(synthetic_dataset, tmp_path_factory):
    d = tmp_path_factory.mktemp("wide_road")
    for name in ("wob_regions.gpkg", "Stormdrain.gpkg", "FloodManagement.gpkg"):
        shutil.copy(synthetic_dataset / name, d / name)
    gpd.GeoDataFrame({"highway": ["tertiary"], "oneway": ["no"], "lanes": ["4"], "name": [""]},
                     geometry=[ROAD_LINE], crs=CRS).to_file(d / "OSM_Roads.gpkg", driver="GPKG")
    return d


@pytest.fixture(scope="module")
def real_coarse(wide_road_dataset, tmp_path_factory):
    out = {}
    for name, extra in (("default", []), ("free", ["--free-roads", "--scale-geometry"])):
        d = tmp_path_factory.mktemp(name)
        r = run_generator_cli(wide_road_dataset, d, "--size-scale", "4", "--qa-json", str(d / "qa.json"), *extra)
        assert r.returncode == 0, r.stderr[-2000:]
        out[name] = d
    return out


def test_real_free_roads_mesh_passes_the_mesh_gates(real_coarse):
    d = real_coarse["free"]
    stats = sr_mesh.mesh_stats(d / "mesh2d_net.nc", d / "mesh_boundaries.gpkg")
    assert all(sr_mesh.mesh_gates(stats).values()), stats
    assert stats["coverage_ratio"] == pytest.approx(1.0, abs=2e-3)


def test_real_free_roads_qa_records_the_options_and_the_scaled_limits(real_coarse):
    qa = {k: json.loads((d / "qa.json").read_text(encoding="utf-8")) for k, d in real_coarse.items()}
    assert qa["default"]["free_roads"] is False and qa["default"]["scale_geometry"] is False
    assert qa["free"]["free_roads"] is True and qa["free"]["scale_geometry"] is True
    assert qa["default"]["limits"] == {"pslg_snap": 2.0, "min_seg": 2.0, "min_cell_area": 2.0}
    assert qa["free"]["limits"] == {"pslg_snap": 4.0, "min_seg": 2.0, "min_cell_area": 8.0}
    assert qa["default"]["counts"]["partition_faces"]["road"] > 0 == qa["free"]["counts"]["partition_faces"]["road"]


ROAD_BOX = box(X0 + 20, Y0 + 120 - 7.2, X0 + 460, Y0 + 120 + 7.2)


def test_real_free_roads_keep_the_road_size_field_and_the_channel_hole(real_coarse):
    med = {}
    for k, d in real_coarse.items():
        cells, size = cell_sizes(d / "mesh2d_net.nc")
        c = shapely.centroid(cells)
        on_road = shapely.intersects(c, ROAD_BOX)
        away = (shapely.distance(c, ROAD_LINE) > 100) & (np.abs(shapely.get_x(c) - X0 - 300) > 60)
        assert on_road.sum() > 0 and away.sum() > 0
        med[k] = (np.median(size[on_road]), np.median(size[away]))
    assert med["free"][1] > 2.5 * med["free"][0]
    assert 0.6 * med["default"][0] < med["free"][0] < 1.6 * med["default"][0]
    d = real_coarse["free"]
    chan = gpd.read_file(d / "mesh_boundaries.gpkg", layer="channels").union_all()
    assert not shapely.intersects(shapely.centroid(cell_sizes(d / "mesh2d_net.nc")[0]), chan.buffer(-0.1)).any()


def test_real_default_run_ignores_the_new_options_entirely(real_coarse):
    qa = json.loads((real_coarse["default"] / "qa.json").read_text(encoding="utf-8"))
    assert qa["counts"]["partition_faces"]["road"] > 0
    assert gpd.read_file(real_coarse["default"] / "mesh_boundaries.gpkg", layer="faces").cls.eq("road").any()
    assert "road_field" not in {r[0] for r in __import__("pyogrio").list_layers(real_coarse["default"] / "mesh_boundaries.gpkg")}


def test_real_from_faces_with_free_roads_reuses_the_road_field(wide_road_dataset, tmp_path):
    out = tmp_path / "o"
    flags = ["--size-scale", "4", "--free-roads", "--scale-geometry"]
    assert run_generator_cli(wide_road_dataset, out, *flags).returncode == 0
    assert run_generator_cli(wide_road_dataset, out, "--from-faces", *flags).returncode == 0
    r = run_generator_cli(wide_road_dataset, out, "--from-faces", "--size-scale", "4", "--free-roads")
    assert r.returncode == 0


# ---- sr_mesh: mesh.coarse options from the config ---------------------------

OPTS = "mesh:\n  coarse:\n    free_roads: true\n    scale_geometry: true\n"


def parse_args(args):
    flags = {a for a in args if a in ("--free-roads", "--scale-geometry")}
    rest = [a for a in args if a not in flags]
    return dict(zip(rest[::2], rest[1::2])), flags


def flag_generator(calls):
    def run(args):
        opts, flags = parse_args(args)
        calls.append((opts, flags))
        out = Path(opts["--out-dir"])
        scale = float(opts["--size-scale"])
        n, h = (16, 1.0) if scale == 1 else (4, 4.0)
        write_net(out / "mesh2d_net.nc", *quad_grid(n, n, h))
        write_faces(out / "mesh_boundaries.gpkg", land=[land_box(16)])
        qa = {"size_scale": scale, "counts": {"faces": n * n}, "free_roads": "--free-roads" in flags,
              "scale_geometry": "--scale-geometry" in flags}
        Path(opts["--qa-json"]).write_text(json.dumps(qa), encoding="utf-8")
        return 0

    return run


def test_coarse_options_reach_the_generator_and_fine_gets_none(dataset, make_config, host, monkeypatch):
    cfg = make_config(CONFIG + OPTS)
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", flag_generator(calls))
    for m in ("coarse", "fine"):
        assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", m]) == 0
    (coarse, cflags), (fine, fflags) = calls
    assert cflags == {"--free-roads", "--scale-geometry"} and coarse["--size-scale"] == "4"
    assert fflags == set() and fine["--size-scale"] == "1"


def test_without_mesh_options_the_generator_call_is_unchanged(host, monkeypatch):
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", flag_generator(calls))
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 0
    assert calls[0][1] == set()


def test_coarse_options_change_only_the_coarse_stage_key(host, make_config):
    plain = sc.load_config(host)
    opts = sc.load_config(make_config(CONFIG + OPTS))
    assert sr_mesh.stage_key(plain, "coarse") != sr_mesh.stage_key(opts, "coarse")
    assert sr_mesh.stage_key(plain, "fine") == sr_mesh.stage_key(opts, "fine")


def test_changing_the_options_rebuilds_the_coarse_mesh(host, make_config, monkeypatch):
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", flag_generator(calls))
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 0
    cfg = make_config(CONFIG + OPTS)
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 0
    assert [c[1] for c in calls] == [set(), {"--free-roads", "--scale-geometry"}]


@pytest.mark.parametrize("text", [
    "mesh:\n  fine:\n    free_roads: true\n",
    "mesh:\n  coarse:\n    free_roads: yes_please\n",
    "mesh:\n  coarse:\n    free_roads: 1\n",
    "mesh:\n  coarse:\n    shrink_roads: true\n",
    "mesh:\n  coarse: true\n",
    "mesh: []\n",
])
def test_invalid_mesh_options_are_config_errors(host, make_config, monkeypatch, text):
    cfg = make_config(CONFIG + text)
    calls = []
    monkeypatch.setattr(sr_mesh, "run_generator", flag_generator(calls))
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 1
    assert calls == []


def test_build_rejects_qa_that_does_not_record_the_requested_options(host, dataset, make_config, monkeypatch):
    cfg = make_config(CONFIG + OPTS)

    def run(args):
        flag_generator([])(args)
        opts, _ = parse_args(args)
        qa = json.loads(Path(opts["--qa-json"]).read_text(encoding="utf-8"))
        qa["free_roads"] = False
        Path(opts["--qa-json"]).write_text(json.dumps(qa), encoding="utf-8")
        return 0

    monkeypatch.setattr(sr_mesh, "run_generator", run)
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 1
    assert not (dataset / "sr" / "mesh" / "coarse").exists()


def test_a_qa_without_option_keys_counts_as_no_options(host, monkeypatch):
    def run(args):
        flag_generator([])(args)
        opts, _ = parse_args(args)
        qa = json.loads(Path(opts["--qa-json"]).read_text(encoding="utf-8"))
        qa.pop("free_roads"); qa.pop("scale_geometry")
        Path(opts["--qa-json"]).write_text(json.dumps(qa), encoding="utf-8")
        return 0

    monkeypatch.setattr(sr_mesh, "run_generator", run)
    assert sr_mesh.main(["--config", str(host), "build", "--mesh", "coarse"]) == 0
