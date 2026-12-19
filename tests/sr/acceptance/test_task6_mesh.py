import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box

from tool.scripts import sr_common as sc
from tool.scripts import sr_mesh


CRS = 32140
X0, Y0 = 300000.0, 3300000.0
FILL = -2147483647


def load_btm():
    spec = importlib.util.spec_from_file_location("btm_acc", sr_mesh.GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quad_grid(nx, ny, h, x0=X0, y0=Y0):
    xs, ys = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h)
    x, y = xs.ravel() + x0, ys.ravel() + y0
    node = lambda i, j: j * (nx + 1) + i
    faces = [[node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)] for j in range(ny) for i in range(nx)]
    return x, y, faces


def write_net(path, x, y, faces, start=1):
    edges = sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))})
    k = max(len(f) for f in faces)
    fn = np.full((len(faces), k), FILL, dtype=np.int32)
    for i, f in enumerate(faces):
        fn[i, : len(f)] = np.asarray(f, dtype=np.int32) + start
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
        v = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "max_nmesh2d_face_nodes"), fill_value=FILL)
        v.start_index = start
        v[:] = fn


def write_faces_gpkg(path, land_polys, channel_polys=()):
    rows = [("block", g) for g in land_polys] + [("channel", g) for g in channel_polys]
    gpd.GeoDataFrame(
        {"cls": [c for c, _ in rows], "zone": "aoi", "h": 16.0},
        geometry=[g for _, g in rows],
        crs=CRS,
    ).to_file(path, layer="faces", driver="GPKG")


def test_default_scaling_unchanged_and_four_x_scales_non_channel_once():
    btm = load_btm()
    reg = box(0, 0, 1400, 400)
    aoi = box(0, 0, 300, 400)
    roads = box(0, 180, 1400, 220)
    chan = box(150, 0, 170, 400)
    f1 = btm.build_partition(reg, aoi, roads, chan, size_scale=1.0)
    f1_default = btm.build_partition(reg, aoi, roads, chan)
    assert f1.equals(f1_default)

    f4 = btm.build_partition(reg, aoi, roads, chan, size_scale=4.0)
    assert (f4.cls == "channel").sum() == (f1.cls == "channel").sum()
    assert f4.loc[f4.cls == "channel", "h"].isna().all()
    for cls, zone, h in zip(f4.cls, f4.zone, f4.h):
        if cls != "channel":
            z = zone if zone == "aoi" else int(zone)
            assert h == 4.0 * btm.face_size(cls, z, 1.0)
    a1 = sorted({round(v, 6) for v in btm.pslg(f1)[2][:, 3]})
    a4 = sorted({round(v, 6) for v in btm.pslg(f4)[2][:, 3]})
    assert a4 == [round(16.0 * a, 6) for a in a1]

    with pytest.raises(SystemExit, match="size-scale"):
        btm.check_faces_scale(f4, 1.0)


def test_sliver_merge_at_scale_4_drops_channel_surrounded_land_island():
    btm = load_btm()
    reg = box(0, 0, 400, 400)
    aoi = reg
    roads = Polygon()
    # Channel ring encloses a 40m x 40m (1600 m2) land island: kept at 1x (128 m2) but < 64^2/2 (2048 m2) at 4x.
    ring = box(160, 160, 240, 240).difference(box(180, 180, 220, 220))
    f1 = btm.build_partition(reg, aoi, roads, ring, size_scale=1.0)
    f4 = btm.build_partition(reg, aoi, roads, ring, size_scale=4.0)
    land1 = f1.loc[f1.cls != "channel"].area.sum()
    land4 = f4.loc[f4.cls != "channel"].area.sum()
    assert land1 - land4 == pytest.approx(1600.0, abs=5.0)


def test_zero_index_in_one_based_face_table_is_rejected_not_treated_as_fill(tmp_path):
    x, y, quads = quad_grid(2, 1, 2.0)
    net = tmp_path / "mesh2d_net.nc"
    faces = tmp_path / "mesh_boundaries.gpkg"
    write_net(net, x, y, quads, start=1)
    write_faces_gpkg(faces, [box(X0, Y0, X0 + 4, Y0 + 2)])
    with netCDF4.Dataset(net, "r+") as ds:
        ds.set_auto_mask(False)
        row = ds["mesh2d_face_nodes"][1, :].copy()
        row[3] = 0
        ds["mesh2d_face_nodes"][1, :] = row
    stats = sr_mesh.mesh_stats(net, faces)
    assert stats["invalid_faces"] == 1, f"1-based face with invalid node 0 passed as valid: {stats}"
    assert sr_mesh.mesh_gates(stats)["valid_connectivity"] is False


def test_verify_detects_spatially_shifted_land_masks_with_equal_area(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for name in ("OSM_Roads.gpkg", "Stormdrain.gpkg", "FloodManagement.gpkg"):
        (dataset / name).write_bytes(name.encode())
    gpd.GeoDataFrame(geometry=[box(X0, Y0, X0 + 16, Y0 + 16)], crs=CRS).to_file(
        dataset / "wob_regions.gpkg", layer="white_oak_sub1", driver="GPKG"
    )
    cfg = dataset / "sr" / "config.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("dataset: ..\nroi_layer: wob_regions.gpkg:white_oak_sub1\nscale: 4\n", encoding="utf-8")

    def fake_gen(args):
        opts = dict(zip(args[::2], args[1::2]))
        out = Path(opts["--out-dir"])
        scale = float(opts["--size-scale"])
        if scale == 1.0:
            write_net(out / "mesh2d_net.nc", *quad_grid(16, 16, 1.0, x0=X0, y0=Y0))
            write_faces_gpkg(out / "mesh_boundaries.gpkg", [box(X0, Y0, X0 + 16, Y0 + 16)])
            faces_n = 256
        else:
            # Coarse mesh shifted completely off the fine land domain, yet same total area (256 m2).
            write_net(out / "mesh2d_net.nc", *quad_grid(4, 4, 4.0, x0=X0 + 100, y0=Y0))
            write_faces_gpkg(out / "mesh_boundaries.gpkg", [box(X0 + 100, Y0, X0 + 116, Y0 + 16)])
            faces_n = 16
        Path(opts["--qa-json"]).write_text(json.dumps({"size_scale": scale, "counts": {"faces": faces_n}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(sr_mesh, "run_generator", fake_gen)
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 0
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "fine"]) == 0
    rc = sr_mesh.main(["--config", str(cfg), "verify"])
    assert rc == 1
    rep = json.loads((dataset / "sr" / "checks" / "mesh_pair.json").read_text(encoding="utf-8"))
    assert rep["gates"]["land_mask"] is False
    assert rep["gates"]["coarse.land_coverage"] is False
    assert rep["gates"]["fine.land_coverage"] is True
    assert rep["pair"]["land_symdiff_frac"] == pytest.approx(2.0)


def test_real_generator_cli_idempotence_and_broken_gates(tmp_path):
    d = tmp_path / "dataset"
    d.mkdir()
    roi = box(X0, Y0, X0 + 320, Y0 + 320)
    gpd.GeoDataFrame(geometry=[roi], crs=CRS).to_file(d / "wob_regions.gpkg", layer="white_oak_sub1", driver="GPKG")
    gpd.GeoDataFrame(
        {"highway": ["residential"], "oneway": ["no"], "lanes": ["2"], "name": [""]},
        geometry=[LineString([(X0, Y0 + 100), (X0 + 320, Y0 + 100)])],
        crs=CRS,
    ).to_file(d / "OSM_Roads.gpkg", driver="GPKG")
    gpd.GeoDataFrame(
        {"WIDTH": [24.0]},
        geometry=[LineString([(X0 + 200, Y0), (X0 + 200, Y0 + 320)])],
        crs=CRS,
    ).to_file(d / "Stormdrain.gpkg", layer="open_drains", driver="GPKG")
    gpd.GeoDataFrame(
        geometry=[LineString([(X0 + 190, Y0), (X0 + 190, Y0 + 320)]), LineString([(X0 + 210, Y0), (X0 + 210, Y0 + 320)])],
        crs=CRS,
    ).to_file(d / "FloodManagement.gpkg", layer="hcfcd_contours", driver="GPKG")
    cfg = d / "sr" / "config.yaml"
    cfg.parent.mkdir()
    cfg.write_text("dataset: ..\nroi_layer: wob_regions.gpkg:white_oak_sub1\nscale: 4\n", encoding="utf-8")

    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 0
    coarse_net = d / "sr" / "mesh" / "coarse" / "mesh2d_net.nc"
    mtime = coarse_net.stat().st_mtime_ns
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 0
    assert coarse_net.stat().st_mtime_ns == mtime

    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "fine"]) == 0
    assert sr_mesh.main(["--config", str(cfg), "verify"]) == 0
