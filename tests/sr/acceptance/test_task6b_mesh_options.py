import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box

from tool.scripts import sr_common as sc
from tool.scripts import sr_mesh


CRS = 32140
X0, Y0 = 300000.0, 3300000.0


def load_btm():
    spec = importlib.util.spec_from_file_location("btm_6b", sr_mesh.GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_synthetic_dataset(root, *, with_coarse_opts=False):
    root.mkdir(parents=True, exist_ok=True)
    roi = box(X0, Y0, X0 + 600, Y0 + 600)
    gpd.GeoDataFrame(geometry=[roi], crs=CRS).to_file(root / "wob_regions.gpkg", layer="white_oak_sub1", driver="GPKG")
    roads = [
        LineString([(X0, Y0 + y), (X0 + 360, Y0 + y)]) for y in (80, 160, 240, 320)
    ] + [
        LineString([(X0 + x, Y0), (X0 + x, Y0 + 360)]) for x in (80, 160, 240, 320)
    ]
    gpd.GeoDataFrame(
        {"highway": ["residential"] * len(roads), "oneway": ["no"] * len(roads), "lanes": ["2"] * len(roads), "name": [""] * len(roads)},
        geometry=roads,
        crs=CRS,
    ).to_file(root / "OSM_Roads.gpkg", driver="GPKG")
    gpd.GeoDataFrame(
        {"WIDTH": [24.0]},
        geometry=[LineString([(X0 + 480, Y0), (X0 + 480, Y0 + 600)])],
        crs=CRS,
    ).to_file(root / "Stormdrain.gpkg", layer="open_drains", driver="GPKG")
    gpd.GeoDataFrame(
        geometry=[LineString([(X0 + 468, Y0), (X0 + 468, Y0 + 600)]), LineString([(X0 + 492, Y0), (X0 + 492, Y0 + 600)])],
        crs=CRS,
    ).to_file(root / "FloodManagement.gpkg", layer="hcfcd_contours", driver="GPKG")
    (root / "sr").mkdir(exist_ok=True)
    cfg = root / "sr" / "config.yaml"
    body = "dataset: ..\nroi_layer: wob_regions.gpkg:white_oak_sub1\nscale: 4\n"
    if with_coarse_opts:
        body += "mesh:\n  coarse:\n    free_roads: true\n    scale_geometry: true\n"
    cfg.write_text(body, encoding="utf-8")
    return cfg


def cell_polygons_and_areas(net_path):
    d = sr_mesh._read_net(net_path)
    idx, valid = sr_mesh._face_table(*d["faces"], d["x"].size)
    assert valid.all()
    polys = sr_mesh._cells(d["x"], d["y"], idx)
    return polys, shapely.area(polys)


def test_stage_key_invariance_and_invalid_mesh_options(tmp_path):
    d = tmp_path / "dataset"
    cfg_plain = make_synthetic_dataset(d, with_coarse_opts=False)
    base = sc.load_config(cfg_plain)
    k_coarse_plain = sr_mesh.stage_key(base, "coarse")
    k_fine_plain = sr_mesh.stage_key(base, "fine")

    for extra in (
        "mesh: {}\n",
        "mesh:\n  coarse: {}\n",
        "mesh:\n  coarse:\n    free_roads: false\n    scale_geometry: false\n",
    ):
        alt_path = d / "sr" / "alt.yaml"
        alt_path.write_text(cfg_plain.read_text(encoding="utf-8") + extra, encoding="utf-8")
        alt = sc.load_config(alt_path)
        assert sr_mesh.stage_key(alt, "coarse") == k_coarse_plain
        assert sr_mesh.stage_key(alt, "fine") == k_fine_plain

    opts_path = d / "sr" / "opts.yaml"
    opts_path.write_text(
        cfg_plain.read_text(encoding="utf-8") + "mesh:\n  coarse:\n    free_roads: true\n    scale_geometry: true\n",
        encoding="utf-8",
    )
    opts = sc.load_config(opts_path)
    assert sr_mesh.stage_key(opts, "coarse") != k_coarse_plain
    assert sr_mesh.stage_key(opts, "fine") == k_fine_plain

    for bad_yaml in ("mesh:\n  fine:\n    free_roads: true\n", "mesh:\n  coarse:\n    free_roads: 1\n", "mesh: null\n"):
        bad_path = d / "sr" / "bad.yaml"
        bad_path.write_text(cfg_plain.read_text(encoding="utf-8") + bad_yaml, encoding="utf-8")
        with pytest.raises(sc.ConfigError):
            sr_mesh.mesh_options(sc.load_config(bad_path), "coarse")


def test_free_roads_and_scale_geometry_preserve_channels_refine_roads_and_pass_gate3(tmp_path):
    d = tmp_path / "dataset"
    cfg = make_synthetic_dataset(d, with_coarse_opts=True)
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "coarse"]) == 0
    assert sr_mesh.main(["--config", str(cfg), "build", "--mesh", "fine"]) == 0
    assert sr_mesh.main(["--config", str(cfg), "verify"]) == 0

    coarse_dir = d / "sr" / "mesh" / "coarse"
    fine_dir = d / "sr" / "mesh" / "fine"
    c_qa = json.loads((coarse_dir / "qa.json").read_text(encoding="utf-8"))
    f_qa = json.loads((fine_dir / "qa.json").read_text(encoding="utf-8"))
    assert c_qa["free_roads"] is True and c_qa["scale_geometry"] is True
    assert c_qa["limits"] == {"pslg_snap": pytest.approx(4.0), "min_seg": pytest.approx(2.0), "min_cell_area": pytest.approx(8.0)}
    assert f_qa["free_roads"] is False and f_qa["scale_geometry"] is False
    assert f_qa["limits"] == {"pslg_snap": pytest.approx(2.0), "min_seg": pytest.approx(2.0), "min_cell_area": pytest.approx(2.0)}

    # Channel hole must stay intact under --free-roads.
    channels = gpd.read_file(coarse_dir / "mesh_boundaries.gpkg", layer="channels").union_all()
    coarse_union = sr_mesh.mesh_union(coarse_dir / "mesh2d_net.nc")
    assert coarse_union.intersection(channels).area < 5.0

    # Road cells must be refined to ~16 m target while far blocks remain much coarser.
    road_field = gpd.read_file(coarse_dir / "mesh_boundaries.gpkg", layer="road_field").union_all()
    polys, areas = cell_polygons_and_areas(coarse_dir / "mesh2d_net.nc")
    on_road = shapely.intersects(polys, road_field)
    far_block = shapely.distance(polys, road_field) > 80.0
    assert on_road.any() and far_block.any()
    # Road cells: target h = 16 m -> equilateral sqrt(area) ~ 10.5 m (well below 16 m).
    assert np.median(np.sqrt(areas[on_road])) < 16.0
    # Far block cells: target h = 64 m -> median sqrt(area) > 2x road median.
    assert np.median(np.sqrt(areas[far_block])) > 2.0 * np.median(np.sqrt(areas[on_road]))

    # --from-faces with --free-roads must reject fine's faces layer (which has road edges).
    r = subprocess.run(
        [sys.executable, str(sr_mesh.GENERATOR), "--data", str(d), "--roi", "wob_regions.gpkg:white_oak_sub1",
         "--out-dir", str(fine_dir), "--from-faces", "--size-scale", "1", "--free-roads"],
        capture_output=True, text=True,
    )
    assert r.returncode != 0 and "free-roads" in r.stderr


def test_default_fine_mesh_geometry_is_identical_with_and_without_coarse_config(tmp_path):
    d1 = tmp_path / "plain"
    d2 = tmp_path / "with_opts"
    cfg1 = make_synthetic_dataset(d1, with_coarse_opts=False)
    cfg2 = make_synthetic_dataset(d2, with_coarse_opts=True)
    assert sr_mesh.main(["--config", str(cfg1), "build", "--mesh", "fine"]) == 0
    assert sr_mesh.main(["--config", str(cfg2), "build", "--mesh", "fine"]) == 0
    n1 = sr_mesh._read_net(d1 / "sr" / "mesh" / "fine" / "mesh2d_net.nc")
    n2 = sr_mesh._read_net(d2 / "sr" / "mesh" / "fine" / "mesh2d_net.nc")
    np.testing.assert_array_equal(n1["x"], n2["x"])
    np.testing.assert_array_equal(n1["y"], n2["y"])
    np.testing.assert_array_equal(n1["faces"][0], n2["faces"][0])
