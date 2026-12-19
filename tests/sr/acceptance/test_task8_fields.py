import copy
import json
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
from shapely.geometry import LineString, box

from tool.scripts import landuse_fields as lf
from tool.scripts import sr_common as sc


CRS = "EPSG:32140"


def write_ugrid(path, polygons):
    nodes = {}
    nx, ny = [], []
    face_nodes = []
    fx, fy = [], []
    max_n = max(len(p.exterior.coords) - 1 for p in polygons)
    for poly in polygons:
        c = poly.centroid
        fx.append(c.x)
        fy.append(c.y)
        ring = list(poly.exterior.coords)[:-1]
        ids = []
        for pt in ring:
            if pt not in nodes:
                nodes[pt] = len(nx)
                nx.append(pt[0])
                ny.append(pt[1])
            ids.append(nodes[pt])
        ids.extend([-1] * (max_n - len(ids)))
        face_nodes.append(ids)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("mesh2d_nNodes", len(nx))
        nc.createDimension("mesh2d_nFaces", len(polygons))
        nc.createDimension("mesh2d_nMax_face_nodes", max_n)
        nc.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))[:] = nx
        nc.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))[:] = ny
        nc.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))[:] = fx
        nc.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))[:] = fy
        fn = nc.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=-1)
        fn.start_index = 0
        fn[:] = face_nodes
    return Path(path)


def params_yaml_path():
    return Path(lf.__file__).resolve().parents[2] / "houston" / "landuse_params.yaml"


def build_dataset(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    parcels = gpd.GeoDataFrame(
        {
            "HCAD_NUM": ["0002", "0001", "0003"],
            "group_dscr": ["Commercial", "Single-Family Residential", None],
        },
        geometry=[box(0, 0, 10, 10), box(0, 0, 10, 10), box(20, 0, 30, 10)],
        crs=CRS,
    )
    roads = gpd.GeoDataFrame(
        {"highway": ["primary_link"]},
        geometry=[LineString([(20, 5), (40, 5)])],
        crs=CRS,
    )
    parcels.to_file(root / "LandbaseAndRoads.gpkg", layer="parcels_landuse", driver="GPKG")
    roads.to_file(root / "OSM_Roads.gpkg", layer="roads", driver="GPKG")
    params = lf.load_params(params_yaml_path(), root)
    return root, params


def test_determinism_units_zero_impervious_and_honest_coverage(tmp_path):
    root, params = build_dataset(tmp_path)
    polys = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(100, 100, 140, 140)]
    net = write_ugrid(tmp_path / "mesh2d_net.nc", polys)
    out = tmp_path / "fields"
    summary = lf.write_fields(net, params, out)
    man = np.loadtxt(out / "manning.xyz")
    inf = np.loadtxt(out / "infiltration.xyz")
    assert man[:, 2].tolist() == [0.08, 0.016, 0.05]
    assert inf[:, 2].tolist() == pytest.approx([2.5 * 0.40 * 24.0, 0.0, 2.5 * 0.90 * 24.0])
    assert summary["origins"] == {"parcel": 1, "road": 1, "open": 1}
    assert summary["fractions"]["open"] == pytest.approx(1 / 3)
    assert summary["area_m2"]["total"] == pytest.approx(1800.0)
    assert summary["area_m2"]["origins"] == pytest.approx({"parcel": 100.0, "road": 100.0, "open": 1600.0})
    assert summary["area_m2"]["classes"]["open"] == pytest.approx(1600.0)
    assert summary["area_fractions"]["parcel"] == pytest.approx(100.0 / 1800.0)
    assert summary["area_fractions"]["open"] == pytest.approx(1600.0 / 1800.0)
    assert summary["landuse_calibrated"] is False
    assert str(root) not in json.dumps(summary)


def test_area_shoelace_with_one_based_mixed_tri_quad_at_houston_coords_and_missing_topology(tmp_path):
    x0, y0 = 935000.0, 4225000.0
    net = tmp_path / "mixed_houston.nc"
    with netCDF4.Dataset(net, "w") as nc:
        nc.createDimension("n", 7)
        nc.createDimension("f", 2)
        nc.createDimension("m", 4)
        nc.createVariable("mesh2d_node_x", "f8", ("n",))[:] = [x0, x0 + 6, x0, x0 + 10, x0 + 14, x0 + 14, x0 + 10]
        nc.createVariable("mesh2d_node_y", "f8", ("n",))[:] = [y0, y0, y0 + 4, y0, y0, y0 + 5, y0 + 5]
        nc.createVariable("mesh2d_face_x", "f8", ("f",))[:] = [x0 + 2, x0 + 12]
        nc.createVariable("mesh2d_face_y", "f8", ("f",))[:] = [y0 + 1, y0 + 2.5]
        fn = nc.createVariable("mesh2d_face_nodes", "i4", ("f", "m"), fill_value=-2147483647)
        fn.start_index = 1
        fn[:] = np.ma.masked_equal([[1, 2, 3, -2147483647], [4, 5, 6, 7]], -2147483647)
    areas = lf.read_face_areas(net, 2)
    assert areas.tolist() == pytest.approx([12.0, 20.0], abs=1e-2)

    bare = tmp_path / "bare.nc"
    with netCDF4.Dataset(bare, "w") as nc:
        nc.createDimension("f", 1)
        nc.createVariable("mesh2d_face_x", "f8", ("f",))[:] = [x0]
        nc.createVariable("mesh2d_face_y", "f8", ("f",))[:] = [y0]
    with pytest.raises(sc.StageError):
        lf.read_face_areas(bare, 1)


def test_rotated_parcel_order_and_unknown_group(tmp_path):
    _, params = build_dataset(tmp_path)
    rows = [
        ("0020", "Commercial", box(0, 0, 10, 10)),
        ("0005", "Single-Family Residential", box(0, 0, 10, 10)),
        ("0010", "Undeveloped", box(0, 0, 10, 10)),
    ]
    roads = gpd.GeoDataFrame({"highway": []}, geometry=[], crs=CRS)
    results = []
    for shift in range(3):
        shifted = rows[shift:] + rows[:shift]
        p = gpd.GeoDataFrame(
            {"id": [r[0] for r in shifted], "label": [r[1] for r in shifted]},
            geometry=[r[2] for r in shifted],
            crs=CRS,
        )
        results.append(lf.classify(np.array([[5.0, 5.0]]), p, roads, params))
    assert all(r[0].tolist() == ["residential"] and r[1].tolist() == ["parcel"] for r in results)

    bad = gpd.GeoDataFrame({"id": ["0001"], "label": ["Airfield"]}, geometry=[box(0, 0, 10, 10)], crs=CRS)
    with pytest.raises(sc.ConfigError, match="Airfield"):
        lf.classify(np.array([[5.0, 5.0]]), bad, roads, params)


def test_attach_idempotence_mdu_keys_and_1d_preservation(tmp_path):
    root, params = build_dataset(tmp_path)
    polys = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(100, 100, 140, 140)]
    net = write_ugrid(tmp_path / "mesh2d_net.nc", polys)
    fields = tmp_path / "fields"
    lf.write_fields(net, params, fields)

    fm = tmp_path / "model" / "dflowfm"
    fm.mkdir(parents=True)
    write_ugrid(fm / "DFM_net.nc", polys)
    (fm / "fieldFile.ini").write_text(
        "[General]\nfileVersion = 2.00\nfileType = iniField\n\n"
        "[Initial]\nquantity = waterdepth\ndataFile = initialwaterdepth.ini\ndataFileType = 1dField\nlocationType = 1d\n\n"
        "[Parameter]\nquantity = frictioncoefficient\ndataFile = roughness_1d.ini\ndataFileType = 1dField\nlocationType = 1d\n",
        encoding="utf-8",
    )
    (fm / "DFM.mdu").write_text(
        "[Geometry]\nfrictFile = roughness_0.ini\niniFieldFile = fieldFile.ini\n\n"
        "[Physics]\nunifFrictType = 0\nunifFrictCoef1D = 0.023\n\n"
        "[GRW]\nGroundWater = 1\nInfiltrationModel = 0\nUnifInfiltrationCapacity = 1e-6\n",
        encoding="utf-8",
    )
    lf.attach_fields(fm, fields)
    snap = {p.name: p.read_bytes() for p in fm.iterdir() if p.is_file()}
    lf.attach_fields(fm, fields)
    assert {p.name: p.read_bytes() for p in fm.iterdir() if p.is_file()} == snap

    mdu = (fm / "DFM.mdu").read_text(encoding="utf-8")
    assert "unifFrictType = 1" in mdu
    assert "GroundWater = 0" in mdu
    assert "InfiltrationModel = 2" in mdu
    assert "UnifInfiltrationCapacity = 0" in mdu
    assert "frictFile = roughness_0.ini" in mdu

    ini = (fm / "fieldFile.ini").read_text(encoding="utf-8")
    assert "initialwaterdepth.ini" in ini
    assert "roughness_1d.ini" in ini, "attach_fields overwrote an existing 1D frictioncoefficient Parameter block"


def test_cli_generate_preserves_prior_stage_on_failure_and_attach_regenerates(tmp_path):
    root, _ = build_dataset(tmp_path)
    (root / "sr" / "mesh" / "coarse").mkdir(parents=True)
    polys = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(100, 100, 140, 140)]
    write_ugrid(root / "sr" / "mesh" / "coarse" / "mesh2d_net.nc", polys)
    params_copy = root / "sr" / "landuse_params.yaml"
    params_copy.write_text(params_yaml_path().read_text(encoding="utf-8"), encoding="utf-8")
    cfg = root / "sr" / "config.yaml"
    cfg.write_text("dataset: ..\nparams: landuse_params.yaml\n", encoding="utf-8")

    assert lf.main(["--config", str(cfg), "generate", "--mesh", "coarse"]) == 0
    stage_dir = root / "sr" / "fields" / "coarse"
    good_man = (stage_dir / "manning.xyz").read_bytes()

    params_copy.write_text(
        params_copy.read_text(encoding="utf-8").replace("pervious_rate_mm_h: 2.5", "pervious_rate_mm_h: 99.0"),
        encoding="utf-8",
    )
    assert lf.main(["--config", str(cfg), "generate", "--mesh", "coarse"]) == 1
    assert (stage_dir / "manning.xyz").read_bytes() == good_man

    params_copy.write_text(params_yaml_path().read_text(encoding="utf-8"), encoding="utf-8")
    model_root = tmp_path / "dem_filtered_model"
    fm = model_root / "dflowfm"
    fm.mkdir(parents=True)
    write_ugrid(fm / "DFM_net.nc", polys[:2])
    (fm / "fieldFile.ini").write_text("[General]\nfileVersion = 2.00\n", encoding="utf-8")
    (fm / "DFM.mdu").write_text("[Physics]\nunifFrictType = 0\n", encoding="utf-8")
    assert lf.main(["--config", str(cfg), "attach", "--mesh", "coarse", "--model", str(model_root)]) == 0
    assert len(np.loadtxt(fm / "manning.xyz")) == 2
    assert (stage_dir / "manning.xyz").read_bytes() == good_man
