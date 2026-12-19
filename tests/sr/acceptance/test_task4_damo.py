import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from tool.scripts import sr_damo
from tool.scripts.sr_common import ConfigError, StageError


def make_dem(path, epsg=26915, value=15.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32",
        crs=f"EPSG:{epsg}", transform=from_origin(260000, 3300000, 10, 10), nodata=-9999.0,
    ) as dst:
        dst.write(np.full((4, 4), value, dtype="float32"), 1)


def make_dem_tiles(dem_dir):
    dem_dir.mkdir(parents=True, exist_ok=True)
    for x in range(24, 28):
        for y in range(330, 333):
            (dem_dir / f"USGS_1M_15_x{x}y{y}_2024.tif").write_bytes(b"tile")


@pytest.fixture
def env(tmp_path):
    dataset = tmp_path / "houston_white_oak_bayou"
    dataset.mkdir()
    (dataset / "sr").mkdir()
    dem_dir = tmp_path / "dem1m"
    make_dem_tiles(dem_dir)
    adapter = tmp_path / "HyDAMOAdapter"
    (adapter / "src").mkdir(parents=True)
    (adapter / "src" / "__main__.py").write_text("# stub\n", encoding="utf-8")
    engine = tmp_path / "engine"
    engine.mkdir()
    for name in (
        "FloodManagement.gpkg", "LandbaseAndRoads.gpkg", "Stormdrain.gpkg", "Topography.gpkg",
        "WastewaterUtilities.gpkg", "WaterUtilities_noSysValve.gpkg", "OSM_Roads.gpkg",
        "region.shp", "region.shx", "region.dbf", "region.prj", "region.cpg",
    ):
        (dataset / name).write_bytes(b"stub")
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs=32140).to_file(dataset / "mesh_boundaries.gpkg", layer="faces")
    gpd.GeoDataFrame(geometry=[box(0, 0, 6, 10)], crs=32140).to_file(dataset / "wob_regions.gpkg", layer="white_oak_sub1")
    gpd.GeoDataFrame(geometry=[box(4, 0, 10, 10)], crs=32140).to_file(dataset / "wob_regions.gpkg", layer="white_oak_sub2")
    rules = {
        "settings": {"source_root": ".", "target_root": "output", "region": "region.shp"},
        "rules": [
            {"id": "dem", "geometry": "raster", "target": {"path": "rasters/dem.tif"},
             "sources": [{"glob": "../../old/USGS_1M_15_x2[4-7]y33[0-2]_*.tif"}]},
            {"id": "open_channels", "target": {"layer": "hydroobject"}},
            {"id": "placeholder_weir", "status": "placeholder", "target": {"layer": "stuw"}},
            {"id": "ctx_only", "status": "context", "target": {"layer": "_ctx"}},
            {"id": "drop_only", "status": "drop", "target": {"layer": "_drop"}},
            {"id": "pumps", "emits": [{"target": {"layer": "pomp"}}]},
        ],
    }
    (dataset / "rules.yaml").write_text(yaml.safe_dump(rules, sort_keys=False), encoding="utf-8")
    out = dataset / "output"
    out.mkdir()
    (out / "source.yaml").write_text(
        "hydroobject: {source: template.gpkg, layer: hydroobject}\n"
        "raster_dem: {source: rasters/dem_32140.tif}\n",
        encoding="utf-8",
    )
    (out / "build.json").write_text('{"dimr_path": "G:\\\\old\\\\run_dimr.bat"}', encoding="utf-8")
    cfg = dataset / "sr" / "config.yaml"
    cfg.write_text(
        yaml.safe_dump({
            "dataset": "..", "dem_dir": str(dem_dir), "adapter_root": str(adapter), "engine_bin": str(engine),
        }),
        encoding="utf-8",
    )
    return dataset, dem_dir, cfg


def test_render_rules_preserves_source_and_validates_12_tiles(env, tmp_path):
    dataset, dem_dir, _ = env
    src = dataset / "rules.yaml"
    before = src.read_bytes()
    out_rules = tmp_path / "stage" / "rules.prod.yaml"
    assert sr_damo.render_rules(src, dem_dir, out_rules) == out_rules
    assert src.read_bytes() == before
    rendered = yaml.safe_load(out_rules.read_text(encoding="utf-8"))
    assert rendered["settings"] == {"source_root": ".", "region": "region.shp", "target_root": "output"}
    assert rendered["rules"][0]["sources"][0]["glob"] == f"dem1m/{sr_damo.DEM_GLOB}"
    assert (out_rules.parent / "dem1m").resolve() == dem_dir.resolve()

    (dem_dir / "USGS_1M_15_x27y332_2024.tif").unlink()
    with pytest.raises(StageError, match="x27y332"):
        sr_damo.render_rules(src, dem_dir, tmp_path / "stage2" / "rules.prod.yaml")


def test_verify_rules_distinguishes_declared_skips_from_skipped_active_or_placeholder(env):
    dataset, _, _ = env
    rules = yaml.safe_load((dataset / "rules.yaml").read_text(encoding="utf-8"))
    good = [
        SimpleNamespace(id="dem", status="active", skipped=False, rows=0),
        SimpleNamespace(id="open_channels", status="active", skipped=False, rows=5),
        SimpleNamespace(id="placeholder_weir", status="placeholder", skipped=False, rows=0),
        SimpleNamespace(id="ctx_only", status="context", skipped=True, rows=0),
        SimpleNamespace(id="drop_only", status="drop", skipped=True, rows=0),
        SimpleNamespace(id="pumps:pomp", status="active", skipped=False, rows=1),
    ]
    sr_damo.verify_rules(good, rules)

    bad_placeholder = [SimpleNamespace(**vars(x)) for x in good]
    bad_placeholder[2].skipped = True
    with pytest.raises(StageError, match="placeholder_weir"):
        sr_damo.verify_rules(bad_placeholder, rules)

    extra = good + [SimpleNamespace(id="stray", status="active", skipped=False, rows=1)]
    with pytest.raises(StageError, match="stray"):
        sr_damo.verify_rules(extra, rules)

    dup = good + [good[0]]
    with pytest.raises(StageError, match="duplicate"):
        sr_damo.verify_rules(dup, rules)


def test_path_escape_in_rules_target_is_rejected(env, monkeypatch):
    dataset, _, cfg = env
    rules = yaml.safe_load((dataset / "rules.yaml").read_text(encoding="utf-8"))
    rules["rules"][1]["target"] = {"path": "../escaped.gpkg", "layer": "hydroobject"}
    (dataset / "rules.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    called = []
    monkeypatch.setattr(sr_damo.subprocess, "run", lambda *a, **kw: called.append(a))
    assert sr_damo.main(["--config", str(cfg), "build"]) == 1
    assert called == []


def test_postprocessing_order_inline_reproject_and_only_sub1_promoted(env, monkeypatch):
    dataset, _, cfg = env
    steps = []
    adapter_stdout = "\n".join([
        "dem                            active       ok    rows=0      output/rasters/dem.tif",
        "open_channels                  active       ok    rows=2      {'layer': 'hydroobject'}",
        "placeholder_weir               placeholder  ok    rows=0      {'layer': 'stuw'}",
        "ctx_only                       context      skip  rows=0      {'layer': '_ctx'}",
        "drop_only                      drop         skip  rows=0      {'layer': '_drop'}",
        "pumps:pomp                     active       ok    rows=0      {'layer': 'pomp'}",
    ]) + "\n"

    def fake_run(argv, *, cwd, check, **kwargs):
        cmd = argv[2:] if argv[1] == "-u" else argv[1:]
        name = cmd[0] if cmd[0] == "-m" else Path(cmd[0]).name
        steps.append((name, cmd[1:]))
        if name == "-m":
            stage = Path(cmd[-1]).parent
            out = stage / "output"
            make_dem(out / "rasters" / "dem.tif", epsg=26915, value=14.5)
            gpd.GeoDataFrame(
                {"code": ["R_1", "R_2"]},
                geometry=[LineString([(1, 5), (5, 5)]), LineString([(6, 5), (9, 5)])],
                crs=32140,
            ).to_file(out / "template.gpkg", layer="hydroobject")
            gpd.GeoDataFrame(geometry=[], crs=32140).to_file(out / "template.gpkg", layer="stuw")
            gpd.GeoDataFrame(geometry=[], crs=32140).to_file(out / "template.gpkg", layer="pomp")
            return subprocess.CompletedProcess(argv, 0, stdout=adapter_stdout)
        if name == "split_wob_submodels.py":
            stage = Path(cmd[-1])
            for sub_name in ("sub1", "sub2"):
                sub = stage / "submodels" / sub_name
                sub.mkdir(parents=True)
                gpd.GeoDataFrame(geometry=[box(0, 0, 6, 10)], crs=32140).to_file(sub / "region.shp")
                gpd.GeoDataFrame({"code": [f"R_{sub_name}"]}, geometry=[LineString([(1, 1), (2, 2)])], crs=32140).to_file(
                    sub / "template.gpkg", layer="hydroobject"
                )
            (stage / "submodels" / "manifest.json").write_text(
                json.dumps({"dem": str(stage / "output/rasters/dem.tif"), "submodels": {"sub1": {}, "sub2": {}}}),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(sr_damo.subprocess, "run", fake_run)
    monkeypatch.setattr(sr_damo, "check_sub1", lambda p: {"hydroobject": 1})
    assert sr_damo.main(["--config", str(cfg), "build"]) == 0

    names = [n for n, _ in steps]
    expected_base = [Path(s[0]).name for s in sr_damo.BASE_STEPS]
    expected_sub1 = [Path(s[0]).name for s in sr_damo.SUB1_STEPS]
    assert names == ["-m", *expected_base, *expected_sub1]
    assert (dataset / "output" / "rasters" / "dem.tif").is_file()
    assert (dataset / "output" / "rasters" / "dem_32140.tif").is_file()
    with rasterio.open(dataset / "output" / "rasters" / "dem_32140.tif") as ds:
        assert ds.crs.to_epsg() == 32140
    assert (dataset / "submodels" / "sub1" / "template.gpkg").is_file()
    assert not (dataset / "submodels" / "sub2").exists()
    manifest = json.loads((dataset / "submodels" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dem"] == "../output/rasters/dem.tif"
    assert "build-" not in json.dumps(manifest)
    built_cfg = json.loads((dataset / "output" / "build.json").read_text(encoding="utf-8"))
    assert built_cfg["dimr_path"].endswith("run_dimr.sh")


def test_first_publish_rollback_removes_partial_sub1_and_restores_output(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "output").mkdir(parents=True)
    (dataset / "output" / "source.yaml").write_text("original\n", encoding="utf-8")
    cached = tmp_path / "cached"
    for rel, body in (("output/source.yaml", "new\n"), ("submodels/sub1/template.gpkg", "gpkg"), ("submodels/manifest.json", "{}")):
        p = cached / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    tx = tmp_path / "publish"
    real_replace = os.replace

    def fail_on_manifest(src, dst):
        if Path(src).name == "manifest.json":
            raise PermissionError("simulated failure on manifest")
        return real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(sr_damo.os, "replace", fail_on_manifest)
        with pytest.raises(PermissionError, match="manifest"):
            sr_damo._publish(dataset, cached, tx)
    assert (dataset / "output" / "source.yaml").read_text(encoding="utf-8") == "original\n"
    assert not (dataset / "submodels" / "sub1").exists()
    assert not (dataset / "submodels" / "manifest.json").exists()


def test_check_sub1_rejects_bad_elevations_and_negative_discharge(tmp_path):
    gpkg = tmp_path / "template.gpkg"
    line = LineString([(0, 0), (10, 10)])
    gpd.GeoDataFrame({"code": ["R_1"]}, geometry=[line], crs=32140).to_file(gpkg, layer="hydroobject")
    gpd.GeoDataFrame(
        {"code": ["DU_1"], "hoogtebinnenonderkantbov": [5.0], "hoogtebinnenonderkantbene": [4.5]},
        geometry=[line], crs=32140,
    ).to_file(gpkg, layer="duikersifonhevel")
    gpd.GeoDataFrame(
        {
            "code": ["BC_1", "BC_2"],
            "typerandvoorwaarde": ["debiet vaste waarde", "waterstand vaste waarde"],
            "debiet": [-0.5, None],
            "waterstand": [None, 0.1],
        },
        geometry=[Point(0, 0), Point(10, 10)], crs=32140,
    ).to_file(gpkg, layer="hydrologischerandvoorwaarde")
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs=32140).to_file(tmp_path / "region.shp")
    (tmp_path / "source.yaml").write_text(
        yaml.safe_dump({k: {"source": "template.gpkg", "layer": k} for k in ("hydroobject", "duikersifonhevel", "hydrologischerandvoorwaarde")}),
        encoding="utf-8",
    )
    xsec = tmp_path / "crosssection"
    xsec.mkdir()
    for name in ("circle", "rectangle", "yz", "zw"):
        (xsec / f"{name}_definition.csv").write_text("name\n", encoding="utf-8")
    (xsec / "trapezium_definition.csv").write_text("name,bottomlevel\nsec1,4.0\n", encoding="utf-8")
    (xsec / "crosssection_location.csv").write_text("branchid,definition,shift\nR_1,sec1,0.0\n", encoding="utf-8")

    with pytest.raises(StageError, match="boundaries"):
        sr_damo.check_sub1(tmp_path)


def test_hard_crash_mid_publish_recovers_cleanly_on_retry(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "output").mkdir(parents=True)
    (dataset / "output" / "source.yaml").write_text("old\n", encoding="utf-8")
    cached = tmp_path / "cached"
    for rel, body in (("output/source.yaml", "new\n"), ("submodels/sub1/template.gpkg", "gpkg"), ("submodels/manifest.json", "{}")):
        p = cached / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    tx = tmp_path / "publish"
    code = """
import os, sys
from pathlib import Path
from tool.scripts import sr_damo

dataset, cached, tx = map(Path, sys.argv[1:4])
real_replace = os.replace
def crash_after_backup(src, dst):
    real_replace(src, dst)
    if Path(src) == dataset / "output":
        os._exit(44)
sr_damo.os.replace = crash_after_backup
sr_damo._publish(dataset, cached, tx)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(dataset), str(cached), str(tx)], capture_output=True, text=True)
    assert proc.returncode == 44, proc.stderr
    assert (tx / "ready.json").is_file()
    assert not (dataset / "output").exists()
    sr_damo._finish_publish(dataset, tx)
    assert (dataset / "output" / "source.yaml").read_text(encoding="utf-8") == "new\n"
    assert (dataset / "submodels" / "sub1" / "template.gpkg").read_text(encoding="utf-8") == "gpkg"
    assert (dataset / "submodels" / "manifest.json").read_text(encoding="utf-8") == "{}"
    assert not tx.exists()

