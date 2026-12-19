import json
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from tool.scripts import sr_damo
from tool.scripts.split_wob_submodels import assign
from tool.scripts.sr_common import StageError


def raster(path, epsg):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32",
        crs=f"EPSG:{epsg}", transform=from_origin(270000, 3300000, 1, 1),
    ) as dst:
        dst.write(np.full((2, 2), 12.0, dtype="float32"), 1)


@pytest.fixture
def damo(dataset, tmp_path):
    dem_dir = tmp_path / "dem tiles"
    dem_dir.mkdir()
    for x in range(24, 28):
        for y in range(330, 333):
            (dem_dir / f"USGS_1M_15_x{x}y{y}_mock.tif").touch()
    adapter = tmp_path / "adapter"
    (adapter / "src").mkdir(parents=True)
    (adapter / "src/cli.py").write_text("# mock external adapter\n")
    engine = tmp_path / "engine"
    engine.mkdir()
    rules = {
        "settings": {"source_root": ".", "target_root": "output", "region": "region.shp"},
        "rules": [
            {"id": "dem", "geometry": "raster", "target": {"path": "rasters/dem.tif"},
             "sources": [{"glob": "../raw/dem1m/USGS_1M_15_x2[4-7]y33[0-2]_*.tif"}]},
            {"id": "branches", "target": {"layer": "hydroobject"}},
            {"id": "empty", "status": "placeholder", "target": {"path": "empty.csv"}},
            {"id": "context", "status": "context", "target": {"layer": "_context"}},
            {"id": "drops", "status": "drop", "target": {"layer": "_drops"}},
            {"id": "fanout", "emits": [{"target": {"layer": "pomp"}}]},
        ],
    }
    (dataset / "rules.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    for name in (
        "FloodManagement.gpkg", "LandbaseAndRoads.gpkg", "Stormdrain.gpkg", "Topography.gpkg",
        "WastewaterUtilities.gpkg", "WaterUtilities_noSysValve.gpkg", "OSM_Roads.gpkg",
        "region.shp", "region.shx", "region.dbf", "region.prj", "region.cpg",
    ):
        (dataset / name).touch()
    for name, layers in (
        ("mesh_boundaries.gpkg", {"faces": box(0, 0, 5, 3)}),
        ("wob_regions.gpkg", {"white_oak_sub1": box(0, 0, 3, 3), "white_oak_sub2": box(1, 0, 5, 3)}),
    ):
        for layer, geometry in layers.items():
            gpd.GeoDataFrame(geometry=[geometry], crs=32140).to_file(dataset / name, layer=layer)
    output = dataset / "output"
    output.mkdir()
    (output / "source.yaml").write_text(
        "hydroobject: {source: template.gpkg, layer: hydroobject}\n"
        "raster_dem: {source: rasters/dem_32140.tif}\n", encoding="utf-8",
    )
    (output / "build.json").write_text('{"dimr_path":"run_dimr.bat"}', encoding="utf-8")
    config = dataset / "sr/config.yaml"
    config.write_text(yaml.safe_dump({
        "dataset": "..", "dem_dir": str(dem_dir), "adapter_root": str(adapter),
        "engine_bin": str(engine),
    }), encoding="utf-8")
    return dataset, dem_dir, config


def test_render_rules_redirects_dem_and_preserves_source(damo, tmp_path):
    dataset, dem_dir, _ = damo
    source = dataset / "rules.yaml"
    original = source.read_bytes()
    target = tmp_path / "stage/rules.prod.yaml"
    assert sr_damo.render_rules(source, dem_dir, target) == target
    result = yaml.safe_load(target.read_text())
    assert source.read_bytes() == original
    assert result["settings"] == {"source_root": ".", "region": "region.shp", "target_root": "output"}
    assert result["rules"][0]["sources"] == [
        {"glob": "dem1m/USGS_1M_15_x2[4-7]y33[0-2]_*.tif"}
    ]
    assert (target.parent / "dem1m").resolve() == dem_dir


def test_missing_dem_tile_cannot_be_replaced_by_duplicate(damo, tmp_path):
    dataset, dem_dir, _ = damo
    (dem_dir / "USGS_1M_15_x24y330_mock.tif").unlink()
    (dem_dir / "USGS_1M_15_x24y331_other.tif").touch()
    with pytest.raises(StageError, match="x24y330"):
        sr_damo.render_rules(dataset / "rules.yaml", dem_dir, tmp_path / "rules.prod.yaml")


def test_verify_rules_accepts_declared_skips_and_empty_placeholders(damo):
    dataset, _, _ = damo
    rules = yaml.safe_load((dataset / "rules.yaml").read_text())
    results = [
        {"id": name, "status": status, "skipped": skipped, "rows": 0}
        for name, status, skipped in [
            ("dem", "active", False), ("branches", "active", False),
            ("empty", "placeholder", False), ("context", "context", True),
            ("drops", "drop", True), ("fanout:pomp", "active", False),
        ]
    ]
    assert sr_damo.verify_rules(results, rules) is None
    with pytest.raises(StageError, match="fanout:pomp"):
        sr_damo.verify_rules(results[:-1], rules)
    results[1]["skipped"] = True
    with pytest.raises(StageError, match="branches"):
        sr_damo.verify_rules(results, rules)


def test_retry_order_overlap_and_publication(damo, monkeypatch):
    dataset, _, config = damo
    commands = []
    attempt = 0
    omit_output = False
    results = """dem active ok rows=0 raster
branches active ok rows=2 {'layer': 'hydroobject'}
empty placeholder ok rows=0 {'path': 'empty.csv'}
context context skip rows=0 {'layer': '_context'}
drops drop skip rows=0 {'layer': '_drops'}
fanout:pomp active ok rows=0 {'layer': 'pomp'}
"""

    def run(argv, *, cwd, check, **kwargs):
        nonlocal attempt
        if argv[1] == "-u":
            argv = argv[:1] + argv[2:]
        name = Path(argv[1]).name
        commands.append(name)
        if name == "-m":
            attempt += 1
            assert cwd.name == "adapter"
            stage = Path(argv[-1]).parent
            assert stage.is_relative_to(dataset / "sr/work/damo")
            assert not (stage / "output").exists()
            assert (stage / "wob_regions.gpkg").resolve() == dataset / "wob_regions.gpkg"
            output = stage / "output"
            raster(output / "rasters/dem.tif", 26915)
            if attempt == 1:
                raise subprocess.CalledProcessError(1, argv)
            lines = gpd.GeoDataFrame(
                {"code": ["R_overlap", "R_sub2"]},
                geometry=[LineString([(1, 1), (3, 1)]), LineString([(3, 1), (5, 1)])], crs=32140,
            )
            if not omit_output:
                lines.to_file(output / "template.gpkg", layer="hydroobject")
            gpd.GeoDataFrame(geometry=[], crs=32140).to_file(output / "template.gpkg", layer="pomp")
            (output / "empty.csv").write_text("name\n", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, stdout=results)
        if name == "reproject_dem.py":
            raster(Path(argv[2]).with_name("dem_32140.tif"), 32140)
        if name == "fill_storage_levels.py":
            with rasterio.open(Path(argv[2]) / "rasters/dem_32140.tif") as dem:
                assert dem.crs.to_epsg() == 32140
        if name == "split_wob_submodels.py":
            stage = Path(argv[-1])
            rois = [gpd.read_file(stage / "wob_regions.gpkg", layer=f"white_oak_sub{i}") for i in (1, 2)]
            lines = gpd.read_file(stage / "output/template.gpkg", layer="hydroobject")
            owners = assign(lines.geometry.interpolate(0.5, normalized=True), [roi.union_all() for roi in rois])
            for i, roi in enumerate(rois):
                sub = stage / f"submodels/sub{i + 1}"
                sub.mkdir(parents=True)
                roi.to_file(sub / "region.shp")
                lines[owners == i].to_file(sub / "template.gpkg", layer="hydroobject")
            (stage / "submodels/manifest.json").write_text(
                json.dumps({"submodels": {"sub1": {}, "sub2": {}}}), encoding="utf-8",
            )
        if name == "setup_boundary_conditions.py":
            assert Path(argv[2]).parent.name == "sub1"
            assert argv[3:5] == ["--direction", "topo"]
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(sr_damo.subprocess, "run", run)
    monkeypatch.setattr(sr_damo, "check_sub1", lambda _: {"hydroobject": 1})
    reprojection_script = ["reproject_dem.py"] if (sr_damo.SCRIPTS / "reproject_dem.py").is_file() else []
    assert sr_damo.main(["--config", str(config), "build"]) == 1
    assert not (dataset / "submodels/sub1").exists()
    work = next(p for p in (dataset / "sr/work/damo").iterdir() if p.is_dir() and len(p.name) == 64)
    (work / "build-interrupted").mkdir()
    assert sr_damo.main(["--config", str(config), "build"]) == 0
    assert not work.exists()
    assert commands == [
        "-m", "-m", *reprojection_script, "fill_storage_levels.py", "resample_crosssections.py",
        "set_pipe_inverts.py", "create_boundary_conditions.py", "collapse_short_branches.py",
        "fix_culvert_inverts.py", "set_pipe_inverts.py", "split_wob_submodels.py",
        "split_damo_t_junctions.py", "create_boundary_conditions.py", "collapse_short_branches.py",
        "extend_bc_stubs.py", "setup_boundary_conditions.py",
    ]
    sub = dataset / "submodels/sub1"
    assert gpd.read_file(sub / "template.gpkg", layer="hydroobject").code.tolist() == ["R_overlap"]
    assert not (dataset / "submodels/sub2").exists()
    assert (dataset / "submodels/manifest.json").is_file()
    assert (dataset / "output/rasters/dem.tif").is_file()
    assert sr_damo.main(["--config", str(config), "verify"]) == 0
    before = (sub / "template.gpkg").stat().st_mtime_ns
    assert sr_damo.main(["--config", str(config), "build"]) == 0
    assert attempt == 2
    assert (sub / "template.gpkg").stat().st_mtime_ns == before
    (dataset / "output/empty.csv").write_text("damaged\n", encoding="utf-8")
    assert sr_damo.main(["--config", str(config), "verify"]) == 1
    assert sr_damo.main(["--config", str(config), "build"]) == 0
    assert attempt == 2
    assert (dataset / "output/empty.csv").read_text() == "name\n"
    before = (sub / "template.gpkg").stat().st_mtime_ns
    (dataset / "rules.yaml").write_text((dataset / "rules.yaml").read_text() + "\n# changed\n")
    assert sr_damo.main(["--config", str(config), "verify"]) == 1
    omit_output = True
    assert sr_damo.main(["--config", str(config), "build"]) == 1
    assert (sub / "template.gpkg").stat().st_mtime_ns == before


def test_failed_promotion_restores_previous_products(dataset, tmp_path, monkeypatch):
    cached, transaction = tmp_path / "cached", tmp_path / "publish"
    for root, marker in ((dataset, "old"), (cached, "new")):
        for name in ("output/result", "submodels/sub1/result", "submodels/manifest.json"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(marker)

    replace = sr_damo.os.replace

    def fail_before_sub1(src, dst):
        if src == transaction / "new/submodels/sub1":
            raise PermissionError("mock promotion failure")
        replace(src, dst)

    with monkeypatch.context() as mock:
        mock.setattr(sr_damo.os, "replace", fail_before_sub1)
        with pytest.raises(PermissionError, match="mock promotion failure"):
            sr_damo._publish(dataset, cached, transaction)
    assert (dataset / "output/result").read_text() == "old"
    assert (dataset / "submodels/sub1/result").read_text() == "old"
    assert (dataset / "submodels/manifest.json").read_text() == "old"
    sr_damo._finish_publish(dataset, transaction)
    assert (dataset / "output/result").read_text() == "new"
    assert (dataset / "submodels/sub1/result").read_text() == "new"
    assert (dataset / "submodels/manifest.json").read_text() == "new"


def test_check_sub1_reports_both_boundary_types_and_rejects_missing_profile(tmp_path):
    gpkg = tmp_path / "template.gpkg"
    line = LineString([(0, 0), (10, 10)])
    gpd.GeoDataFrame({"code": ["R_1"]}, geometry=[line], crs=32140).to_file(gpkg, layer="hydroobject")
    gpd.GeoDataFrame({
        "code": ["DU_1"], "hoogtebinnenonderkantbov": [10.0], "hoogtebinnenonderkantbene": [9.5],
    }, geometry=[line], crs=32140).to_file(gpkg, layer="duikersifonhevel")
    gpd.GeoDataFrame({
        "code": ["BC_1", "BC_2"],
        "typerandvoorwaarde": ["debiet vaste waarde", "waterstand vaste waarde"],
        "debiet": [1.25, None], "waterstand": [None, 0.1],
    }, geometry=[Point(0, 0), Point(10, 10)], crs=32140).to_file(gpkg, layer="hydrologischerandvoorwaarde")
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs=32140).to_file(tmp_path / "region.shp")
    (tmp_path / "source.yaml").write_text(yaml.safe_dump({
        layer: {"source": "template.gpkg", "layer": layer}
        for layer in ("hydroobject", "duikersifonhevel", "hydrologischerandvoorwaarde")
    }))
    xsec = tmp_path / "crosssection"
    xsec.mkdir()
    for name in ("circle", "rectangle", "yz", "zw"):
        (xsec / f"{name}_definition.csv").write_text("name\n")
    (xsec / "trapezium_definition.csv").write_text("name,bottomlevel\nsection,9.5\n")
    locations = xsec / "crosssection_location.csv"
    locations.write_text("branchid,definition,shift\nR_1,section,0\n")
    boundaries = sr_damo.check_sub1(tmp_path)["boundaries"]
    assert boundaries["discharges_m3_s"] == {"BC_1": 1.25}
    assert boundaries["levels_m"] == {"BC_2": 0.1}
    locations.write_text("branchid,definition,shift\nR_1,missing,0\n")
    with pytest.raises(StageError, match="cross-section"):
        sr_damo.check_sub1(tmp_path)
