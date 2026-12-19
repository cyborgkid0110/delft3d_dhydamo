"""Build and verify the White Oak Bayou DAMO inputs for sub1."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import rasterio
import yaml
from rasterio.warp import Resampling, calculate_default_transform, reproject

from .sr_common import (
    SUCCESS, StageError, atomic_json, cli, file_sha256, fingerprint, need, run_stage, safe_join, stage_lock,
    tool_versions, valid_stage,
)

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
DEM_GLOB = "USGS_1M_15_x2[4-7]y33[0-2]_*.tif"
RAW_DEM = Path("rasters/dem.tif")
PROJECTED_DEM = Path("rasters/dem_32140.tif")
CRS = 32140
ELEVATION_RANGE_M = (-150, 250)
SKIP_STATUS = {"context", "topology", "drop", "excluded"}
PACKAGES = ("geopandas", "numpy", "pandas", "pyogrio", "pyproj", "PyYAML", "rasterio", "shapely")
INPUTS = (
    "FloodManagement.gpkg", "LandbaseAndRoads.gpkg", "Stormdrain.gpkg", "Topography.gpkg",
    "WastewaterUtilities.gpkg", "WaterUtilities_noSysValve.gpkg", "OSM_Roads.gpkg",
    "mesh_boundaries.gpkg", "wob_regions.gpkg",
    "region.cpg", "region.dbf", "region.prj", "region.shp", "region.shx",
)
PRODUCTS = ("output", "submodels/sub1", "submodels/manifest.json")
BASE_STEPS = (
    ("tool/scripts/fill_storage_levels.py", "{out}", "--overwrite"),
    ("tool/scripts/resample_crosssections.py", "{out}", "--overwrite"),
    ("tool/scripts/set_pipe_inverts.py", "{out}", "--overwrite"),
    ("houston/create_boundary_conditions.py", "{out}/template.gpkg", "--side", "both", "--prefix", "R"),
    ("tool/scripts/collapse_short_branches.py", "{out}", "--overwrite"),
    ("tool/scripts/fix_culvert_inverts.py", "{out}", "--dem", "{dem}", "--overwrite"),
    ("tool/scripts/set_pipe_inverts.py", "{out}", "--overwrite"),
    ("tool/scripts/split_wob_submodels.py", "--data", "{stage}"),
)
SUB1_STEPS = (
    ("tool/scripts/split_damo_t_junctions.py", "{sub}", "--source", "{stage}/Stormdrain.gpkg", "--overwrite"),
    ("houston/create_boundary_conditions.py", "{sub}/template.gpkg", "--side", "both", "--prefix", "R"),
    ("tool/scripts/collapse_short_branches.py", "{sub}", "--overwrite"),
    ("tool/scripts/extend_bc_stubs.py", "{sub}", "--overwrite"),
    ("houston/setup_boundary_conditions.py", "{sub}/template.gpkg", "--direction", "topo",
     "--master", "{out}", "--waterlevel", "0.1", "--depth-fraction", "0.1", "--velocity", "1.0"),
)


def _tiles(dem_dir):
    tiles = sorted(p for p in dem_dir.glob(DEM_GLOB) if p.is_file())
    counts = Counter(p.name.split("_")[3] for p in tiles)
    invalid = [f"x{x}y{y} ({counts[f'x{x}y{y}']} matches)"
               for x in range(24, 28) for y in range(330, 333) if counts[f"x{x}y{y}"] != 1]
    if invalid:
        raise StageError(f"expected one DEM per tile in {dem_dir}: {', '.join(invalid)}")
    return tiles


def _read_yaml(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise StageError(f"expected a YAML mapping in {path}")
    return data


def render_rules(source: Path, dem_dir: Path, target: Path) -> Path:
    """Render rules alongside a link to the configured DEM inputs."""
    _tiles(dem_dir)
    rules = _read_yaml(source)
    settings = rules.setdefault("settings", {})
    settings.update(source_root=".", region="region.shp", target_root="output")
    sources = [entry for rule in rules["rules"] if rule["id"] == "dem"
               for entry in rule.get("sources", [rule.get("source")]) if entry and "glob" in entry]
    if len(sources) != 1:
        raise StageError(f"expected one DEM source glob in {source}")
    sources[0]["glob"] = f"dem1m/{DEM_GLOB}"
    target.parent.mkdir(parents=True, exist_ok=True)
    link = target.parent / "dem1m"
    if not link.is_symlink() or link.resolve() != dem_dir.resolve():
        link.symlink_to(dem_dir.resolve(), target_is_directory=True)
    with target.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(rules, stream, sort_keys=False, allow_unicode=True)
    return target


def _rule_outputs(rules):
    default = rules.get("settings", {}).get("default_status", "active")
    for rule in rules["rules"]:
        status = rule.get("status", default)
        if status not in SKIP_STATUS and rule.get("emits"):
            for emit in rule["emits"]:
                target = emit["target"]
                yield f"{rule['id']}:{target.get('layer') or target['path']}", "active", target
        else:
            yield rule["id"], status, rule.get("target") or {}


def verify_rules(results: list, rules: dict) -> None:
    """Require one adapter result per declared rule or emit."""
    by_id = {}
    for item in results:
        fields = item if isinstance(item, Mapping) else vars(item)
        rule_id = fields["id"]
        if rule_id in by_id:
            raise StageError(f"duplicate adapter result for {rule_id}")
        by_id[rule_id] = fields
    for rule_id, status, _ in _rule_outputs(rules):
        result = by_id.pop(rule_id, {})
        if result.get("status") != status or result.get("skipped") is not (status in SKIP_STATUS):
            raise StageError(f"missing or incorrect adapter result for {rule_id} ({status})")
    if by_id:
        raise StageError(f"unexpected adapter results: {', '.join(by_id)}")


def _file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise StageError(f"missing or empty file: {path}")
    return path


def _layer(path, layer=None):
    _file(path)
    label = f"{path}:{layer}" if layer else str(path)
    try:
        info = pyogrio.read_info(path, layer=layer)
    except (ValueError, pyogrio.errors.DataSourceError, pyogrio.errors.DataLayerError) as exc:
        raise StageError(f"cannot read {label}: {exc}") from exc
    if info["geometry_type"] and info["crs"] != f"EPSG:{CRS}":
        raise StageError(f"expected EPSG:{CRS} in {label}, got {info['crs']}")
    return info


def _raster_stats(path, epsg):
    with rasterio.open(_file(path)) as src:
        if src.crs is None or src.crs.to_epsg() != epsg or src.count != 1:
            raise StageError(f"expected a single EPSG:{epsg} band in {path}")
        low, high = np.inf, -np.inf
        for _, window in src.block_windows(1):
            values = src.read(1, window=window)[src.read_masks(1, window=window) != 0]
            if values.size:
                low = min(low, float(values.min()))
                high = max(high, float(values.max()))
                if (not np.isfinite(values).all()
                        or low < ELEVATION_RANGE_M[0] or high > ELEVATION_RANGE_M[1]):
                    raise StageError(f"invalid Houston DEM elevation in {path} at {window}")
        if not np.isfinite(low):
            raise StageError(f"no DEM elevations in {path}")
    return {"epsg": epsg, "min_m": low, "max_m": high}


def _validate_rule_files(output, rules):
    for rule_id, status, target in _rule_outputs(rules):
        if status in SKIP_STATUS:
            continue
        layer = target.get("layer")
        path = safe_join(output, target.get("path", "template.gpkg"))
        try:
            if layer or path.suffix.lower() == ".shp":
                _layer(path, layer)
            elif path.suffix.lower() == ".csv":
                pd.read_csv(_file(path), nrows=0)
            else:
                _file(path)
        except (StageError, ValueError) as exc:
            raise StageError(f"{rule_id}: {exc}") from exc


def _validate_sources(root, metadata, *, dataset=None):
    for name, entry in metadata.items():
        if name == "mesh2d_net":
            if dataset is not None:
                _file(dataset / "mesh2d_net.nc")
            continue
        if name == "raster_dem" and dataset is None:
            continue
        path = safe_join(root, entry["source"])
        if "layer" in entry or path.suffix.lower() == ".shp":
            _layer(path, entry.get("layer"))
        elif path.suffix.lower() == ".csv":
            pd.read_csv(_file(path), nrows=0)
        else:
            _file(path)


def check_sub1(path: Path) -> dict:
    """Validate the built hydraulic inputs and return final counts and boundary values."""
    _validate_sources(path, _read_yaml(path / "source.yaml"))
    _layer(path / "region.shp")
    gpkg = _file(path / "template.gpkg")
    branches = pyogrio.read_dataframe(gpkg, layer="hydroobject", columns=["code"], read_geometry=False)["code"]
    culverts = pyogrio.read_dataframe(gpkg, layer="duikersifonhevel", read_geometry=False)
    for codes in (branches, culverts["code"]):
        if codes.empty or codes.isna().any() or codes.eq("").any() or not codes.is_unique:
            raise StageError(f"missing or duplicate branch or culvert IDs in {gpkg}")

    xsec = path / "crosssection"
    locations = pd.read_csv(_file(xsec / "crosssection_location.csv"))
    definitions = set()
    for name in ("circle", "rectangle", "trapezium", "yz", "zw"):
        definitions.update(pd.read_csv(_file(xsec / f"{name}_definition.csv"))["name"].dropna())
    if (not locations["branchid"].is_unique or set(locations["branchid"]) != set(branches)
            or not set(locations["definition"]) <= definitions):
        raise StageError(f"cross-section locations or definitions do not match hydroobjects in {path}")
    bottoms = pd.read_csv(xsec / "trapezium_definition.csv")["bottomlevel"]
    elevations = np.concatenate((
        culverts[["hoogtebinnenonderkantbov", "hoogtebinnenonderkantbene"]].to_numpy(dtype=float).ravel(),
        locations["shift"].to_numpy(dtype=float), bottoms.to_numpy(dtype=float),
    ))
    if (not np.isfinite(elevations).all()
            or elevations.min() < ELEVATION_RANGE_M[0] or elevations.max() > ELEVATION_RANGE_M[1]):
        raise StageError(f"invalid hydraulic elevations in {path}")

    boundaries = pyogrio.read_dataframe(gpkg, layer="hydrologischerandvoorwaarde", read_geometry=False)
    types = boundaries["typerandvoorwaarde"]
    discharge = types.eq("debiet vaste waarde")
    level = types.eq("waterstand vaste waarde")
    flows = boundaries.loc[discharge, "debiet"]
    stages = boundaries.loc[level, "waterstand"]
    if (flows.empty or stages.empty or not (discharge | level).all()
            or boundaries["code"].isna().any() or not boundaries["code"].is_unique
            or not np.isfinite(flows).all() or (flows < 0).any() or not np.isfinite(stages).all()):
        raise StageError(f"missing or invalid topology-based boundaries in {gpkg}")
    return {
        "hydroobject": len(branches), "duikersifonhevel": len(culverts),
        "hydrologischerandvoorwaarde": len(boundaries), "crosssection_location": len(locations),
        "elevations_m": {"min": float(elevations.min()), "max": float(elevations.max())},
        "boundaries": {
            "discharge_count": len(flows), "discharge_total_m3_s": float(flows.sum()),
            "level_count": len(stages),
            "discharges_m3_s": dict(zip(boundaries.loc[discharge, "code"], flows.astype(float))),
            "levels_m": dict(zip(boundaries.loc[level, "code"], stages.astype(float))),
            "assumptions": ["upstream baseflow", "downstream free outlets", "closed cut pipes"],
        },
    }


def _run(script, *args):
    subprocess.run([sys.executable, "-u", str(script), *map(str, args)], cwd=REPO, check=True)


def _reproject_dem(dem):
    script = SCRIPTS / "reproject_dem.py"
    if script.is_file():
        _run(script, dem)
        return
    with rasterio.open(dem) as src:
        dst_crs = f"EPSG:{CRS}"
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds,
        )
        profile = dict(src.profile, crs=dst_crs, transform=transform, width=width, height=height)
        with rasterio.open(dem.with_name(PROJECTED_DEM.name), "w", **profile) as dst:
            reproject(rasterio.band(src, 1), rasterio.band(dst, 1), resampling=Resampling.bilinear)


def _adapter_results(adapter, rules_path):
    command = [sys.executable, "-m", "src", "run", str(rules_path)]
    result = subprocess.run(command, cwd=adapter, check=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    print(result.stdout, end="", flush=True)
    rows = re.findall(r"^(\S+)\s+(\S+)\s+(ok|skip)\s+rows=(\d+)\s+.*$", result.stdout, re.MULTILINE)
    return [{"id": name, "status": status, "skipped": flag == "skip", "rows": int(count)}
            for name, status, flag, count in rows]


def _prepare(cfg, key, settings, published):
    dataset, work = cfg["dataset"], safe_join(cfg["sr_root"], f"work/damo/{key}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="build-") as directory:
        stage = Path(directory)
        for name in INPUTS:
            (stage / name).symlink_to(dataset / name)
        output, sub1 = stage / "output", stage / "submodels/sub1"
        _layer(stage / "mesh_boundaries.gpkg", "faces")
        _layer(stage / "wob_regions.gpkg", "white_oak_sub1")
        rules_path = render_rules(dataset / "rules.yaml", cfg["dem_dir"], stage / "rules.prod.yaml")
        rules = _read_yaml(rules_path)
        for _, status, target in _rule_outputs(rules):
            if status not in SKIP_STATUS:
                safe_join(output, target.get("path", "template.gpkg"))
        verify_rules(_adapter_results(cfg["adapter_root"], rules_path), rules)
        _validate_rule_files(output, rules)
        metadata = dataset / "output/source.yaml"
        shutil.copy2(metadata, output / metadata.name)
        atomic_json(output / "build.json", settings)

        raw_stats = _raster_stats(output / RAW_DEM, 26915)
        dem = output / PROJECTED_DEM
        _reproject_dem(output / RAW_DEM)
        projected_stats = _raster_stats(dem, CRS)
        _validate_sources(output, _read_yaml(metadata), dataset=dataset)
        arguments = {"out": output, "stage": stage, "sub": sub1, "dem": dem}
        for script, *args in (*BASE_STEPS, *SUB1_STEPS):
            _run(REPO / script, *(arg.format(**arguments) for arg in args))

        summary = check_sub1(sub1)
        manifest = json.loads(_file(stage / PRODUCTS[-1]).read_text(encoding="utf-8"))
        manifest.update(dem="../output/rasters/dem.tif", fingerprint=key,
                        rasters={"original": raw_stats, "projected": projected_stats}, final_sub1=summary)
        if "sub1" not in manifest["submodels"]:
            raise StageError("split manifest is missing sub1")
        atomic_json(stage / PRODUCTS[-1], manifest)
        for directory in (output, sub1):
            for backup in directory.glob("_backup_*"):
                shutil.rmtree(backup)
        for name in PRODUCTS:
            dest = published / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / name, dest)
    work.rmdir()
    return {"adapter_targets": True, "metadata_and_rasters": True, "sub1": True}


def _key(cfg):
    dataset = cfg["dataset"]
    adapter, dem = need(cfg, "adapter_root"), need(cfg, "dem_dir")
    metadata = dataset / "output"
    settings = json.loads(_file(metadata / "build.json").read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise StageError(f"expected a JSON object in {metadata / 'build.json'}")
    if "engine_bin" in cfg:
        settings["dimr_path"] = str(need(cfg, "engine_bin") / "run_dimr.sh")
    scripts = {Path(__file__), *(REPO / step[0] for step in (*BASE_STEPS, *SUB1_STEPS))}
    reproject_script = SCRIPTS / "reproject_dem.py"
    if reproject_script.is_file():
        scripts.add(reproject_script)
    files = [dataset / name for name in (*INPUTS, "rules.yaml")] + [metadata / "source.yaml"]
    files += _tiles(dem) + sorted((adapter / "src").rglob("*.py")) + sorted(scripts)
    if not (adapter / "src/__main__.py").is_file() and not (adapter / "src/cli.py").is_file():
        raise StageError(f"HyDAMOAdapter entry point is missing in {adapter}")
    for path in files:
        if not path.is_file():
            raise StageError(f"missing DAMO input: {path}")
    return fingerprint(files, {"names": [path.name for path in files],
                               "settings": settings, "versions": tool_versions(*PACKAGES)}), settings


def _published(dataset, record):
    actual = set()
    for name in PRODUCTS:
        path = safe_join(dataset, name)
        files = path.rglob("*") if path.is_dir() else (path,)
        actual.update(p.relative_to(dataset).as_posix() for p in files if p.is_file())
    expected = record["outputs"]
    return actual == set(expected) and all(
        (path := safe_join(dataset, name)).stat().st_size == meta["bytes"]
        and file_sha256(path) == meta["sha256"]
        for name, meta in expected.items()
    )


def _finish_publish(dataset, transaction):
    moves = [(transaction / "new" / name, safe_join(dataset, name), transaction / "old" / name)
             for name in PRODUCTS]
    try:
        for new, dest, old in moves:
            if not new.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and not old.exists():
                old.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dest, old)
            os.replace(new, dest)
    except OSError:
        for new, dest, old in reversed(moves):
            if not new.exists() and dest.exists():
                os.replace(dest, new)
            if old.exists():
                os.replace(old, dest)
        raise
    (transaction / "ready.json").unlink()
    shutil.rmtree(transaction)


def _publish(dataset, cached, transaction):
    shutil.rmtree(transaction, ignore_errors=True)
    for name in PRODUCTS:
        source, new = cached / name, transaction / "new" / name
        new.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, new)
        else:
            shutil.copy2(source, new)
    atomic_json(transaction / "ready.json", {"ready": True})
    _finish_publish(dataset, transaction)


def _build_or_verify(cfg, *, build):
    dataset = cfg["dataset"]
    work = safe_join(dataset, "sr/work/damo")
    cached, transaction = work / "products", work / "publish"
    with stage_lock(work / ".damo.lock"):
        if (transaction / "ready.json").exists():
            if not build:
                raise StageError("DAMO publication was interrupted; rerun build")
            _finish_publish(dataset, transaction)
        key, settings = _key(cfg)
        if build:
            run_stage(cached, key, lambda staged: _prepare(cfg, key, settings, staged), packages=PACKAGES)
        elif not valid_stage(cached, key):
            raise StageError("DAMO results are missing, damaged, or stale; rerun build")
        record = json.loads((cached / SUCCESS).read_text(encoding="utf-8"))
        if not _published(dataset, record):
            if not build:
                raise StageError("published DAMO results are missing or damaged; rerun build")
            _publish(dataset, cached, transaction)
        summary = json.loads((dataset / PRODUCTS[-1]).read_text(encoding="utf-8"))
        report_path = safe_join(cfg["sr_root"], "checks/damo.json")
        report = {
            **record, "final_sub1": summary["final_sub1"], "rasters": summary["rasters"],
        }
        try:
            previous_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous_report = None
        if report != previous_report:
            atomic_json(report_path, report)
        print(json.dumps(summary["final_sub1"], sort_keys=True), flush=True)


def _command(cfg, args):
    try:
        _build_or_verify(cfg, build=args.command == "build")
    except subprocess.CalledProcessError as exc:
        if exc.output:
            print(exc.output, file=sys.stderr)
        raise StageError(str(exc)) from exc
    except (OSError, ValueError, KeyError, yaml.YAMLError, pyogrio.errors.DataLayerError,
            pyogrio.errors.DataSourceError) as exc:
        raise StageError(str(exc)) from exc


def main(argv=None):
    return cli(__doc__, {"build": (_command, None), "verify": (_command, None)}, argv)


if __name__ == "__main__":
    raise SystemExit(main())
