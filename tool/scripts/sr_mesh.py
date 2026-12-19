"""Coarse/fine mesh pair for the sub1 SR dataset: ``sr_mesh build --mesh coarse|fine`` and ``sr_mesh verify``."""
import functools
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pyogrio
import shapely

from tool.scripts import sr_common as sc

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "houston" / "build_triangular_mesh.py"
MESHES = ("coarse", "fine")
DATA_FILES = ("OSM_Roads.gpkg", "Stormdrain.gpkg", "FloodManagement.gpkg")
RATIO_RANGE = (3.4, 4.6)
MAX_COS = 0.5
CRS = 32140
NC_FILL_INT = -2147483647
MAX_HOLE_FRAC = 1e-3
MAX_HOLE_PIECE_M2 = 1000.0
MAX_PAIR_DIFF_FRAC = 2e-3
COARSE_OPTIONS = {"free_roads": "--free-roads", "scale_geometry": "--scale-geometry"}
PACKAGES = ("numpy", "shapely", "geopandas", "meshkernel", "triangle")


@functools.lru_cache(maxsize=1)
def _generator():
    spec = importlib.util.spec_from_file_location("build_triangular_mesh", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def _read_net(net):
    with netCDF4.Dataset(net) as ds:
        ds.set_auto_mask(False)
        out = {"x": np.asarray(ds["mesh2d_node_x"][:], np.float64), "y": np.asarray(ds["mesh2d_node_y"][:], np.float64)}
        for key, var in (("faces", "mesh2d_face_nodes"), ("edges", "mesh2d_edge_nodes")):
            v = ds[var]
            out[key] = (np.asarray(v[:], np.int64), int(getattr(v, "start_index", 0)), int(getattr(v, "_FillValue", NC_FILL_INT)))
    return out


def _face_table(raw, start, fill_value, n_nodes):
    """Padded 0-based node table and a per-face validity mask (contiguous nodes, in range, distinct, >= 3)."""
    fill = raw == fill_value
    idx = np.where(fill, -1, raw - start)
    k = idx.shape[1]
    count = (~fill).sum(1)
    contiguous = (~fill == (np.arange(k)[None, :] < count[:, None])).all(1)
    in_range = (fill | ((idx >= 0) & (idx < n_nodes))).all(1)
    distinct = (np.diff(np.sort(np.where(fill, -1 - np.arange(k)[None, :], idx), axis=1), axis=1) != 0).all(1)
    return idx, (count >= 3) & contiguous & in_range & distinct


def _edge_keys(C, n_nodes):
    _, nxt = _generator()._ring(C)
    ok = C >= 0
    a, b = C[ok], np.take_along_axis(C, nxt, 1)[ok]
    return np.minimum(a, b) * n_nodes + np.maximum(a, b)


def _cells(x, y, C):
    out = []
    for k in np.unique((C >= 0).sum(1)):
        rows = C[(C >= 0).sum(1) == k][:, :k]
        out.append(shapely.polygons(np.stack([x[rows], y[rows]], axis=-1)))
    return np.concatenate(out) if out else np.empty(0, dtype=object)


def _pieces_max(geom):
    return max((float(g.area) for g in shapely.get_parts(geom)), default=0.0)


def _coverage(union, mask):
    area = float(mask.area)
    if not area:
        return {"land_area_m2": 0.0, "coverage_ratio": None, "uncovered_m2": None, "outside_m2": None,
                "max_uncovered_piece_m2": None, "max_outside_piece_m2": None}
    unc, out = mask.difference(union), union.difference(mask)
    return {"land_area_m2": area, "coverage_ratio": 1.0 - float(unc.area) / area,
            "uncovered_m2": float(unc.area), "outside_m2": float(out.area),
            "max_uncovered_piece_m2": _pieces_max(unc), "max_outside_piece_m2": _pieces_max(out)}


def faces_land(faces):
    """Union of the non-channel partition faces of a mesh_boundaries.gpkg (the mesh's own land mask)."""
    f = gpd.read_file(faces, layer="faces")
    return shapely.union_all(f.geometry.values[(f.cls != "channel").values])


def mesh_union(net):
    """Union of all valid cells of a mesh2d net."""
    d = _read_net(net)
    idx, valid = _face_table(*d["faces"], d["x"].size)
    return shapely.union_all(_cells(d["x"], d["y"], idx[valid]))


def mesh_stats(net, faces, mask=None, union=None):
    """Connectivity, size, orthogonality and coverage of a UGRID mesh2d net.

    Coverage is measured against mask (default: the land faces of the faces layer); union is the cell union if known.
    """
    btm = _generator()
    d = _read_net(net)
    x, y = d["x"], d["y"]
    n_nodes = x.size
    idx, valid = _face_table(*d["faces"], n_nodes)
    C = idx[valid]
    keys, counts = np.unique(_edge_keys(C, n_nodes), return_counts=True)
    raw_e, start_e, _ = d["edges"]
    e = raw_e - start_e
    e_ok = ((e >= 0) & (e < n_nodes)).all(1)
    e_keys = np.minimum(e[:, 0], e[:, 1]) * n_nodes + np.maximum(e[:, 0], e[:, 1])
    nn = (C >= 0).sum(1)
    stats = {"faces": int(len(idx)), "nodes": int(n_nodes), "edges": int(len(raw_e)),
             "triangles": int((nn == 3).sum()), "quads": int((nn == 4).sum()), "other_faces": int((nn > 4).sum()),
             "invalid_faces": int((~valid).sum()), "non_manifold_edges": int((counts > 2).sum()),
             "edges_without_face": int((~e_ok | ~np.isin(e_keys, keys)).sum())}
    clean = stats["invalid_faces"] == 0 and stats["non_manifold_edges"] == 0 and len(C) > 0
    cos = dl = None
    if clean:
        cos, dl, area, _, _ = btm.orthogonality(x, y, C)
    elif len(C):
        area = btm.cell_centres(x, y, C)[2]
    else:
        area = np.empty(0)
    stats["inverted_cells"] = int((area <= 0).sum())
    p5, p50, p95 = np.percentile(np.sqrt(np.abs(area)), [5, 50, 95]) if len(area) else (np.nan,) * 3
    ok = np.isfinite(cos) if cos is not None else np.zeros(0, bool)
    stats.update(size_p5=_num(p5), size_p50=_num(p50), size_p95=_num(p95), mesh_area_m2=float(np.abs(area).sum()),
                 max_abs_cos=_num(cos[ok].max()) if ok.any() else None,
                 links_over_cos=int((cos[ok] > MAX_COS).sum()) if ok.any() else None,
                 link_len_min=_num(np.nanmin(dl)) if ok.any() else None,
                 link_len_p50=_num(np.nanmedian(dl)) if ok.any() else None)
    if union is None:
        union = shapely.union_all(_cells(x, y, C))
    stats["mask"] = "faces_layer" if mask is None else "reference"
    stats.update(_coverage(union, faces_land(faces) if mask is None else mask))
    land = stats["land_area_m2"]
    stats["uncovered_frac"] = stats["uncovered_m2"] / land if land else None
    stats["outside_frac"] = stats["outside_m2"] / land if land else None
    return stats


def mesh_gates(s):
    cos = s["max_abs_cos"]
    holes = [s["uncovered_frac"], s["outside_frac"]]
    pieces = [s["max_uncovered_piece_m2"], s["max_outside_piece_m2"]]
    return {
        "valid_connectivity": bool(s["faces"] > 0 and s["invalid_faces"] == 0),
        "no_inverted_cells": bool(s["inverted_cells"] == 0),
        "no_non_manifold_edges": bool(s["non_manifold_edges"] == 0),
        "no_edges_without_face": bool(s["edges_without_face"] == 0),
        "orthogonality": bool(cos is not None and cos <= MAX_COS),
        "land_coverage": bool(None not in holes and max(holes) <= MAX_HOLE_FRAC and max(pieces) <= MAX_HOLE_PIECE_M2),
    }


def compare_pair(fine, coarse, symdiff_frac=None):
    """Size ratio and land agreement of the pair, with the gate result of each mesh and the pair.

    symdiff_frac is the area of the symmetric difference of the two land unions over the mask; when it is
    not given the bound from the two meshes' differences to the common mask is used.
    """
    ratio = coarse["size_p50"] / fine["size_p50"] if fine["size_p50"] and coarse["size_p50"] else None
    faces = fine["faces"] / coarse["faces"] if coarse["faces"] else None
    if symdiff_frac is None:
        parts = [s[k] for s in (fine, coarse) for k in ("uncovered_frac", "outside_frac")]
        symdiff_frac = None if None in parts else sum(parts)
    gates = {f"{m}.{k}": v for m, s in (("fine", fine), ("coarse", coarse)) for k, v in mesh_gates(s).items()}
    gates["size_ratio"] = bool(ratio is not None and RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1])
    gates["land_mask"] = bool(symdiff_frac is not None and symdiff_frac <= MAX_PAIR_DIFF_FRAC)
    return {"size_ratio": _num(ratio), "face_ratio": _num(faces), "land_symdiff_frac": _num(symdiff_frac), "gates": gates}


def _scale(cfg, mesh):
    scale = 1.0 if mesh == "fine" else float(cfg.get("scale", 4))
    if not scale > 0:
        raise sc.ConfigError(f"config 'scale' must be > 0, got {cfg.get('scale')!r}")
    return scale


def mesh_options(cfg, mesh):
    """Generator options of a mesh from config ``mesh.coarse``; the fine mesh never gets any."""
    section = cfg.get("mesh", {})
    if not isinstance(section, dict) or not set(section) <= {"coarse"}:
        raise sc.ConfigError("config 'mesh' may only hold 'coarse'")
    coarse = section.get("coarse", {})
    if not isinstance(coarse, dict) or not set(coarse) <= set(COARSE_OPTIONS):
        raise sc.ConfigError(f"config 'mesh.coarse' must be a mapping of {', '.join(COARSE_OPTIONS)}")
    bad = [k for k, v in coarse.items() if not isinstance(v, bool)]
    if bad:
        raise sc.ConfigError(f"config 'mesh.coarse.{bad[0]}' must be true or false")
    return {k: bool(coarse.get(k, False)) and mesh == "coarse" for k in COARSE_OPTIONS}


def _roi(cfg):
    layer = str(cfg.get("roi_layer", ""))
    if ":" not in layer:
        raise sc.ConfigError(f"config 'roi_layer' must be <gpkg>:<layer>, got {layer!r}")
    path = sc.safe_join(sc.need(cfg, "dataset"), layer.rsplit(":", 1)[0])
    if not path.is_file():
        raise sc.ConfigError(f"roi_layer file is missing: {path}")
    return layer, path


def stage_key(cfg, mesh):
    layer, roi_path = _roi(cfg)
    data = [sc.safe_join(cfg["dataset"], n) for n in DATA_FILES]
    missing = [p for p in data if not p.is_file()]
    if missing:
        raise sc.ConfigError(f"missing mesh inputs: {', '.join(p.name for p in missing)}")
    params = {"mesh": mesh, "size_scale": _scale(cfg, mesh), "roi_layer": layer, "options": mesh_options(cfg, mesh)}
    return sc.fingerprint([GENERATOR, roi_path, *data], params)


def run_generator(args):
    return subprocess.run([sys.executable, "-u", str(GENERATOR), *args]).returncode


def _qa(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise sc.StageError(f"unreadable mesh QA {path}: {exc}") from exc


def _root(cfg, mesh):
    return cfg["sr_root"] / "mesh" / mesh


def cmd_build(cfg, args):
    mesh, scale, key = args.mesh, _scale(cfg, args.mesh), stage_key(cfg, args.mesh)
    layer, _ = _roi(cfg)
    options = mesh_options(cfg, mesh)

    def build(stage):
        rc = run_generator(["--data", str(cfg["dataset"]), "--roi", layer, "--out-dir", str(stage),
                            "--size-scale", format(scale, "g"), "--qa-json", str(stage / "qa.json"),
                            *[flag for key_, flag in COARSE_OPTIONS.items() if options[key_]]])
        if rc:
            raise sc.StageError(f"mesh generator exited with {rc}")
        qa = _qa(stage / "qa.json")
        return {"outputs_present": all((stage / n).is_file() for n in ("mesh2d_net.nc", "mesh_boundaries.gpkg", "qa.json")),
                "qa_scale": qa.get("size_scale") == scale,
                "qa_options": all(qa.get(k, False) is v for k, v in options.items()),
                "faces_written": qa.get("counts", {}).get("faces", 0) > 0}

    built = sc.run_stage(_root(cfg, mesh), key, build, packages=PACKAGES)
    print(f"{mesh} mesh {'built' if built else 'already valid'}: {_root(cfg, mesh)}")


def _channels(gpkg):
    if "channels" not in {row[0] for row in pyogrio.list_layers(gpkg)}:
        return shapely.Polygon()
    return shapely.make_valid(gpd.read_file(gpkg, layer="channels").to_crs(CRS).union_all())


def reference_mask(cfg, channels):
    """The ROI polygon minus the intended channel polygons: the land both meshes must cover."""
    layer, path = _roi(cfg)
    try:
        roi = shapely.make_valid(gpd.read_file(path, layer=layer.rsplit(":", 1)[1]).to_crs(CRS).union_all())
    except Exception as exc:
        raise sc.StageError(f"cannot read the ROI {layer}: {exc}") from exc
    mask = roi.difference(channels)
    if not mask.area:
        raise sc.StageError(f"ROI {layer} minus the channels has no area")
    return mask


def cmd_verify(cfg, args):
    roots, gates = {m: _root(cfg, m) for m in MESHES}, {}
    for m, root in roots.items():
        if not sc.valid_stage(root, stage_key(cfg, m)):
            raise sc.StageError(f"{m} mesh is missing, stale or altered: run sr_mesh build --mesh {m}")
    net = lambda m: roots[m] / "mesh2d_net.nc"
    gpkg = lambda m: roots[m] / "mesh_boundaries.gpkg"
    channels = {m: _channels(gpkg(m)) for m in MESHES}
    mask = reference_mask(cfg, channels["fine"])
    gates["channels_match"] = bool(channels["fine"].symmetric_difference(channels["coarse"]).area <= MAX_HOLE_FRAC * mask.area)
    unions = {m: mesh_union(net(m)) for m in MESHES}
    stats = {m: mesh_stats(net(m), gpkg(m), mask=mask, union=unions[m]) for m in MESHES}
    for m in MESHES:
        qa = _qa(roots[m] / "qa.json")
        gates[f"{m}.qa"] = bool(qa.get("size_scale") == _scale(cfg, m) and qa.get("counts", {}).get("faces") == stats[m]["faces"]
                                and all(qa.get(k, False) is v for k, v in mesh_options(cfg, m).items()))
    symdiff = float(unions["fine"].symmetric_difference(unions["coarse"]).area) / mask.area
    pair = compare_pair(stats["fine"], stats["coarse"], symdiff)
    gates.update(pair.pop("gates"))
    report = {"coarse": stats["coarse"], "fine": stats["fine"], "pair": pair, "gates": gates}
    sc.atomic_json(cfg["sr_root"] / "checks" / "mesh_pair.json", report)
    failed = [k for k, v in gates.items() if v is not True]
    print(json.dumps({"pair": pair, "failed": failed}, indent=2))
    if failed:
        raise sc.StageError(f"gate 3 failed: {', '.join(failed)}")


def main(argv=None):
    mesh_arg = lambda p: p.add_argument("--mesh", choices=MESHES, required=True)
    return sc.cli(__doc__, {"build": (cmd_build, mesh_arg), "verify": (cmd_verify, None)}, argv)


if __name__ == "__main__":
    sys.exit(main())
