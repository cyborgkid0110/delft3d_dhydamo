"""Spatial Manning and infiltration fields for a D-Flow FM 2D mesh.

    python -m tool.scripts.landuse_fields --config <yaml> generate --mesh coarse|fine
    python -m tool.scripts.landuse_fields --config <yaml> attach --mesh coarse|fine --model <model-root>

A face takes the class of its containing parcel (lowest id on overlap), else the OSM road buffer, else open.
"""
import copy
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import shapely
import yaml

from tool.scripts import sr_common as sc

MESHES = ("coarse", "fine")
VERSION = 1
ORIGINS = ("parcel", "road", "open")
FIELD_FILES = ("manning.xyz", "infiltration.xyz")
MM_H_TO_MM_DAY = 24.0
ROAD_BUFFER_QUAD_SEGS = 16
FACE_TOL_M = 1e-6


class FieldsMismatch(sc.StageError):
    pass


# ---- parameter table -----------------------------------------------------


def _number(value, what, *, lo=None, hi=None, lo_open=False):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if ok and lo is not None:
        ok = value > lo if lo_open else value >= lo
    if ok and hi is not None:
        ok = value <= hi
    if not ok:
        raise sc.ConfigError(f"invalid {what}: {value!r}")
    return value


def validate_params(params):
    try:
        if not isinstance(params.get("calibrated"), bool):
            raise sc.ConfigError("'calibrated' must be true or false")
        classes = params["classes"]
        if not isinstance(classes, dict) or not {"road", "open"} <= set(classes):
            raise sc.ConfigError("'classes' must be a mapping that includes 'road' and 'open'")
        seen = {}
        for name, c in classes.items():
            _number(c["manning_n"], f"manning_n of {name}", lo=0, lo_open=True)
            _number(c["pervious_fraction"], f"pervious_fraction of {name}", lo=0, hi=1)
            groups = c["groups"]
            if not isinstance(groups, list) or not all(isinstance(g, str) and g.strip() for g in groups):
                raise sc.ConfigError(f"groups of {name} must be a list of names")
            for g in groups:
                if seen.setdefault(g, name) != name:
                    raise sc.ConfigError(f"group {g!r} is listed in both {seen[g]} and {name}")
        for highway, width in params["road_half_width_m"].items():
            _number(width, f"road half width of {highway}", lo=0, lo_open=True)
        inf = params["infiltration"]
        lo, hi = inf["bounds_mm_h"]
        _number(lo, "lower infiltration bound", lo=0, lo_open=True)
        _number(hi, "upper infiltration bound", lo=lo)
        _number(inf["pervious_rate_mm_h"], "pervious_rate_mm_h", lo=lo, hi=hi)
        for key in ("parcels", "roads"):
            src = params["sources"][key]
            if not all(isinstance(src[k], str) and src[k] for k in ("file", "layer")):
                raise sc.ConfigError(f"sources.{key} needs file and layer")
        if not isinstance(params["crs"], str):
            raise sc.ConfigError("'crs' must be a string")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise sc.ConfigError(f"invalid land-use parameter table: {exc!r}") from exc
    return params


def load_params(path, dataset):
    try:
        params = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise sc.ConfigError(f"cannot read land-use parameters {path}: {exc}") from exc
    if not isinstance(params, dict):
        raise sc.ConfigError(f"land-use parameters {path} must be a YAML mapping")
    validate_params(params)
    for key in ("parcels", "roads"):
        sc.safe_join(dataset, params["sources"][key]["file"])
    params["_root"] = str(dataset)
    return params


def public(params):
    return {k: copy.deepcopy(v) for k, v in params.items() if not k.startswith("_")}


# ---- classification ------------------------------------------------------


def read_faces(net):
    with netCDF4.Dataset(net) as nc:
        try:
            x, y = (np.ma.filled(np.ma.asarray(nc[v][:]), np.nan).astype(float) for v in ("mesh2d_face_x", "mesh2d_face_y"))
        except IndexError as exc:
            raise sc.StageError(f"{net} has no mesh2d_face_x/y") from exc
    xy = np.column_stack([x, y])
    if len(xy) == 0 or not np.isfinite(xy).all():
        raise sc.StageError(f"{net} has no faces or non-finite face coordinates")
    return xy


def read_face_areas(net, faces):
    """Polygon area (m2) of each face from mesh2d_face_nodes and the node coordinates (shoelace)."""
    with netCDF4.Dataset(net) as nc:
        try:
            nx, ny = (np.asarray(nc[v][:], float) for v in ("mesh2d_node_x", "mesh2d_node_y"))
            var = nc["mesh2d_face_nodes"]
            start = int(getattr(var, "start_index", 0))
            idx = np.ma.filled(np.ma.asarray(var[:]).astype("int64"), -1)
        except IndexError as exc:
            raise sc.StageError(f"{net} lacks mesh2d_node_x/y or mesh2d_face_nodes") from exc
    idx = np.where(idx >= 0, idx - start, -1)
    if idx.shape[0] != faces or (idx >= len(nx)).any():
        raise sc.StageError(f"{net}: mesh2d_face_nodes does not match the faces and nodes")
    first = idx[:, :1]
    if (first < 0).any():
        raise sc.StageError(f"{net}: face without nodes")
    idx = np.where(idx < 0, first, idx)
    x, y = nx[idx], ny[idx]
    x2, y2 = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    area = 0.5 * np.abs((x * y2 - x2 * y).sum(axis=1))
    if not np.isfinite(area).all():
        raise sc.StageError(f"{net}: non-finite face area")
    return area


def load_layers(params, xy):
    root, crs, src = Path(params["_root"]), params["crs"], params["sources"]
    lo, hi = xy.min(axis=0), xy.max(axis=0)

    def read(kind, columns):
        spec = src[kind]
        path = sc.safe_join(root, spec["file"])
        if not path.is_file():
            raise sc.ConfigError(f"missing {kind} source: {path}")
        gdf = gpd.read_file(path, layer=spec["layer"])
        missing = [spec[c] for c in columns if spec[c] not in gdf.columns]
        if missing:
            raise sc.ConfigError(f"{path.name}:{spec['layer']} lacks column(s) {missing}")
        if gdf.crs is None:
            raise sc.ConfigError(f"{path.name}:{spec['layer']} has no CRS")
        gdf = gdf.rename(columns={spec[c]: c for c in columns}).to_crs(crs)
        return gdf

    parcels = read("parcels", ("id", "label"))
    roads = read("roads", ("highway",))
    reach = max(params["road_half_width_m"].values(), default=0.0)
    parcels = parcels.cx[lo[0] : hi[0], lo[1] : hi[1]][["id", "label", "geometry"]]
    roads = roads.cx[lo[0] - reach : hi[0] + reach, lo[1] - reach : hi[1] + reach][["highway", "geometry"]]
    return parcels, roads


def _labelled(parcels):
    label = parcels["label"].astype(object).where(parcels["label"].notna(), None)
    text = label.map(lambda v: v.strip() if isinstance(v, str) else None)
    keep = text.notna() & (text != "") & parcels.geometry.notna() & ~parcels.geometry.is_empty
    return parcels[keep.to_numpy()], text[keep].to_numpy(str)


def classify(xy, parcels, roads, params):
    """Classes ('road', 'open', ...) and origins ('parcel'|'road'|'open') of each point of xy (n, 2)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    n = len(xy)
    names = list(params["classes"])
    group_class = {g: i for i, name in enumerate(names) for g in params["classes"][name]["groups"]}
    cls = np.full(n, names.index("open"), dtype=int)
    org = np.full(n, ORIGINS.index("open"), dtype=int)
    pts = shapely.points(xy)

    p, labels = _labelled(parcels)
    if len(p):
        ids = p["id"].astype(str).to_numpy()
        order = np.lexsort((labels, ids))
        rank = np.empty(len(p), dtype=int)
        rank[order] = np.arange(len(p))
        pi, ti = shapely.STRtree(p.geometry.to_numpy()).query(pts, predicate="intersects")
        best = np.full(n, len(p))
        np.minimum.at(best, pi, rank[ti])
        hit = best < len(p)
        winner = labels[order[best[hit]]]
        unknown = sorted(set(winner) - set(group_class))
        if unknown:
            raise sc.ConfigError(f"land-use group(s) without a class: {unknown}; add them to 'classes' in the parameter table")
        cls[hit] = [group_class[g] for g in winner]
        org[hit] = ORIGINS.index("parcel")

    free = np.flatnonzero(org == ORIGINS.index("open"))
    if len(free) and len(roads):
        base = roads["highway"].fillna("").astype(str).str.replace("_link", "", regex=False)
        width = base.map(params["road_half_width_m"])
        keep = (width.notna() & roads.geometry.notna() & ~roads.geometry.is_empty).to_numpy()
        if keep.any():
            zone = shapely.buffer(roads.geometry.to_numpy()[keep], width.to_numpy(float)[keep], quad_segs=ROAD_BUFFER_QUAD_SEGS)
            pi, _ = shapely.STRtree(zone).query(pts[free], predicate="intersects")
            on_road = free[np.unique(pi)]
            cls[on_road] = names.index("road")
            org[on_road] = ORIGINS.index("road")
    return np.array(names)[cls], np.array(ORIGINS)[org]


# ---- field files ---------------------------------------------------------


def _xyz(path, xy, values):
    rows = zip(xy[:, 0].tolist(), xy[:, 1].tolist(), values.tolist())
    Path(path).write_text("".join(f"{x!r} {y!r} {v!r}\n" for x, y, v in rows), encoding="utf-8", newline="\n")


def write_fields(net, params, dest):
    """Write manning.xyz, infiltration.xyz (mm/day) and coverage.json for the faces of net; return the coverage."""
    validate_params(params)
    xy = read_faces(net)
    parcels, roads = load_layers(params, xy)
    classes, origins = classify(xy, parcels, roads, params)
    table = params["classes"]
    rate = params["infiltration"]["pervious_rate_mm_h"]
    manning = np.array([table[c]["manning_n"] for c in classes], float)
    capacity = np.array([rate * table[c]["pervious_fraction"] * MM_H_TO_MM_DAY for c in classes], float)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _xyz(dest / "manning.xyz", xy, manning)
    _xyz(dest / "infiltration.xyz", xy, capacity)
    n = len(xy)
    area = read_face_areas(net, n)
    counts = {o: int((origins == o).sum()) for o in ORIGINS}
    area_origins = {o: float(area[origins == o].sum()) for o in ORIGINS}
    total = float(area.sum())
    summary = {
        "version": VERSION,
        "faces": n,
        "classes": {name: int((classes == name).sum()) for name in table},
        "origins": counts,
        "fractions": {o: counts[o] / n for o in ORIGINS},
        "area_m2": {
            "total": total,
            "classes": {name: float(area[classes == name].sum()) for name in table},
            "origins": area_origins,
        },
        "area_fractions": {o: area_origins[o] / total for o in ORIGINS},
        "landuse_calibrated": params["calibrated"],
        "units": {"manning.xyz": "Manning n", "infiltration.xyz": "mm/day (pervious rate mm/h x fraction x 24)"},
        "params": public(params),
    }
    sc.atomic_json(dest / "coverage.json", summary)
    return summary


# ---- model editing -------------------------------------------------------

_KEYLINE = re.compile(r"^(\s*)([A-Za-z0-9_]+)(\s*=\s*)([^#]*?)(\s*)(#.*)?$")
_SECTION = re.compile(r"^\s*\[([^\]]*)\]")


def _eol(text):
    return "\r\n" if "\r\n" in text else "\n"


def _set_key(text, section, key, value):
    eol = _eol(text)
    lines = text.splitlines()
    heads = [(i, m.group(1).strip().lower()) for i, line in enumerate(lines) if (m := _SECTION.match(line))]
    span = next(((i, heads[k + 1][0] if k + 1 < len(heads) else len(lines)) for k, (i, name) in enumerate(heads) if name == section), None)
    if span is None:
        body = lines + ([""] if lines and lines[-1].strip() else []) + [f"[{section}]", f"{key} = {value}"]
        return eol.join(body) + eol
    start, end = span
    found = [i for i in range(start + 1, end) if (m := _KEYLINE.match(lines[i])) and m.group(2).lower() == key.lower()]
    if not found:
        last = max((i for i in range(start, end) if lines[i].strip()), default=start)
        lines.insert(last + 1, f"{key} = {value}")
    else:
        m = _KEYLINE.match(lines[found[0]])
        lines[found[0]] = f"{m.group(1)}{m.group(2)}{m.group(3)}{value}" + (f"{m.group(5)}{m.group(6)}" if m.group(6) else "")
        for i in reversed(found[1:]):
            del lines[i]
    return eol.join(lines) + eol


def _param_block(quantity, datafile, eol):
    rows = [
        "[Parameter]",
        f"quantity            = {quantity}",
        f"dataFile            = {datafile}",
        "dataFileType        = sample",
        "interpolationMethod = triangulation",
        "operand             = O",
        "extrapolationMethod = 0",
        "locationType        = 2d",
    ]
    return eol.join(rows)


def _block_value(part, key):
    m = re.search(rf"(?im)^\s*{key}\s*=\s*([^#\r\n]*)", part)
    return m.group(1).strip().lower() if m else None


def _is_2d_sample(part):
    location = _block_value(part, "locationType")
    return location == "2d" or (location is None and _block_value(part, "dataFileType") == "sample")


def _set_parameter_block(text, quantity, datafile):
    eol = _eol(text)
    block = _param_block(quantity, datafile, eol)
    pattern = re.compile(rf"(?im)^\s*quantity\s*=\s*{re.escape(quantity)}\s*(#.*)?$")
    parts = re.split(r"(?m)^(?=[ \t]*\[)", text)
    out, done = [], False
    for part in parts:
        if part.lstrip().lower().startswith("[parameter]") and pattern.search(part) and _is_2d_sample(part):
            if not done:
                out.append(block + part[len(part.rstrip()) :])
                done = True
            continue
        out.append(part)
    if done:
        return "".join(out)
    return text.rstrip() + eol + eol + block + eol


def _read_text(path):
    return Path(path).read_bytes().decode("utf-8")


def _publish(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _sample_xy(path):
    return np.loadtxt(path, usecols=(0, 1), ndmin=2)


def _sorted(xy):
    return xy[np.lexsort((xy[:, 1], xy[:, 0]))]


def attach_fields(fm_dir, fields):
    """Add the friction and infiltration parameter blocks and MDU keys; idempotent, FieldsMismatch if faces differ."""
    fm_dir, fields = Path(fm_dir), Path(fields)
    for f in (fm_dir / "fieldFile.ini", fm_dir / "DFM.mdu", fm_dir / "DFM_net.nc", *(fields / n for n in FIELD_FILES)):
        if not f.is_file():
            raise sc.StageError(f"missing file: {f}")
    model = _sorted(read_faces(fm_dir / "DFM_net.nc"))
    for name in FIELD_FILES:
        sample = _sorted(_sample_xy(fields / name))
        if sample.shape != model.shape or not np.allclose(sample, model, rtol=0, atol=FACE_TOL_M):
            raise FieldsMismatch(f"{name} has {len(sample)} points that do not match the {len(model)} faces of {fm_dir / 'DFM_net.nc'}")
    ini = _read_text(fm_dir / "fieldFile.ini")
    ini = _set_parameter_block(ini, "frictioncoefficient", "manning.xyz")
    ini = _set_parameter_block(ini, "InfiltrationCapacity", "infiltration.xyz")
    mdu = _read_text(fm_dir / "DFM.mdu")
    for section, key, value in (
        ("physics", "UnifFrictType", "1"),
        ("grw", "GroundWater", "0"),
        ("grw", "InfiltrationModel", "2"),
        ("grw", "UnifInfiltrationCapacity", "0"),
    ):
        mdu = _set_key(mdu, section, key, value)
    for name in FIELD_FILES:
        _publish(fm_dir / name, (fields / name).read_bytes())
    _publish(fm_dir / "fieldFile.ini", ini.encode("utf-8"))
    _publish(fm_dir / "DFM.mdu", mdu.encode("utf-8"))


# ---- CLI -----------------------------------------------------------------


def _context(cfg, mesh):
    params = load_params(sc.need(cfg, "params"), cfg["dataset"])
    out = sc.safe_join(cfg["sr_root"], f"fields/{mesh}")
    return params, out


def _key(net, params):
    sources = [sc.safe_join(params["_root"], params["sources"][k]["file"]) for k in ("parcels", "roads")]
    return sc.fingerprint([net, *sources], {"version": VERSION, "params": public(params)})


def _net(cfg, mesh):
    net = sc.safe_join(cfg["sr_root"], f"mesh/{mesh}/mesh2d_net.nc")
    if not net.is_file():
        raise sc.ConfigError(f"missing mesh for {mesh}: {net}")
    return net


def _build(net, params):
    def build(stage):
        summary = write_fields(net, params, stage)
        rows = {n: sum(1 for _ in open(stage / n, encoding="utf-8")) for n in FIELD_FILES}
        return {
            "one_row_per_face": all(r == summary["faces"] for r in rows.values()),
            "origins_cover_faces": sum(summary["origins"].values()) == summary["faces"],
        }

    return build


def cmd_generate(cfg, args):
    params, out = _context(cfg, args.mesh)
    net = _net(cfg, args.mesh)
    built = sc.run_stage(out, _key(net, params), _build(net, params), packages=("numpy", "geopandas", "shapely", "netCDF4"))
    print(f"{args.mesh}: fields {'written to' if built else 'already valid in'} {out}")


def cmd_attach(cfg, args):
    params, out = _context(cfg, args.mesh)
    if not sc.valid_stage(out, _key(_net(cfg, args.mesh), params)):
        raise sc.StageError(f"no valid fields for {args.mesh} in {out}; run 'generate --mesh {args.mesh}' first")
    fm_dir = Path(args.model) / "dflowfm"
    try:
        attach_fields(fm_dir, out)
    except FieldsMismatch as exc:
        print(f"{exc}; regenerating from the model net")
        with tempfile.TemporaryDirectory() as tmp:
            write_fields(fm_dir / "DFM_net.nc", params, Path(tmp))
            attach_fields(fm_dir, Path(tmp))
    print(f"{args.mesh}: fields attached to {fm_dir}")


def main(argv=None):
    def mesh(p):
        p.add_argument("--mesh", required=True, choices=MESHES)

    def mesh_model(p):
        mesh(p)
        p.add_argument("--model", required=True, type=Path)

    return sc.cli("Spatial Manning and infiltration fields", {"generate": (cmd_generate, mesh), "attach": (cmd_attach, mesh_model)}, argv)


if __name__ == "__main__":
    sys.exit(main())
