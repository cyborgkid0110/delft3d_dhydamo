"""Private per-event run folders from an immutable template, the run clock and output validation."""
import fnmatch
import functools
import hashlib
import json
import os
import posixpath
import re
import shutil
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import yaml

from tool.scripts.sr_common import ConfigError, StageError, atomic_json, cli, file_sha256, safe_id, safe_join, stage_lock

DT_S = 900
CRS = "EPSG:32140"
MESHES = ("coarse", "fine")
OUTPUT = Path("dflowfm") / "output"
DEPTH, DOMAIN, GLOBALNR = "mesh2d_waterdepth", "mesh2d_flowelem_domain", "mesh2d_flowelem_globalnr"
CONTAINER_MODEL = "/model"
STALE_SLACK_NS = 2_000_000_000
SKIP_DIRS = {"output", "__pycache__"}
SKIP_FILES = ("*.cache", "*.dia", "*.log", "*.tmp", "*_rst.nc", "*_map.nc", "*_his.nc", "*_clm.nc", "DFM_interpreted_idomain_*", "rainfall.bc")
RANK_MDU = re.compile(r"DFM_(\d{4})\.mdu")
RANK_MAP = re.compile(r"DFM_(\d{4})_map\.nc")


def _utc(value, what):
    if isinstance(value, datetime):
        dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    elif isinstance(value, str) and (m := re.fullmatch(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})Z", value.strip())):
        dt = datetime.fromisoformat(f"{m[1]}T{m[2]}+00:00")
    else:
        raise StageError(f"{what} must be a UTC timestamp like 2026-03-08T18:00:00Z (got {value!r})")
    if dt.microsecond:
        raise StageError(f"{what} must be whole seconds (got {value!r})")
    return dt


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def clock(event, dt_s=DT_S):
    """Absolute MDU clock: seconds after the UTC midnight of the start day; TStop may exceed 86400."""
    start = _utc(event.get("start_utc"), "start_utc")
    dur = event.get("duration_s")
    if isinstance(dur, bool) or not isinstance(dur, (int, float)) or dur != int(dur) or dur <= 0:
        raise StageError(f"duration_s must be a positive integer (got {dur!r})")
    dur = int(dur)
    if dur % dt_s:
        raise StageError(f"duration_s {dur} is not a multiple of dt_s {dt_s}")
    end = start + timedelta(seconds=dur)
    if event.get("end_utc") is not None and _utc(event["end_utc"], "end_utc") != end:
        raise StageError(f"end_utc {event['end_utc']!r} != start_utc + duration_s ({_iso(end)})")
    t_start = start.hour * 3600 + start.minute * 60 + start.second
    t_stop = t_start + dur
    return {
        "ref_date": start.strftime("%Y%m%d"), "t_start": t_start, "t_stop": t_stop, "duration_s": dur, "dt_s": int(dt_s),
        "frames": dur // dt_s + 1, "start_utc": _iso(start), "end_utc": _iso(end),
        "map_interval": f"{int(dt_s)} {t_start} {t_stop}",
    }


_SECTION = re.compile(r"\s*\[\s*([^\]]*?)\s*\]")
_ASSIGN = re.compile(r"(\s*)([^\s=#;\[][^=#]*?)(\s*=\s*)([^#\r\n]*?)(\s*#[^\r\n]*)?(\r?\n)?")
CLOCK_KEYS = (("time", "refdate"), ("time", "tunit"), ("time", "tstart"), ("time", "tstop"),
              ("time", "startdatetime"), ("time", "stopdatetime"), ("output", "mapinterval"))


def _scan(lines):
    section = ""
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip()[0] in "#;":
            continue
        if m := _SECTION.match(line):
            section = m.group(1).lower()
        elif m := _ASSIGN.fullmatch(line):
            yield i, section, m.group(2).strip().lower(), m


def _read_lines(path):
    return Path(path).read_bytes().decode("utf-8").splitlines(keepends=True)


def _mdu_values(path, wanted):
    found = {}
    for _, sec, key, m in _scan(_read_lines(path)):
        if (sec, key) in wanted:
            found.setdefault((sec, key), []).append(m.group(4).strip())
    return found


def _edit_mdu(path, assign, clear):
    """Set (section, Key) values, inserting missing keys, and blank cleared keys; duplicate active keys fail."""
    lines = _read_lines(path)
    eol = "\r\n" if any(ln.endswith("\r\n") for ln in lines) else "\n"
    hits, sections = {}, {}
    for i, sec, key, m in _scan(lines):
        hits.setdefault((sec, key), []).append((i, m))
    for i, line in enumerate(lines):
        if (m := _SECTION.match(line)) and not line.lstrip().startswith(("#", ";")):
            sections.setdefault(m.group(1).lower(), []).append(i)
    wanted = {(s.lower(), k.lower()) for s, k in [*assign, *clear]}
    for (sec, key), found in hits.items():
        if (sec, key) in wanted and len(found) > 1:
            raise StageError(f"{path}: duplicate active key [{sec}] {key}")
    inserts, tail = {}, []
    for (sec, key), value in assign.items():
        found = hits.get((sec.lower(), key.lower()))
        if found:
            i, m = found[0]
            lines[i] = f"{m[1]}{m[2]}{m[3]}{value}{m[5] or ''}{m[6] or ''}"
        elif sec.lower() in sections:
            start = sections[sec.lower()][0]
            nxt = min([j for j in sum(sections.values(), []) if j > start], default=len(lines))
            last = max([j for j in range(start, nxt) if lines[j].strip()], default=start)
            inserts.setdefault(last + 1, []).append(f"{key} = {value}")
        else:
            tail.append((sec, key, value))
    for sec, key in clear:
        if found := hits.get((sec.lower(), key.lower())):
            i, m = found[0]
            lines[i] = f"{m[1]}{m[2]}{m[3]}{(m[5] or '').lstrip()}{m[6] or ''}"
    out = []
    for i, line in enumerate(lines + [""]):
        for new in inserts.get(i, []):
            if out and not out[-1].endswith("\n"):
                out[-1] += eol
            out.append(new + eol)
        if i < len(lines):
            out.append(line)
    text = "".join(out)
    for sec in dict.fromkeys(s for s, _, _ in tail):
        text += ("" if text.endswith("\n") else eol) + f"[{sec}]{eol}"
        text += "".join(f"{k} = {v}{eol}" for s, k, v in tail if s == sec)
    Path(path).write_bytes(text.encode("utf-8"))


def _mdu_clock_errors(path, clk):
    name = Path(path).name
    errs, vals = [], _mdu_values(path, set(CLOCK_KEYS))
    for (sec, key), found in vals.items():
        if len(found) > 1:
            errs.append(f"{name}: duplicate active key [{sec}] {key}")
    one = {k: v[0] for k, v in vals.items() if len(v) == 1}

    def num(key):
        try:
            return float(one[("time", key)])
        except (KeyError, ValueError):
            return None

    if one.get(("time", "refdate")) != clk["ref_date"]:
        errs.append(f"{name}: refdate {one.get(('time', 'refdate'))!r} != {clk['ref_date']}")
    if one.get(("time", "tunit"), "").upper() != "S":
        errs.append(f"{name}: tunit {one.get(('time', 'tunit'))!r} != S")
    for key, want in (("tstart", clk["t_start"]), ("tstop", clk["t_stop"])):
        if num(key) != want:
            errs.append(f"{name}: {key} {one.get(('time', key))!r} != {want}")
    for key in ("startdatetime", "stopdatetime"):
        if one.get(("time", key)):
            errs.append(f"{name}: absolute override {key}={one[('time', key)]!r} must be empty")
    try:
        mapi = [float(t) for t in one.get(("output", "mapinterval"), "").split()]
    except ValueError:
        mapi = None
    if mapi != [float(t) for t in clk["map_interval"].split()]:
        errs.append(f"{name}: mapinterval {one.get(('output', 'mapinterval'))!r} != {clk['map_interval']!r}")
    return errs


_BC_UNIT = re.compile(r"(seconds|minutes|hours|days)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T]00:00:00)?\s*(?:\+00:?00|Z|UTC)?", re.I)
_FACTOR = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0}


def _bc_errors(path, event, clk):
    path = Path(path)
    if not path.is_file():
        return [f"rain BC missing: {path}"]
    if (want := event.get("bc_sha256")) is None or file_sha256(path) != want:
        return [f"rain BC {path.name} sha256 does not match the event bc_sha256"]
    blocks, cur = [], None
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("["):
            cur = {"name": s.strip("[] ").lower(), "kv": [], "rows": []}
            blocks.append(cur)
        elif cur is not None and "=" in s:
            k, v = s.split("=", 1)
            cur["kv"].append((k.strip().lower(), v.split("#")[0].strip()))
        elif cur is not None:
            try:
                cur["rows"].append([float(x) for x in s.split()])
            except ValueError:
                return [f"rain BC row is not numeric: {s!r}"]
    forcing = [b for b in blocks if b["name"] == "forcing"]
    if len(forcing) != 1:
        return [f"rain BC must hold exactly one [Forcing] block (found {len(forcing)})"]
    kv, rows = forcing[0]["kv"], np.array(forcing[0]["rows"], dtype=float)
    errs = []

    def get(key):
        return [v for k, v in kv if k == key]

    if [v.lower() for v in get("name")] != ["global"] or [v.lower() for v in get("function")] != ["timeseries"]:
        errs.append("rain BC must be name=global function=timeseries")
    if [v.lower() for v in get("timeinterpolation")] != ["block-to"]:
        errs.append("rain BC timeInterpolation must be block-To")
    quantities, units = [v.lower() for v in get("quantity")], get("unit")
    if quantities != ["time", "rainfall"] or len(units) != 2:
        return errs + ["rain BC quantities must be time then rainfall, each with a unit"]
    if units[1].replace(" ", "").lower() != "mmday-1":
        errs.append(f"rain BC rainfall unit {units[1]!r} != 'mm day-1'")
    m = _BC_UNIT.fullmatch(units[0])
    if not m or m[2].replace("-", "") != clk["start_utc"][:10].replace("-", ""):
        return errs + [f"rain BC time unit {units[0]!r} is not since the event-day UTC midnight {clk['start_utc'][:10]}"]
    if rows.ndim != 2 or rows.shape[1] != 2 or len(rows) < 2 or not np.isfinite(rows).all():
        return errs + ["rain BC needs at least two finite (time, rate) rows"]
    t, rate = rows[:, 0] * _FACTOR[m[1].lower()], rows[:, 1]
    if np.any(np.diff(t) <= 0):
        errs.append("rain BC times are not strictly increasing")
    elif abs(t[0] - clk["t_start"]) > 1e-6 or abs(t[-1] - clk["t_stop"]) > 1e-6:
        errs.append(f"rain BC spans {t[0]:g}..{t[-1]:g} s, expected {clk['t_start']}..{clk['t_stop']}")
    elif event.get("total_mm") is not None and abs(float(np.sum(rate[1:] * np.diff(t)) / 86400.0) - event["total_mm"]) > 1e-6:
        errs.append(f"rain BC integral {np.sum(rate[1:] * np.diff(t)) / 86400.0:.9g} mm != total_mm {event['total_mm']}")
    if (rate < 0).any():
        errs.append("rain BC has negative rates")
    return errs


def _event_bc(event, run, root):
    p = Path(str(event.get("bc", "")))
    if not str(event.get("bc", "")):
        raise StageError("event has no bc path")
    if p.is_absolute():
        return p
    return safe_join(Path(root) if root else Path(run).resolve().parents[2], event["bc"])



def template_mount(template, run):
    """(host, container, mode) mount that lets the run's relative symlinks resolve inside Docker."""
    tpl, base = Path(template).resolve(), Path(run).resolve()
    try:
        rel = os.path.relpath(tpl, base).replace(os.sep, "/")
    except ValueError as exc:
        raise ConfigError(f"template {tpl} and run {base} share no common root") from exc
    container = posixpath.normpath(posixpath.join(CONTAINER_MODEL, rel))
    if container in ("/", CONTAINER_MODEL) or container.startswith((CONTAINER_MODEL + "/", "/workspaces/delft3d")):
        raise ConfigError(f"template cannot be mounted at {container}")
    return tpl, container, "ro"


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.symlink(os.path.relpath(src, dst.parent), dst)
    except ValueError as exc:
        raise StageError(f"cannot link {src} from {dst}: {exc}") from exc


def stage_run(template, event, run, *, root=None, dt_s=DT_S):
    """Build run/ from the template: relative symlinks to static files, private MDUs with the event clock."""
    eid = safe_id(event.get("id"))
    clk = clock(event, dt_s)
    tpl, run = Path(template).resolve(), Path(run)
    fm = tpl / "dflowfm"
    if not (tpl / "dimr_config_parallel.xml").is_file() or not (fm / "DFM.mdu").is_file():
        raise StageError(f"template {tpl} lacks dimr_config_parallel.xml or dflowfm/DFM.mdu")
    out = run / OUTPUT
    if out.is_dir() and any(out.iterdir()):
        raise StageError(f"stale outputs in {out}; isolate them before staging")
    bc = _event_bc(event, run, root)
    if errs := _bc_errors(bc, event, clk):
        raise StageError("; ".join(errs))
    mdus = sorted(p for p in fm.glob("*.mdu"))
    for mdu in mdus:
        net = _mdu_values(mdu, {("geometry", "netfile")}).get(("geometry", "netfile"), [""])[0]
        if not net or not (fm / net).is_file():
            raise StageError(f"{mdu.name}: net file {net!r} missing from the template")
    run.mkdir(parents=True, exist_ok=True)
    base = run.resolve()
    _link(tpl / "dimr_config_parallel.xml", base / "dimr_config_parallel.xml")
    for here, dirs, names in os.walk(fm):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        rel = Path(here).relative_to(fm)
        for name in sorted(names):
            if not name.endswith(".mdu") and not any(fnmatch.fnmatch(name, pat) for pat in SKIP_FILES):
                _link(Path(here) / name, base / "dflowfm" / rel / name)
    assign = {("time", "RefDate"): clk["ref_date"], ("time", "TUnit"): "S", ("time", "TStart"): str(clk["t_start"]),
              ("time", "TStop"): str(clk["t_stop"]), ("output", "MapInterval"): clk["map_interval"]}
    clear = [("time", "StartDateTime"), ("time", "StopDateTime")]
    for mdu in mdus:
        dst = base / "dflowfm" / mdu.name
        dst.unlink(missing_ok=True)
        shutil.copyfile(mdu, dst)
        _edit_mdu(dst, assign, clear)
    (base / "dflowfm" / "rainfall.bc").unlink(missing_ok=True)
    shutil.copyfile(bc, base / "dflowfm" / "rainfall.bc")
    host, container, _ = template_mount(tpl, base)
    atomic_json(base / "stage.json", {
        "event": eid, "clock": clk, "bc_sha256": event["bc_sha256"], "template": str(host),
        "template_mount": [str(host), container], "staged_ns": time.time_ns(),
    })
    return run



_NC_TIME = re.compile(r"(seconds|minutes|hours|days)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}:\d{2})(?:\.\d+)?)?\s*(?:([+-])(\d{2}):?(\d{2})|Z|UTC)?", re.I)
_DIA_ERROR = re.compile(r"^\*\*\s*(ERROR|FATAL)", re.I | re.M)
_DIA_PERIOD = re.compile(r"simulation period\s*\(s\)\s*:\s*([0-9.eE+-]+)")
_NO_CONVERGENCE = "No convergence in nonlinear solver"


def _decode_time(values, units):
    m = _NC_TIME.fullmatch(str(units).strip())
    if not m:
        raise ValueError(f"unparsable time units {units!r}")
    if m[4] and (m[5] != "00" or m[6] != "00"):
        raise ValueError(f"time reference is not UTC: {units!r}")
    base = np.datetime64(f"{m[2]}T{m[3] or '00:00:00'}", "ns").astype("int64")
    return base + np.rint(np.asarray(values, dtype=float) * _FACTOR[m[1].lower()] * 1e9).astype("int64")


def _polygon_areas(nx, ny, idx, valid):
    idx = np.where(valid, idx, 0)
    n, maxn = valid.sum(1), idx.shape[1]
    x, y = nx[idx] - nx[idx[:, :1]], ny[idx] - ny[idx[:, :1]]
    area = np.zeros(len(idx))
    for j in range(maxn):
        k = j + 1 if j + 1 < maxn else 0
        a, b = (x[:, j], y[:, j]), ((np.where(j + 1 < n, x[:, k], x[:, 0])), np.where(j + 1 < n, y[:, k], y[:, 0]))
        area += np.where(j < n, a[0] * b[1] - b[0] * a[1], 0.0)
    return np.abs(area) / 2.0


def _crs_ok(var, crs):
    want = re.sub(r"\D", "", crs)
    texts = [str(getattr(var, a)) for a in ("EPSG_code", "crs_wkt", "wkt") if hasattr(var, a)]
    return any(want in re.findall(r"\d+", t) for t in texts)


def _read_rank(path, rank, ranks, o, errors):
    """Read one rank map; returns its static identity and depth statistics, or None when unreadable."""
    def err(msg):
        errors.append(f"rank {rank:04d}: {msg}")

    try:
        ds = netCDF4.Dataset(path)
    except OSError as exc:
        err(f"cannot open {path.name}: {exc}")
        return None
    with ds:
        ds.set_auto_maskandscale(False)
        var = ds.variables
        top = var.get("mesh2d")
        if top is None or getattr(top, "cf_role", "") != "mesh_topology" or int(getattr(top, "topology_dimension", 0)) != 2:
            err("no mesh2d UGRID topology variable")
            return None
        if "projected_coordinate_system" not in var or not _crs_ok(var["projected_coordinate_system"], o["crs"]):
            err(f"projected CRS {o['crs']} not declared in projected_coordinate_system")
        face_dim = getattr(top, "face_dimension", "mesh2d_nFaces")
        edge_dim, node_dim = getattr(top, "edge_dimension", "mesh2d_nEdges"), getattr(top, "node_dimension", "mesh2d_nNodes")
        nodes = str(getattr(top, "node_coordinates", "mesh2d_node_x mesh2d_node_y")).split()
        faces_xy = str(getattr(top, "face_coordinates", "mesh2d_face_x mesh2d_face_y")).split()
        conn_name = getattr(top, "face_node_connectivity", "mesh2d_face_nodes")
        arrays = {}
        for name, dim in ((nodes[0], node_dim), (nodes[-1], node_dim), (faces_xy[0], face_dim), (faces_xy[-1], face_dim)):
            if name not in var or var[name].dimensions != (dim,):
                err(f"missing coordinate variable {name} on {dim}")
                continue
            arrays[name] = np.asarray(var[name][:], dtype=float)
            fill = float(getattr(var[name], "_FillValue", -999.0))
            if not np.isfinite(arrays[name]).all() or (arrays[name] == fill).any():
                err(f"coordinate {name} has non-finite or fill values")
        if conn_name not in var or len(var[conn_name].dimensions) != 2 or var[conn_name].dimensions[0] != face_dim:
            err(f"missing face connectivity {conn_name}")
            return None
        conn = np.asarray(var[conn_name][:])
        fill, start = int(getattr(var[conn_name], "_FillValue", -999)), int(getattr(var[conn_name], "start_index", 0))
        valid, idx = conn != fill, conn - start
        nnodes = len(ds.dimensions[node_dim]) if node_dim in ds.dimensions else 0
        faces = len(conn)
        bad = valid & ((idx < 0) | (idx >= nnodes))
        if bad.any() or (valid.sum(1) < 3).any() or (valid[:, 1:] & ~valid[:, :-1]).any():
            err("invalid face_node_connectivity (index outside nodes, fewer than 3 nodes or gap in a face)")
        else:
            s = np.sort(np.where(valid, idx, -1 - np.arange(conn.shape[1])), axis=1)
            if (s[:, 1:] == s[:, :-1]).any():
                err("a face repeats a node")
        domain = glob = None
        for name in (DOMAIN, GLOBALNR):
            if name not in var or var[name].dimensions != (face_dim,):
                err(f"missing {name} on {face_dim}")
        if DOMAIN in var and var[DOMAIN].dimensions == (face_dim,):
            domain = np.asarray(var[DOMAIN][:])
            if ((domain < 0) | (domain >= ranks)).any():
                err(f"face owner {DOMAIN} outside 0..{ranks - 1}")
        if GLOBALNR in var and var[GLOBALNR].dimensions == (face_dim,):
            glob = np.asarray(var[GLOBALNR][:])
        owned = np.zeros(faces, dtype=bool) if domain is None else domain == rank
        if domain is not None and not owned.any():
            err(f"owns no faces in {DOMAIN}")
        if "time" not in var or var["time"].dimensions != ("time",):
            err("missing time coordinate")
            return None
        try:
            times = _decode_time(var["time"][:], getattr(var["time"], "units", ""))
        except ValueError as exc:
            err(f"time: {exc}")
            return None
        extra = sorted(n for n, v in var.items() if n != DEPTH and "time" in v.dimensions and {face_dim, edge_dim, node_dim} & set(v.dimensions))
        if extra:
            err(f"unexpected 2D time-varying fields {extra}; depth must be the only one")
        info = {"times": times, "owned_gnr": glob[owned] if glob is not None else np.array([], dtype=int), "owned": int(owned.sum()),
                "faces": faces, "max_depth": None, "wet": None}
        h = hashlib.sha256()
        for arr in (*arrays.values(), conn, domain, glob):
            h.update(b"-" if arr is None else np.ascontiguousarray(arr).tobytes())
        info["identity"] = h.hexdigest()
        if DEPTH not in var or set(var[DEPTH].dimensions) != {"time", face_dim}:
            err(f"missing {DEPTH} on (time, {face_dim})")
            return info
        dep = np.asarray(var[DEPTH][:], dtype=float)
        dep = dep if var[DEPTH].dimensions[0] == "time" else dep.T
        dep = dep[:, owned]
        fillv = float(getattr(var[DEPTH], "_FillValue", -999.0))
        isfill = dep == fillv
        if isfill.any():
            err(f"{int(isfill.sum())} owned depth values are the fill value {fillv:g}")
        if not np.isfinite(dep).all():
            err(f"{int((~np.isfinite(dep)).sum())} owned depth values are not finite")
        ok = np.isfinite(dep) & ~isfill
        if (dep[ok] < -o["tol_m"]).any():
            err(f"negative depth (min {dep[ok].min():.6g} m, tolerance {o['tol_m']:g})")
        if (dep[ok] > o["max_depth_m"]).any():
            err(f"depth {dep[ok].max():.6g} m exceeds max_depth_m {o['max_depth_m']:g}")
        info["max_depth"] = float(dep[ok].max()) if ok.any() else None
        if {nodes[0], nodes[-1]} <= arrays.keys() and not bad.any() and (valid.sum(1) >= 3).all():
            area = _polygon_areas(arrays[nodes[0]], arrays[nodes[-1]], idx, valid)[owned]
            info["wet"] = ((np.where(ok, dep, 0.0) > o["wet_m"]) @ area).astype(float)
    return info


def _dia_check(out, rank, duration_s, errors):
    path = out / f"DFM_{rank:04d}.dia"
    if not path.is_file():
        errors.append(f"rank {rank:04d}: missing DIA log {path.name}")
        return 0
    text = path.read_text(encoding="utf-8", errors="replace")
    if m := _DIA_ERROR.search(text):
        errors.append(f"rank {rank:04d}: DIA reports an error: {text[m.start():text.find(chr(10), m.start())].strip()[:160]}")
    if "Computation finished at" not in text:
        errors.append(f"rank {rank:04d}: DIA incomplete (no 'Computation finished')")
    if (m := _DIA_PERIOD.search(text)) and abs(float(m[1]) - duration_s) > 1e-3:
        errors.append(f"rank {rank:04d}: DIA simulation period {float(m[1]):g} s != duration {duration_s} s")
    return text.count(_NO_CONVERGENCE)


NETCDF_LOCK = threading.RLock()  # netCDF4/HDF5 is not thread-safe: concurrent reads crash the process


def _netcdf_serialized(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with NETCDF_LOCK:
            return fn(*args, **kwargs)

    return wrapper


@_netcdf_serialized
def validate_run(run, event, ranks, *, crs=CRS, dt_s=DT_S, tol_m=1e-6, max_depth_m=100.0, wet_m=0.01, expect_mesh=None):
    """Check a finished run against the event clock and what flood-sr prepare needs; writes run/validation.json."""
    run, ranks = Path(run), int(ranks)
    clk = clock(event, dt_s)
    errors, warnings = [], []
    rep = {"event": event.get("id"), "ranks": ranks, "clock": clk, "ok": False, "errors": errors, "warnings": warnings}
    if ranks < 1 or not run.is_dir():
        errors.append(f"run folder missing or ranks < 1: {run}")
        return rep
    fm, out = run / "dflowfm", run / OUTPUT
    staged_ns = None
    try:
        rec = json.loads((run / "stage.json").read_text(encoding="utf-8"))
        staged_ns = int(rec["staged_ns"])
        if rec.get("event") != event.get("id") or rec.get("clock") != clk or rec.get("bc_sha256") != event.get("bc_sha256"):
            errors.append("run was staged for a different event, clock or rain BC")
    except (OSError, ValueError, KeyError, TypeError):
        warnings.append("no readable stage.json: staging time and event identity unchecked")
    for e in _bc_errors(fm / "rainfall.bc", event, clk):
        errors.append(f"forcing: {e}")
    present = {int(m[1]) for p in fm.glob("DFM_*.mdu") if (m := RANK_MDU.fullmatch(p.name))}
    if present != set(range(ranks)):
        errors.append(f"rank MDUs {sorted(present)} != 0..{ranks - 1}")
    files = {}
    for mdu in ["DFM.mdu", *(f"DFM_{r:04d}.mdu" for r in range(ranks))]:
        if (fm / mdu).is_file():
            errors.extend(_mdu_clock_errors(fm / mdu, clk))
            files[f"dflowfm/{mdu}"] = file_sha256(fm / mdu)
        elif mdu == "DFM.mdu":
            errors.append("missing base DFM.mdu")
    try:
        procs = [int(t) for el in ET.parse(run / "dimr_config_parallel.xml").iter() if el.tag.rsplit("}", 1)[-1] == "process" for t in (el.text or "").split()]
        if procs != list(range(ranks)):
            errors.append(f"dimr_config_parallel.xml process list {procs} != 0..{ranks - 1}")
        files["dimr_config_parallel.xml"] = file_sha256(run / "dimr_config_parallel.xml")
    except (OSError, ET.ParseError, ValueError) as exc:
        errors.append(f"dimr_config_parallel.xml unreadable: {exc}")
    if (fm / "rainfall.bc").is_file():
        files["dflowfm/rainfall.bc"] = file_sha256(fm / "rainfall.bc")
    maps = {p.name: p for p in out.glob("*_map.nc")} if out.is_dir() else {}
    ids = {int(m[1]) for n in maps if (m := RANK_MAP.fullmatch(n))}
    odd = sorted(n for n in maps if not (m := RANK_MAP.fullmatch(n)) or int(m[1]) >= ranks)
    if odd:
        errors.append(f"unexpected extra map files: {odd}")
    if missing := sorted(set(range(ranks)) - ids):
        errors.append(f"missing rank map files: {[f'{r:04d}' for r in missing]}")
    o = {"crs": crs, "tol_m": tol_m, "max_depth_m": max_depth_m, "wet_m": wet_m}
    infos, reductions = {}, {}
    for r in sorted(ids & set(range(ranks))):
        path = out / f"DFM_{r:04d}_map.nc"
        files[f"{OUTPUT.as_posix()}/{path.name}"] = file_sha256(path)
        infos[r] = _read_rank(path, r, ranks, o, errors)
    for r in range(ranks):
        dia = out / f"DFM_{r:04d}.dia"
        reductions[r] = _dia_check(out, r, clk["duration_s"], errors)
        if dia.is_file():
            files[f"{OUTPUT.as_posix()}/{dia.name}"] = file_sha256(dia)
    for f in [*maps.values(), *out.glob("*.dia")] if out.is_dir() else []:
        if staged_ns is not None and f.stat().st_mtime_ns < staged_ns - STALE_SLACK_NS:
            errors.append(f"stale output predates staging: {f.name}")
    good = {r: i for r, i in infos.items() if i is not None}
    start_ns = np.datetime64(clk["start_utc"][:-1], "ns").astype("int64")
    expected = start_ns + np.arange(clk["frames"], dtype="int64") * clk["dt_s"] * 10**9
    ref = None
    for r, info in good.items():
        t = info["times"]
        ref = t if ref is None else ref
        if not np.array_equal(t, ref):
            errors.append(f"time coordinates differ between rank {min(good):04d} and rank {r:04d}")
        if len(t) != clk["frames"]:
            errors.append(f"rank {r:04d}: {len(t)} frames, expected {clk['frames']}")
        elif np.abs(t - expected).max() > 1_000_000:
            errors.append(f"rank {r:04d}: time {_iso_ns(t[np.abs(t - expected).argmax()])} differs from the event clock {_iso_ns(expected[np.abs(t - expected).argmax()])}")
    owned_total = sum(i["owned"] for i in good.values())
    if len(good) == ranks:
        gnr = np.concatenate([i["owned_gnr"] for i in good.values()])
        if len(np.unique(gnr)) != len(gnr):
            errors.append(f"duplicated ownership: {len(gnr) - len(np.unique(gnr))} faces owned by more than one rank")
        elif len(gnr) and not np.array_equal(np.sort(gnr), np.arange(1, len(gnr) + 1)):
            errors.append(f"owned mesh2d_flowelem_globalnr is not contiguous 1..{len(gnr)}: owned-face totals inconsistent")
    mesh = hashlib.sha256("".join(good[r]["identity"] for r in sorted(good)).encode()).hexdigest() if good else None
    if expect_mesh and mesh != expect_mesh:
        errors.append(f"static mesh identity differs from the reference ({mesh} != {expect_mesh})")
    depths = [i["max_depth"] for i in good.values() if i["max_depth"] is not None]
    wet = [i["wet"] for i in good.values() if i["wet"] is not None]
    max_depth = max(depths) if depths else None
    if max_depth is not None and max_depth < wet_m:
        warnings.append(f"all-dry output: max depth {max_depth:.3g} m is below the wet threshold {wet_m:g} m")
    if total := sum(reductions.values()):
        warnings.append(f"convergence reductions: {total} time-step reductions (ranks {[r for r, n in reductions.items() if n]})")
    wet_t = np.sum(wet, axis=0) if wet and len({len(w) for w in wet}) == 1 else np.array([])
    rep.update({
        "frames": len(ref) if ref is not None else 0,
        "times_utc": [_iso_ns(t) for t in ref] if ref is not None else [],
        "owned_faces": owned_total,
        "faces_per_rank": {f"{r:04d}": {"owned": i["owned"], "total": i["faces"]} for r, i in sorted(good.items())},
        "max_depth_m": max_depth,
        "wet_area_m2": float(wet_t[-1]) if wet_t.size else None,
        "wet_area_max_m2": float(wet_t.max()) if wet_t.size else None,
        "convergence_reductions": int(total),
        "mesh_sha256": mesh,
        "files": dict(sorted(files.items())),
        "validated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    rep["ok"] = not errors
    atomic_json(run / "validation.json", rep)
    return rep


def _iso_ns(ns):
    return str(np.datetime_as_string(np.datetime64(int(ns), "ns"), unit="s")) + "Z"



def _cmd_verify(cfg, args):
    root = cfg["sr_root"]
    doc = yaml.safe_load((root / "rain" / "events.yaml").read_text(encoding="utf-8"))
    event = next((e for e in doc.get("events", []) if e.get("id") == safe_id(args.event)), None)
    if event is None:
        raise StageError(f"event {args.event!r} is not in the catalogue")
    run = safe_join(root, f"runs/{args.mesh}/{args.event}")
    registry = root / "checks" / f"mesh_identity_{args.mesh}.json"
    with stage_lock(root / "checks" / f".mesh_identity_{args.mesh}.lock"):
        known = json.loads(registry.read_text(encoding="utf-8")) if registry.is_file() else {}
        rep = validate_run(run, event, int(cfg.get("ranks", 20)), crs=doc.get("crs") or cfg.get("crs") or CRS,
                           dt_s=int(cfg.get("dt_s", DT_S)), expect_mesh=known.get("mesh_sha256"))
        if rep["ok"] and not known:
            atomic_json(registry, {"mesh_sha256": rep["mesh_sha256"], "ranks": rep["ranks"], "first_event": args.event})
    print(json.dumps({k: rep[k] for k in ("event", "ok", "frames", "owned_faces", "max_depth_m", "errors", "warnings") if k in rep}, indent=2))
    return 0 if rep["ok"] else 1


def main(argv=None):
    def add_verify(p):
        p.add_argument("--mesh", choices=MESHES, required=True)
        p.add_argument("--event", required=True)

    return cli("Per-run staging and output validation", {"verify": (_cmd_verify, add_verify)}, argv)


if __name__ == "__main__":
    raise SystemExit(main())
