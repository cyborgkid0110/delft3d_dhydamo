import hashlib
import json
import os
import posixpath
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import yaml

from tool.scripts import sr_common as sc
from tool.scripts import sr_engine as eng
from tool.scripts import sr_run as sr

RANKS = 4
FILL = -999


BASE_MDU = """\
[General]
program = D-Flow FM
[Geometry]
netFile = DFM_net.nc  # net
[Time]
refDate = 20260308 # Reference date
tUnit = S
dtUser = 900.0
tStart = 0.0
tStop = 10800.0
startDateTime =
stopDateTime =
[Output]
mapInterval = 900.0 0.0 10800.0 # Map
hisInterval = 0.0
"""

RANK_MDU = """\
[general]
Program = D-Flow FM
[GEOMETRY]
netfile = DFM_{r:04d}_net.nc
[TIME]
RefDate = 20260308
TUNIT = S
TSTART = 0.0
tstop = 10800.0
StartDateTime = 20260101000000
stopDateTime = 20260101030000
[output]
MAPINTERVAL = 900.0 0.0 10800.0
"""


def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        h.update(p.relative_to(root).as_posix().encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def make_template(root, ranks=RANKS, rank_mdu=RANK_MDU, base_mdu=BASE_MDU):
    root = Path(root)
    fm = root / "dflowfm"
    (fm / "output").mkdir(parents=True)
    (fm / "sub").mkdir()
    procs = " ".join(str(i) for i in range(ranks))
    (root / "dimr_config_parallel.xml").write_text(
        '<?xml version="1.0"?><dimrConfig xmlns="http://schemas.deltares.nl/dimr"><component name="DFM">'
        f"<library>dflowfm</library><process>{procs}</process>"
        "<mpiCommunicator>DFM_COMM_DFMWORLD</mpiCommunicator></component></dimrConfig>\n"
    )
    (root / "manifest.json").write_text("{}")
    (fm / "DFM.mdu").write_text(base_mdu)
    (fm / "DFM_net.nc").write_bytes(b"net")
    for r in range(ranks):
        (fm / f"DFM_{r:04d}.mdu").write_text(rank_mdu.format(r=r))
        (fm / f"DFM_{r:04d}_net.nc").write_bytes(b"net%d" % r)
        (fm / f"DFM_{r:04d}.cache").write_bytes(b"cache")
    for name in ("bnd.ext", "boundaryconditions.bc", "fieldFile.ini", "crsdef.ini", "manning.xyz"):
        (fm / name).write_text(name)
    (fm / "sub" / "infiltration.xyz").write_text("0 0 1\n")
    (fm / "rainfall.bc").write_text("placeholder")
    for junk in ("DFM.dia", "partition.log", "DFM_0000_rst.nc"):
        (fm / junk).write_text("old")
    (fm / "output" / "DFM_0000_map.nc").write_bytes(b"old")
    return root


def rain_bc(start, hourly_mm, unit=None, base=None):
    t0 = start.replace(hour=0, minute=0, second=0, microsecond=0)
    base = base or t0
    first = (start - t0).total_seconds()
    rows = [(first, hourly_mm[0] * 24.0)]
    for i, mm in enumerate(hourly_mm, 1):
        rows.append((first + 3600 * i, mm * 24.0))
    unit = unit or f"seconds since {base:%Y-%m-%d} 00:00:00"
    head = (
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n[Forcing]\nname = global\n"
        "function = timeseries\ntimeInterpolation = block-To\noffset = 0.0\nfactor = 1.0\n"
        f"quantity = time\nunit = {unit}\nquantity = rainfall\nunit = mm day-1\n"
    )
    return head + "".join(f"{t:.1f} {v!r}\n" for t, v in rows)


def make_event(R, start="2026-03-08T18:00:00Z", hourly=(24.0, 10.0, 5.0), eid="ev1", **bc_kw):
    st = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    dur = 3600 * len(hourly)
    text = rain_bc(st, hourly, **bc_kw)
    bc = Path(R) / "rain" / f"{eid}.bc"
    bc.parent.mkdir(parents=True, exist_ok=True)
    bc.write_bytes(text.encode())
    return {
        "id": eid,
        "start_utc": start,
        "end_utc": (st + timedelta(seconds=dur)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": dur,
        "hourly_mm": list(hourly),
        "total_mm": float(sum(hourly)),
        "split": "train",
        "bc": f"rain/{eid}.bc",
        "bc_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


@pytest.fixture
def R(tmp_path):
    root = tmp_path / "R"
    root.mkdir()
    return root


@pytest.fixture
def template(R):
    return make_template(R / "template" / "coarse")


def run_dir(R, mesh="coarse", eid="ev1"):
    return R / "runs" / mesh / eid


def staged(R, template, **kw):
    ev = make_event(R, **kw)
    run = run_dir(R, eid=ev["id"])
    sr.stage_run(template, ev, run)
    return ev, run



def write_map(path, rank, ranks, times_s, *, units="seconds since 2026-03-08 00:00:00 +00:00",
              drop=(), extra_var=None, domain=None, depth=None, shift_x=0.0, epsg="EPSG:32140", fill_attr=FILL):
    n = 2 * ranks
    owned = [2 * rank, 2 * rank + 1]
    ghost = [2 * rank + 2] if 2 * rank + 2 < n else [2 * rank - 1]
    faces = owned + ghost

    def nodes(g):
        i = g
        return [(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)] if g else [(0, 0), (1, 0), (1, 1)]

    used = sorted({nd for g in faces for nd in nodes(g)})
    nid = {nd: k for k, nd in enumerate(used)}
    fn = np.full((len(faces), 4), FILL, dtype=np.int32)
    for f, g in enumerate(faces):
        for k, nd in enumerate(nodes(g)):
            fn[f, k] = nid[nd] + 1
    dom = np.array([g // 2 if g < n else rank for g in faces], dtype=np.int32) if domain is None else np.asarray(domain, np.int32)
    gnr = np.array([g + 1 for g in faces], dtype=np.int32)
    nt = len(times_s)
    if depth is None:
        depth = np.array([[0.01 * t * (g + 1) for g in faces] for t in range(nt)])
        depth[:, [k for k, g in enumerate(faces) if g not in owned]] = FILL
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("mesh2d_nNodes", len(used))
        ds.createDimension("mesh2d_nFaces", len(faces))
        ds.createDimension("mesh2d_nMax_face_nodes", 4)
        ds.createDimension("mesh1d_nNodes", 2)
        crs = ds.createVariable("projected_coordinate_system", "i4", ())
        crs.EPSG_code = epsg
        top = ds.createVariable("mesh2d", "i4", ())
        top.cf_role = "mesh_topology"
        top.topology_dimension = np.int32(2)
        top.node_coordinates = "mesh2d_node_x mesh2d_node_y"
        top.face_node_connectivity = "mesh2d_face_nodes"
        top.face_dimension = "mesh2d_nFaces"
        top.face_coordinates = "mesh2d_face_x mesh2d_face_y"
        coords = {
            "mesh2d_node_x": ("mesh2d_nNodes", [300000.0 + shift_x + nd[0] for nd in used]),
            "mesh2d_node_y": ("mesh2d_nNodes", [3300000.0 + nd[1] for nd in used]),
            "mesh2d_face_x": ("mesh2d_nFaces", [300000.0 + shift_x + g + 0.5 for g in faces]),
            "mesh2d_face_y": ("mesh2d_nFaces", [3300000.5] * len(faces)),
        }
        for name, (dim, vals) in coords.items():
            if name in drop:
                continue
            ds.createVariable(name, "f8", (dim,))[:] = vals
        v = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=FILL)
        v.start_index = np.int32(1)
        v[:] = fn
        ds.createVariable("mesh2d_flowelem_domain", "i4", ("mesh2d_nFaces",), fill_value=FILL)[:] = dom
        if "mesh2d_flowelem_globalnr" not in drop:
            ds.createVariable("mesh2d_flowelem_globalnr", "i4", ("mesh2d_nFaces",), fill_value=FILL)[:] = gnr
        t = ds.createVariable("time", "f8", ("time",))
        t.units = units
        t[:] = times_s
        ds.createVariable("timestep", "f8", ("time",))[:] = 1.0
        ds.createVariable("mesh1d_waterdepth", "f8", ("time", "mesh1d_nNodes"))[:] = 0.0
        if "mesh2d_waterdepth" not in drop:
            d = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"), fill_value=fill_attr)
            d[:] = depth
        if extra_var:
            ds.createVariable(extra_var, "f8", ("time", "mesh2d_nFaces"))[:] = 0.0


DIA = (
    "** INFO   : Writing initial output to file(s)...\n{extra}"
    "** INFO   :           0d  3:00:00          0d  0:00:00 100.0%\n"
    "** INFO   : simulation period      (s)  :         {dur:.10f}\n{finish}"
)


def write_dia(path, duration_s, *, finish=True, extra=""):
    fin = "** INFO   : Computation finished at: 14:43:37, 18-11-2026\n" if finish else ""
    Path(path).write_text(DIA.format(dur=duration_s, finish=fin, extra=extra))


def make_outputs(run, event, ranks=RANKS, dt=900, skip=(), per_rank=None, dia=None):
    """Write per-rank maps/DIAs as the engine would; per_rank[r] gives write_map overrides."""
    out = Path(run) / "dflowfm" / "output"
    out.mkdir(parents=True, exist_ok=True)
    c = sr.clock(event)
    times = np.arange(c["t_start"], c["t_stop"] + 1, dt, dtype=float)
    for r in range(ranks):
        if r in skip:
            continue
        kw = dict((per_rank or {}).get(r, {}))
        kw.setdefault("units", f"seconds since {c['start_utc'][:10]} 00:00:00 +00:00")
        write_map(out / f"DFM_{r:04d}_map.nc", r, ranks, kw.pop("times", times), **kw)
        d = dict((dia or {}).get(r, {}))
        if d.get("missing"):
            continue
        write_dia(out / f"DFM_{r:04d}.dia", event["duration_s"], **{k: v for k, v in d.items() if k != "missing"})
    return out


@pytest.fixture
def good(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev)
    return ev, run


def codes(report, what="errors"):
    return " | ".join(report[what]).lower()



def test_clock_three_hours_afternoon(R):
    c = sr.clock(make_event(R, "2026-03-08T18:00:00Z", (1.0, 1.0, 1.0)))
    assert (c["ref_date"], c["t_start"], c["t_stop"], c["frames"]) == ("20260308", 64800, 75600, 13)
    assert c["map_interval"] == "900 64800 75600"


def test_clock_one_hour_has_five_frames(R):
    c = sr.clock(make_event(R, "2026-03-08T06:00:00Z", (12.0,)))
    assert (c["t_start"], c["t_stop"], c["frames"]) == (21600, 25200, 5)


def test_clock_crossing_midnight_stop_exceeds_a_day(R):
    c = sr.clock(make_event(R, "2026-03-08T23:00:00Z", (1.0, 1.0, 1.0)))
    assert (c["ref_date"], c["t_start"], c["t_stop"]) == ("20260308", 82800, 93600)
    assert c["t_stop"] > 86400 and c["frames"] == 13


def test_clock_stop_is_never_duration_alone(R):
    c = sr.clock(make_event(R, "2026-03-08T18:00:00Z", (1.0, 1.0, 1.0)))
    assert c["t_stop"] != 10800 and c["t_stop"] - c["t_start"] == 10800


@pytest.mark.parametrize("patch", [
    {"duration_s": 3601},
    {"duration_s": 0},
    {"start_utc": "2026-03-08T18:00:00+02:00"},
    {"end_utc": "2026-03-08T22:00:00Z"},
    {"start_utc": "not a date"},
])
def test_clock_rejects_bad_events(R, patch):
    ev = {**make_event(R), **patch}
    with pytest.raises(sc.SrError):
        sr.clock(ev)



def read_key(path, section, key):
    sec, vals = None, []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\s*\[(.+?)\]", line)
        if m:
            sec = m.group(1).strip().lower()
        elif sec == section and (m := re.match(r"\s*([^=#\s]+)\s*=\s*([^#]*)", line)) and m.group(1).lower() == key:
            vals.append(m.group(2).strip())
    return vals


def test_stage_run_links_static_and_copies_mdus_with_clock(R, template):
    before = tree_hash(template)
    ev, run = staged(R, template)
    fm = run / "dflowfm"
    assert (run / "dimr_config_parallel.xml").is_symlink()
    for name in ("DFM_net.nc", "DFM_0003_net.nc", "bnd.ext", "boundaryconditions.bc", "fieldFile.ini", "manning.xyz", "sub/infiltration.xyz"):
        link = fm / name
        assert link.is_symlink() and not os.path.isabs(os.readlink(link)), name
        assert link.read_bytes() == (template / "dflowfm" / name).read_bytes()
    for mdu in ["DFM.mdu", *(f"DFM_{r:04d}.mdu" for r in range(RANKS))]:
        p = fm / mdu
        assert p.is_file() and not p.is_symlink()
        assert read_key(p, "time", "refdate") == ["20260308"]
        assert read_key(p, "time", "tunit") == ["S"]
        assert [float(v) for v in read_key(p, "time", "tstart")] == [64800.0]
        assert [float(v) for v in read_key(p, "time", "tstop")] == [75600.0]
        assert [float(v) for v in read_key(p, "output", "mapinterval")[0].split()] == [900.0, 64800.0, 75600.0]
        assert read_key(p, "time", "startdatetime") in ([], [""])
        assert read_key(p, "time", "stopdatetime") in ([], [""])
    assert read_key(fm / "DFM_0002.mdu", "geometry", "netfile") == ["DFM_0002_net.nc"]
    assert (fm / "rainfall.bc").is_file() and not (fm / "rainfall.bc").is_symlink()
    assert (fm / "rainfall.bc").read_text() == (R / ev["bc"]).read_text()
    assert tree_hash(template) == before


def test_stage_run_excludes_caches_logs_outputs_restarts(R, template):
    _, run = staged(R, template)
    names = {p.relative_to(run).as_posix() for p in run.rglob("*")}
    for junk in ("dflowfm/DFM.dia", "dflowfm/partition.log", "dflowfm/DFM_0000_rst.nc", "dflowfm/DFM_0000.cache",
                 "dflowfm/output/DFM_0000_map.nc", "manifest.json"):
        assert junk not in names, junk
    assert not any(p.suffix in (".dia", ".cache") for p in run.rglob("*"))


def test_stage_run_clears_stale_absolute_date_overrides(R, template):
    _, run = staged(R, template)
    for mdu in (run / "dflowfm").glob("DFM*.mdu"):
        assert read_key(mdu, "time", "startdatetime") in ([], [""]), mdu
        assert read_key(mdu, "time", "stopdatetime") in ([], [""]), mdu


def test_stage_run_two_concurrent_runs_from_one_template(R, template):
    before = tree_hash(template)
    events = [make_event(R, "2026-03-08T18:00:00Z", (24.0, 10.0), eid="a"), make_event(R, "2026-03-09T23:00:00Z", (3.0, 3.0, 3.0), eid="b")]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda ev: sr.stage_run(template, ev, run_dir(R, eid=ev["id"])), events))
    a, b = (run_dir(R, eid=e) for e in "ab")
    assert read_key(a / "dflowfm" / "DFM.mdu", "time", "refdate") == ["20260308"]
    assert read_key(b / "dflowfm" / "DFM.mdu", "time", "refdate") == ["20260309"]
    assert float(read_key(b / "dflowfm" / "DFM_0001.mdu", "time", "tstop")[0]) == 82800 + 3 * 3600
    (a / "dflowfm" / "DFM.mdu").write_text("scribble")
    assert "scribble" not in (b / "dflowfm" / "DFM.mdu").read_text()
    assert "scribble" not in (template / "dflowfm" / "DFM.mdu").read_text()
    assert (a / "dflowfm" / "rainfall.bc").read_bytes() != (b / "dflowfm" / "rainfall.bc").read_bytes()
    assert tree_hash(template) == before


def test_relative_symlinks_resolve_inside_docker(R, template, tmp_path):
    ev, run = staged(R, template)
    host, container, mode = sr.template_mount(template, run)
    assert (Path(host), mode) == (template.resolve(), "ro")
    assert container.startswith("/") and not container.startswith("/model")
    links = [p for p in run.rglob("*") if p.is_symlink()]
    assert links
    for link in links:
        rel = link.parent.relative_to(run).as_posix()
        inside = posixpath.normpath(posixpath.join("/model", rel, os.readlink(link).replace("\\", "/")))
        assert inside.startswith(container.rstrip("/") + "/"), (link, inside)
        assert (Path(host) / inside[len(container):].lstrip("/")).exists(), (link, inside)
    delft = tmp_path / "delft"
    (delft / "bin").mkdir(parents=True)
    argv = eng.docker_argv({"delft_root": delft, "engine_bin": delft / "bin", "image": "img:1", "ranks": RANKS},
                           run, "run", "sr-coarse-ev1-1", extra_mounts=[(host, container, mode)])
    assert f"{Path(host).resolve()}:{container}:ro" in argv


@pytest.mark.parametrize(("first", "duplicate"), [
    ("tstop = 10800.0", "TStop = 7200.0"),
    ("netfile = DFM_0001_net.nc", "crossdeffile = crsdef.ini\nCrossDefFile = other.ini"),
])
def test_stage_run_rejects_duplicate_active_keys(R, template, first, duplicate):
    p = template / "dflowfm" / "DFM_0001.mdu"
    p.write_text(p.read_text().replace(first, f"{first}\n{duplicate}"))
    with pytest.raises(sc.SrError, match="(?i)duplicate"):
        staged(R, template)


def test_stage_run_ignores_commented_duplicate_keys(R, template):
    p = template / "dflowfm" / "DFM.mdu"
    p.write_text(p.read_text().replace("tStop = 10800.0", "# tStop = 7200.0\ntStop = 10800.0"))
    ev, run = staged(R, template)
    assert [float(v) for v in read_key(run / "dflowfm" / "DFM.mdu", "time", "tstop")] == [75600.0]


def test_stage_run_adds_missing_time_keys(R, tmp_path):
    t = make_template(R / "template" / "x", base_mdu="[Geometry]\nnetFile = DFM_net.nc\n[Time]\ndtUser = 900\n", rank_mdu="[geometry]\nnetfile = DFM_{r:04d}_net.nc\n[time]\ndtUser = 900\n")
    ev = make_event(R)
    run = run_dir(R)
    sr.stage_run(t, ev, run)
    assert read_key(run / "dflowfm" / "DFM_0000.mdu", "time", "refdate") == ["20260308"]
    assert read_key(run / "dflowfm" / "DFM.mdu", "output", "mapinterval") == ["900 64800 75600"]


def test_stage_run_refuses_stale_outputs(R, template):
    ev = make_event(R)
    run = run_dir(R)
    (run / "dflowfm" / "output").mkdir(parents=True)
    (run / "dflowfm" / "output" / "DFM_0000_map.nc").write_bytes(b"old")
    with pytest.raises(sc.SrError, match="(?i)stale|output"):
        sr.stage_run(template, ev, run)


def test_stage_run_is_repeatable_without_outputs(R, template):
    ev, run = staged(R, template)
    sr.stage_run(template, ev, run)
    assert [float(v) for v in read_key(run / "dflowfm" / "DFM.mdu", "time", "tstop")] == [75600.0]


@pytest.mark.parametrize("mutate", ["sha", "missing", "unit_date", "minutes_ok_not", "start_row", "end_row", "integral", "nonmonotonic", "interp"])
def test_stage_run_verifies_rain_bc(R, template, mutate):
    ev = make_event(R)
    bc = R / ev["bc"]
    text = bc.read_text()
    if mutate == "missing":
        bc.unlink()
    elif mutate == "sha":
        ev["bc_sha256"] = "0" * 64
    else:
        new = {
            "unit_date": text.replace("seconds since 2026-03-08", "seconds since 2026-03-07"),
            "minutes_ok_not": text.replace("seconds since", "minutes since"),
            "start_row": text.replace("64800.0 ", "64900.0 ", 1),
            "end_row": text.replace("75600.0 ", "75500.0 "),
            "integral": text.replace("120.0\n", "121.0\n", 1),
            "nonmonotonic": text.replace("68400.0 ", "60000.0 "),
            "interp": text.replace("block-To", "linear"),
        }[mutate]
        assert new != text
        bc.write_bytes(new.encode())
        ev["bc_sha256"] = hashlib.sha256(new.encode()).hexdigest()
    with pytest.raises(sc.SrError):
        sr.stage_run(template, ev, run_dir(R))


def test_stage_run_accepts_minutes_unit_with_matching_times(R, template):
    ev = make_event(R, "2026-03-08T00:00:00Z", (3.0,))
    text = (R / ev["bc"]).read_text()
    rows = re.findall(r"^(\d+\.\d) (\S+)$", text, re.M)
    body = text.split("unit = mm day-1\n")[0] + "unit = mm day-1\n" + "".join(f"{float(t) / 60}  {v}\n" for t, v in rows)
    body = body.replace("seconds since", "minutes since")
    (R / ev["bc"]).write_bytes(body.encode())
    ev["bc_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    sr.stage_run(template, ev, run_dir(R))


def test_stage_run_rejects_unsafe_ids_and_broken_templates(R, template):
    ev = make_event(R)
    with pytest.raises(sc.SrError):
        sr.stage_run(template, {**ev, "id": "../x"}, run_dir(R))
    (template / "dflowfm" / "DFM_0002_net.nc").unlink()
    with pytest.raises(sc.SrError, match="(?i)net"):
        sr.stage_run(template, ev, run_dir(R))



def test_validate_run_accepts_good_run_and_writes_report(good):
    ev, run = good
    rep = sr.validate_run(run, ev, RANKS)
    assert rep["ok"], rep["errors"]
    assert rep["frames"] == 13 and rep["ranks"] == RANKS
    assert rep["times_utc"][0] == "2026-03-08T18:00:00Z" and rep["times_utc"][-1] == "2026-03-08T21:00:00Z"
    assert rep["owned_faces"] == 2 * RANKS
    assert rep["max_depth_m"] == pytest.approx(0.01 * 12 * 8)
    assert rep["wet_area_m2"] > 0 and len(rep["mesh_sha256"]) == 64
    assert rep["files"] and all(len(h) == 64 for h in rep["files"].values())
    assert any(k.endswith("DFM_0000_map.nc") for k in rep["files"])
    assert json.loads((run / "validation.json").read_text())["ok"] is True


def test_validate_run_midnight_crossing_decodes_utc(R, template):
    ev, run = staged(R, template, start="2026-03-08T23:00:00Z")
    out = make_outputs(run, ev)
    assert out.is_dir()
    rep = sr.validate_run(run, ev, RANKS)
    assert rep["ok"], rep["errors"]
    assert rep["times_utc"][-1] == "2026-03-09T02:00:00Z"


@pytest.mark.parametrize("ranks_present,expect", [(19, "missing"), (21, "extra|unexpected")])
def test_validate_run_requires_exact_rank_ids(R, template, ranks_present, expect):
    t = make_template(R / "template" / "r20", ranks=20)
    ev, run = staged(R, t)
    make_outputs(run, ev, ranks=20, skip=(19,) if ranks_present == 19 else ())
    if ranks_present == 21:
        write_map(run / "dflowfm" / "output" / "DFM_0020_map.nc", 0, 20, np.arange(64800, 75601, 900.0))
    rep = sr.validate_run(run, ev, 20)
    assert not rep["ok"] and re.search(expect, codes(rep))


def test_validate_run_rejects_mismatched_time_between_ranks(R, template):
    ev, run = staged(R, template)
    shifted = np.arange(64800, 75601, 900.0) + 900
    make_outputs(run, ev, per_rank={2: {"times": shifted}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and "time" in codes(rep)


def test_validate_run_rejects_wrong_clock_even_if_all_ranks_agree(R, template):
    ev, run = staged(R, template)
    wrong = np.arange(0, 10801, 900.0)
    make_outputs(run, ev, per_rank={r: {"times": wrong} for r in range(RANKS)})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and "time" in codes(rep)


def test_validate_run_rejects_wrong_frame_count(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={r: {"times": np.arange(64800, 75601, 1800.0)} for r in range(RANKS)})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("frame|time", codes(rep))


def test_validate_run_rejects_non_utc_or_garbled_time_units(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={r: {"units": "seconds since 2026-03-08 00:00:00 +05:00"} for r in range(RANKS)})
    assert not sr.validate_run(run, ev, RANKS)["ok"]


def test_validate_run_rejects_wrong_reference_date_in_units(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={r: {"units": "seconds since 2026-03-07 00:00:00"} for r in range(RANKS)})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and "time" in codes(rep)


def test_validate_run_rejects_owner_mismatch(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={1: {"domain": [0, 0, 0]}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("owner|domain", codes(rep))


def test_validate_run_flags_duplicated_ownership(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={1: {"domain": [1, 1, 1]}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("duplicate|ownership", codes(rep))


def test_validate_run_rejects_domain_out_of_range(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={1: {"domain": [1, 1, 99]}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("domain|owner", codes(rep))


@pytest.mark.parametrize("drop", ["mesh2d_node_x", "mesh2d_node_y", "mesh2d_face_x", "mesh2d_face_y", "mesh2d_flowelem_globalnr"])
def test_validate_run_rejects_missing_coordinates(R, template, drop):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={2: {"drop": (drop,)}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and drop in codes(rep)


def test_validate_run_rejects_masked_finite_fill_on_owned_cells(R, template):
    ev, run = staged(R, template)
    depth = np.array([[0.0, FILL, FILL] for _ in range(13)])
    make_outputs(run, ev, per_rank={3: {"depth": depth}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("fill", codes(rep))


@pytest.mark.parametrize("bad,expect", [(-0.5, "negative"), (np.nan, "finite"), (np.inf, "finite"), (500.0, "max|implausible|large")])
def test_validate_run_rejects_bad_depth(R, template, bad, expect):
    ev, run = staged(R, template)
    depth = np.zeros((13, 3))
    depth[5, 0] = bad
    depth[:, 2] = FILL
    make_outputs(run, ev, per_rank={0: {"depth": depth}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search(expect, codes(rep))


def test_validate_run_allows_only_configured_negative_tolerance(R, template):
    ev, run = staged(R, template)
    depth = np.zeros((13, 3))
    depth[:, 2] = FILL
    depth[4, 1] = -1e-9
    make_outputs(run, ev, per_rank={0: {"depth": depth}})
    assert sr.validate_run(run, ev, RANKS)["ok"]
    assert not sr.validate_run(run, ev, RANKS, tol_m=0.0)["ok"]


def test_validate_run_ignores_garbage_in_ghost_faces(R, template):
    ev, run = staged(R, template)
    depth = np.zeros((13, 3))
    depth[:, 2] = np.nan
    make_outputs(run, ev, per_rank={0: {"depth": depth}})
    assert sr.validate_run(run, ev, RANKS)["ok"]


@pytest.mark.parametrize("extra", ["mesh2d_s1", "mesh2d_ucx"])
def test_validate_run_rejects_unexpected_extra_fields(R, template, extra):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={1: {"extra_var": extra}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and extra in codes(rep)


def test_validate_run_requires_depth_variable(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={1: {"drop": ("mesh2d_waterdepth",)}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and "waterdepth" in codes(rep)


def test_validate_run_rejects_wrong_crs(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, per_rank={0: {"epsg": "EPSG:4326"}})
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("crs|epsg", codes(rep))


def test_validate_run_rejects_stale_outputs_older_than_staging(R, template):
    ev, run = staged(R, template)
    out = make_outputs(run, ev)
    old = (run / "stage.json").stat().st_mtime - 3600
    for f in out.glob("DFM_0001*"):
        os.utime(f, (old, old))
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and "stale" in codes(rep)


def test_validate_run_rejects_run_staged_for_another_event(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev)
    other = make_event(R, "2026-03-08T19:00:00Z", eid="other")
    rep = sr.validate_run(run, {**ev, "start_utc": other["start_utc"], "end_utc": other["end_utc"]}, RANKS)
    assert not rep["ok"]


@pytest.mark.parametrize("dia,expect", [
    ({1: {"finish": False}}, "dia|complet|finish"),
    ({2: {"extra": "** ERROR  : Fatal error in solver\n"}}, "error"),
    ({0: {"missing": True}}, "dia"),
])
def test_validate_run_rejects_failed_rank_logs(R, template, dia, expect):
    ev, run = staged(R, template)
    make_outputs(run, ev, dia=dia)
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search(expect, codes(rep))


def test_validate_run_flags_convergence_reductions_as_warning(R, template):
    ev, run = staged(R, template)
    note = "** WARNING: No convergence in nonlinear solver at time   2440.0 (s), time step is reduced from 1.1 (s) into 0.5 (s)\n"
    make_outputs(run, ev, dia={1: {"extra": note * 3}})
    rep = sr.validate_run(run, ev, RANKS)
    assert rep["ok"] and rep["convergence_reductions"] == 3
    assert re.search("convergence", codes(rep, "warnings"))


def test_validate_run_flags_all_dry_output(R, template):
    ev, run = staged(R, template)
    dry = np.zeros((13, 3))
    dry[:, 2] = FILL
    make_outputs(run, ev, per_rank={r: {"depth": dry} for r in range(RANKS)})
    rep = sr.validate_run(run, ev, RANKS)
    assert rep["max_depth_m"] == 0.0 and re.search("dry", codes(rep, "warnings"))


def test_validate_run_checks_dia_simulation_period(R, template):
    ev, run = staged(R, template)
    make_outputs(run, ev, dia={0: {}})
    write_dia(run / "dflowfm" / "output" / "DFM_0003.dia", 10800 - 64800)
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("period|duration", codes(rep))


def test_validate_run_requires_forcing_hash_match(good):
    ev, run = good
    (run / "dflowfm" / "rainfall.bc").write_text("tampered")
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("rainfall|forcing|bc", codes(rep))


def test_validate_run_rechecks_every_rank_mdu_clock(good):
    ev, run = good
    p = run / "dflowfm" / "DFM_0002.mdu"
    p.write_text(re.sub(r"(?i)tstop\s*=\s*\S+", "tStop = 10800.0", p.read_text()))
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("tstop|mdu", codes(rep))


def test_validate_run_rejects_absolute_date_override_in_run_mdu(good):
    ev, run = good
    p = run / "dflowfm" / "DFM_0001.mdu"
    p.write_text(re.sub(r"(?im)^startdatetime\s*=.*$", "StartDateTime = 20260101000000", p.read_text()))
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("startdatetime|override", codes(rep))


def test_validate_run_checks_xml_rank_list(good):
    ev, run = good
    link = run / "dimr_config_parallel.xml"
    link.unlink()
    link.write_text('<dimrConfig><component name="DFM"><process>0 1 2</process></component></dimrConfig>')
    rep = sr.validate_run(run, ev, RANKS)
    assert not rep["ok"] and re.search("process|xml|rank", codes(rep))


def test_validate_run_mesh_identity_is_stable_and_comparable(R, template):
    ev1, run1 = staged(R, template, eid="e1")
    make_outputs(run1, ev1)
    ev2, run2 = staged(R, template, eid="e2", start="2026-03-09T01:00:00Z")
    make_outputs(run2, ev2)
    r1, r2 = sr.validate_run(run1, ev1, RANKS), sr.validate_run(run2, ev2, RANKS)
    assert r1["ok"] and r2["ok"] and r1["mesh_sha256"] == r2["mesh_sha256"]
    ev3, run3 = staged(R, template, eid="e3")
    make_outputs(run3, ev3, per_rank={0: {"shift_x": 1.0}})
    r3 = sr.validate_run(run3, ev3, RANKS, expect_mesh=r1["mesh_sha256"])
    assert not r3["ok"] and "mesh" in codes(r3)
    assert sr.validate_run(run2, ev2, RANKS, expect_mesh=r1["mesh_sha256"])["ok"]


def test_validate_run_missing_run_fails_cleanly(R):
    ev = make_event(R)
    rep = sr.validate_run(run_dir(R), ev, RANKS)
    assert not rep["ok"] and rep["errors"]



def cli_setup(dataset, make_config, ev_list):
    cfg = make_config("dataset: ..\nranks: %d\ndt_s: 900\n" % RANKS)
    R = dataset / "sr"
    (R / "rain").mkdir(exist_ok=True)
    (R / "rain" / "events.yaml").write_text(yaml.safe_dump({"version": 1, "crs": "EPSG:32140", "dt_s": 900, "events": ev_list}))
    return cfg, R


def test_cli_verify_ok_and_writes_validation(dataset, make_config):
    R = dataset / "sr"
    ev = make_event(R)
    cfg, _ = cli_setup(dataset, make_config, [ev])
    template = make_template(R / "template" / "coarse")
    run = run_dir(R)
    sr.stage_run(template, ev, run)
    make_outputs(run, ev)
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "ev1"]) == 0
    assert json.loads((run / "validation.json").read_text())["ok"] is True


def test_cli_verify_fails_on_bad_run_and_unknown_event(dataset, make_config):
    R = dataset / "sr"
    ev = make_event(R)
    cfg, _ = cli_setup(dataset, make_config, [ev])
    template = make_template(R / "template" / "coarse")
    run = run_dir(R)
    sr.stage_run(template, ev, run)
    make_outputs(run, ev, skip=(3,))
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "ev1"]) == 1
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "nope"]) == 1
    with pytest.raises(SystemExit):
        sr.main(["--config", str(cfg), "verify", "--mesh", "medium", "--event", "ev1"])


def test_cli_verify_compares_mesh_identity_across_events(dataset, make_config):
    R = dataset / "sr"
    ev1, ev2 = make_event(R, eid="e1"), make_event(R, "2026-03-09T01:00:00Z", eid="e2")
    cfg, _ = cli_setup(dataset, make_config, [ev1, ev2])
    template = make_template(R / "template" / "coarse")
    for ev, kw in ((ev1, {}), (ev2, {"per_rank": {0: {"shift_x": 1.0}}})):
        run = run_dir(R, eid=ev["id"])
        sr.stage_run(template, ev, run)
        make_outputs(run, ev, **kw)
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "e1"]) == 0
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "e2"]) == 1
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "e1"]) == 0
