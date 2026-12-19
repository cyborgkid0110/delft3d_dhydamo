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

FILL = -999


def _tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        h.update(p.relative_to(root).as_posix().encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def _make_template(root, ranks=4):
    root = Path(root)
    fm = root / "dflowfm"
    (fm / "output").mkdir(parents=True)
    (fm / "sub").mkdir()
    procs = " ".join(str(i) for i in range(ranks))
    (root / "dimr_config_parallel.xml").write_text(
        '<?xml version="1.0"?><dimrConfig xmlns="http://schemas.deltares.nl/dimr"><component name="DFM">'
        f"<library>dflowfm</library><process>{procs}</process>"
        "<mpiCommunicator>DFM_COMM_DFMWORLD</mpiCommunicator></component></dimrConfig>\n",
        encoding="utf-8",
    )
    (fm / "DFM.mdu").write_text(
        "[Geometry]\nnetFile = DFM_net.nc\n[Time]\nRefDate = 20260308\nTUnit = S\n"
        "TStart = 0\nTStop = 10800\nStartDateTime = 20260101000000\nStopDateTime = 20260101030000\n"
        "[Output]\nMapInterval = 900 0 10800\n",
        encoding="utf-8",
    )
    (fm / "DFM_net.nc").write_bytes(b"base-net")
    for r in range(ranks):
        (fm / f"DFM_{r:04d}.mdu").write_text(
            f"[GEOMETRY]\nNetFile = DFM_{r:04d}_net.nc\n[TIME]\nrefdate = 20260308\ntunit = S\n"
            "tstart = 0\ntstop = 10800\nstartdatetime = 20260101000000\nstopdatetime = 20260101030000\n"
            "[OUTPUT]\nmapinterval = 900 0 10800\n",
            encoding="utf-8",
        )
        (fm / f"DFM_{r:04d}_net.nc").write_bytes(f"net-{r}".encode())
        (fm / f"DFM_{r:04d}.cache").write_bytes(b"cache")
    for name in ("bnd.ext", "boundaryconditions.bc", "fieldFile.ini", "manning.xyz"):
        (fm / name).write_text(name, encoding="utf-8")
    (fm / "sub" / "infiltration.xyz").write_text("0 0 1\n", encoding="utf-8")
    (fm / "rainfall.bc").write_text("stale-placeholder", encoding="utf-8")
    for junk in ("DFM.dia", "partition.log", "DFM_0000_rst.nc", "DFM_interpreted_idomain_DFM.nc"):
        (fm / junk).write_text("junk", encoding="utf-8")
    (fm / "output" / "DFM_0000_map.nc").write_bytes(b"stale-map")
    return root


def _make_event(R, start="2026-03-08T18:00:00Z", hourly=(24.0, 10.0, 5.0), eid="obs_1800"):
    st = datetime.strptime(start, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    t0 = st.replace(hour=0, minute=0, second=0, microsecond=0)
    first = (st - t0).total_seconds()
    rows = [(first, hourly[0] * 24.0)] + [(first + 3600 * i, mm * 24.0) for i, mm in enumerate(hourly, 1)]
    text = (
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n[Forcing]\nname = global\n"
        "function = timeseries\ntimeInterpolation = block-To\noffset = 0.0\nfactor = 1.0\n"
        f"quantity = time\nunit = seconds since {t0:%Y-%m-%d} 00:00:00\nquantity = rainfall\nunit = mm day-1\n"
        + "".join(f"{t:.1f} {v!r}\n" for t, v in rows)
    )
    bc = Path(R) / "rain" / f"{eid}.bc"
    bc.parent.mkdir(parents=True, exist_ok=True)
    bc.write_bytes(text.encode())
    dur = 3600 * len(hourly)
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


def _write_map(path, rank, ranks, times_s, *, units, drop=(), extra_var=None, domain=None, depth=None, shift_x=0.0, epsg="EPSG:32140"):
    n = 2 * ranks
    owned = [2 * rank, 2 * rank + 1]
    ghost = [2 * rank + 2] if 2 * rank + 2 < n else [2 * rank - 1]
    faces = owned + ghost

    def nodes(g):
        return [(g, 0), (g + 1, 0), (g + 1, 1), (g, 1)]

    used = sorted({nd for g in faces for nd in nodes(g)})
    nid = {nd: k for k, nd in enumerate(used)}
    fn = np.full((len(faces), 4), FILL, dtype=np.int32)
    for f, g in enumerate(faces):
        for k, nd in enumerate(nodes(g)):
            fn[f, k] = nid[nd] + 1
    dom = np.array([g // 2 for g in faces], dtype=np.int32) if domain is None else np.asarray(domain, np.int32)
    gnr = np.array([g + 1 for g in faces], dtype=np.int32)
    nt = len(times_s)
    if depth is None:
        depth = np.array([[0.02 * t * (g + 1) for g in faces] for t in range(nt)], dtype=np.float64)
        depth[:, 2] = FILL
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("mesh2d_nNodes", len(used))
        ds.createDimension("mesh2d_nFaces", len(faces))
        ds.createDimension("mesh2d_nMax_face_nodes", 4)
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
            if name not in drop:
                ds.createVariable(name, "f8", (dim,))[:] = vals
        v = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=FILL)
        v.start_index = np.int32(1)
        v[:] = fn
        if "mesh2d_flowelem_domain" not in drop:
            ds.createVariable("mesh2d_flowelem_domain", "i4", ("mesh2d_nFaces",), fill_value=FILL)[:] = dom
        if "mesh2d_flowelem_globalnr" not in drop:
            ds.createVariable("mesh2d_flowelem_globalnr", "i4", ("mesh2d_nFaces",), fill_value=FILL)[:] = gnr
        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = units
        tv[:] = times_s
        if "mesh2d_waterdepth" not in drop:
            dv = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"), fill_value=FILL)
            dv[:] = depth
        if extra_var:
            ds.createVariable(extra_var, "f8", ("time", "mesh2d_nFaces"))[:] = 0.0


def _write_outputs(run, event, ranks=4, *, skip=(), per_rank=None, dia_extra=None, dia_finish=True, dia_dur=None):
    out = Path(run) / "dflowfm" / "output"
    out.mkdir(parents=True, exist_ok=True)
    clk = sr.clock(event)
    times = np.arange(clk["t_start"], clk["t_stop"] + 1, clk["dt_s"], dtype=float)
    units = f"seconds since {clk['start_utc'][:10]} 00:00:00 +00:00"
    for r in range(ranks):
        if r in skip:
            continue
        kw = dict((per_rank or {}).get(r, {}))
        _write_map(out / f"DFM_{r:04d}_map.nc", r, ranks, kw.pop("times", times), units=kw.pop("units", units), **kw)
        dur = event["duration_s"] if dia_dur is None else dia_dur
        extra = (dia_extra or {}).get(r, "")
        fin = "** INFO   : Computation finished at: 05:00:00, 19-12-2026\n" if dia_finish else ""
        (out / f"DFM_{r:04d}.dia").write_text(
            f"{extra}** INFO   : simulation period      (s)  :         {dur:.10f}\n{fin}",
            encoding="utf-8",
        )
    return out


def test_clock_1800_midnight_and_frame_counts(tmp_path):
    R = tmp_path / "R"
    c18 = sr.clock(_make_event(R, "2026-03-08T18:00:00Z", (10.0, 10.0, 10.0), eid="e18"))
    assert (c18["ref_date"], c18["t_start"], c18["t_stop"], c18["frames"]) == ("20260308", 64800, 75600, 13)
    assert c18["map_interval"] == "900 64800 75600"

    c23 = sr.clock(_make_event(R, "2026-03-08T23:00:00Z", (10.0, 10.0, 10.0), eid="e23"))
    assert (c23["ref_date"], c23["t_start"], c23["t_stop"], c23["frames"]) == ("20260308", 82800, 93600, 13)
    assert c23["t_stop"] > 86400 and c23["end_utc"] == "2026-03-09T02:00:00Z"

    assert sr.clock(_make_event(R, "2026-03-08T01:00:00Z", (5.0,), eid="e1h"))["frames"] == 5
    assert sr.clock(_make_event(R, "2026-03-08T01:00:00Z", (5.0, 5.0), eid="e2h"))["frames"] == 9

    for bad in ({"duration_s": True}, {"duration_s": 901}, {"start_utc": "2026-03-08T18:00:00.5Z"}, {"end_utc": "2026-03-08T22:00:00Z"}):
        with pytest.raises(sc.SrError):
            sr.clock({**_make_event(R, eid="ebad"), **bad})


def test_stage_run_concurrent_isolation_symlinks_and_guards(tmp_path):
    R = tmp_path / "R"
    tpl = _make_template(R / "template" / "coarse", ranks=4)
    before = _tree_hash(tpl)
    ev_a = _make_event(R, "2026-03-08T18:00:00Z", (20.0, 10.0), eid="ev_a")
    ev_b = _make_event(R, "2026-03-08T23:00:00Z", (5.0, 5.0, 5.0), eid="ev_b")
    run_a, run_b = R / "runs" / "coarse" / "ev_a", R / "runs" / "coarse" / "ev_b"

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda p: sr.stage_run(tpl, *p), [(ev_a, run_a), (ev_b, run_b)]))

    # Template untouched and runs isolated with private MDUs and relative symlinks.
    assert _tree_hash(tpl) == before
    assert (run_a / "dimr_config_parallel.xml").is_symlink()
    assert not os.path.isabs(os.readlink(run_a / "dflowfm" / "DFM_0000_net.nc"))
    assert not (run_a / "dflowfm" / "DFM_0001.mdu").is_symlink()
    assert "NetFile = DFM_0001_net.nc" in (run_a / "dflowfm" / "DFM_0001.mdu").read_text(encoding="utf-8")
    assert "20260101000000" not in (run_b / "dflowfm" / "DFM_0002.mdu").read_text(encoding="utf-8")
    assert "93600" in (run_b / "dflowfm" / "DFM_0002.mdu").read_text(encoding="utf-8")
    assert not any(p.suffix in (".cache", ".dia", ".log") for p in run_a.rglob("*"))
    assert not (run_a / "dflowfm" / "output").exists()

    # Docker mount resolves every relative symlink for both campaign runs and pilot runs.
    pilot = R / "checks" / "pilot" / "coarse"
    sr.stage_run(tpl, ev_b, pilot, root=R)
    for target in (run_a, pilot):
        host, cont, mode = sr.template_mount(tpl, target)
        assert (host, mode) == (tpl.resolve(), "ro")
        for link in [p for p in target.rglob("*") if p.is_symlink()]:
            rel = link.parent.relative_to(target).as_posix()
            resolved = posixpath.normpath(posixpath.join("/model", rel, os.readlink(link).replace("\\", "/")))
            assert resolved.startswith(cont + "/")
            assert (host / resolved[len(cont):].lstrip("/")).is_file()
        delft = tmp_path / "Delft3D"
        (delft / "bin").mkdir(parents=True, exist_ok=True)
        argv = eng.docker_argv(
            {"delft_root": delft, "engine_bin": delft / "bin", "image": "img:1", "ranks": 4},
            target,
            "run",
            f"sr-{target.name}",
            extra_mounts=[(host, cont, mode)],
        )
        assert f"{host}:{cont}:ro" in argv

    # Non-empty output directory and path-escaping event ID / BC path are rejected.
    (run_a / "dflowfm" / "output").mkdir(parents=True)
    (run_a / "dflowfm" / "output" / "old.nc").write_bytes(b"x")
    with pytest.raises(sc.SrError):
        sr.stage_run(tpl, ev_a, run_a)
    with pytest.raises(sc.SrError):
        sr.stage_run(tpl, {**ev_a, "id": "../escape"}, R / "runs" / "coarse" / "bad")
    with pytest.raises(sc.SrError):
        sr.stage_run(tpl, {**ev_a, "bc": "../../escape.bc"}, R / "runs" / "coarse" / "bad2")

    # Duplicate active key in a rank MDU is rejected.
    mdu = tpl / "dflowfm" / "DFM_0001.mdu"
    mdu.write_text(mdu.read_text(encoding="utf-8").replace("tstop = 10800", "tstop = 10800\nTStop = 3600"), encoding="utf-8")
    with pytest.raises(sc.SrError, match="(?i)duplicate"):
        sr.stage_run(tpl, ev_b, R / "runs" / "coarse" / "dup_key")


def test_validate_run_20_ranks_fill_ghosts_ownership_clock_and_mesh(tmp_path):
    R = tmp_path / "R"
    tpl = _make_template(R / "template" / "r20", ranks=20)
    ev = _make_event(R, "2026-03-08T23:00:00Z", (15.0, 10.0, 5.0), eid="ev_20")
    run = R / "runs" / "coarse" / "ev_20"
    sr.stage_run(tpl, ev, run)
    _write_outputs(run, ev, ranks=20)
    ok = sr.validate_run(run, ev, 20)
    assert ok["ok"], ok["errors"]
    assert ok["frames"] == 13 and ok["owned_faces"] == 40
    assert ok["times_utc"][0] == "2026-03-08T23:00:00Z" and ok["times_utc"][-1] == "2026-03-09T02:00:00Z"
    assert json.loads((run / "validation.json").read_text(encoding="utf-8"))["ok"] is True

    # 21 ranks (spurious extra map) fails.
    extra_map = run / "dflowfm" / "output" / "DFM_0020_map.nc"
    _write_map(extra_map, 0, 20, np.arange(82800, 93601, 900.0), units="seconds since 2026-03-08 00:00:00 +00:00")
    assert sr.validate_run(run, ev, 20)["ok"] is False
    extra_map.unlink()

    # 19 ranks (missing rank 19) fails.
    (run / "dflowfm" / "output" / "DFM_0019_map.nc").unlink()
    assert sr.validate_run(run, ev, 20)["ok"] is False

    # Small 4-rank scenarios: finite fill on owned vs ghost, duplicated owner, extra field, stale output, bad DIA, mesh drift.
    tpl4 = _make_template(R / "template" / "r4", ranks=4)
    for tag, kw in (
        ("owned_fill", {"per_rank": {1: {"depth": np.array([[0.1, FILL, FILL] for _ in range(13)])}}}),
        ("dup_owner", {"per_rank": {1: {"domain": [1, 1, 1]}}}),
        ("missing_coord", {"per_rank": {2: {"drop": ("mesh2d_node_x",)}}}),
        ("extra_field", {"per_rank": {0: {"extra_var": "mesh2d_s1"}}}),
        ("shifted_rank", {"per_rank": {3: {"times": np.arange(82800, 93601, 900.0) + 900}}}),
        ("dia_error", {"dia_extra": {2: "** ERROR  : solver diverged\n"}}),
        ("dia_incomplete", {"dia_finish": False}),
        ("dia_period", {"dia_dur": 3600.0}),
    ):
        rdir = R / "runs" / "coarse" / f"bad_{tag}"
        sr.stage_run(tpl4, ev, rdir)
        _write_outputs(rdir, ev, ranks=4, **kw)
        assert sr.validate_run(rdir, ev, 4)["ok"] is False, tag

    # Ghost NaN + tiny negative noise within tolerance passes; stricter tol_m=0 rejects.
    r_ghost = R / "runs" / "coarse" / "ghost_ok"
    sr.stage_run(tpl4, ev, r_ghost)
    d = np.full((13, 3), 0.25)
    d[3, 0] = -1e-9
    d[:, 2] = np.nan
    _write_outputs(r_ghost, ev, ranks=4, per_rank={0: {"depth": d}})
    rep_g = sr.validate_run(r_ghost, ev, 4)
    assert rep_g["ok"], rep_g["errors"]
    assert sr.validate_run(r_ghost, ev, 4, tol_m=0.0)["ok"] is False

    # Mesh identity mismatch caught.
    r_shift = R / "runs" / "coarse" / "mesh_shift"
    sr.stage_run(tpl4, ev, r_shift)
    _write_outputs(r_shift, ev, ranks=4, per_rank={0: {"shift_x": 2.0}})
    assert sr.validate_run(r_shift, ev, 4, expect_mesh=rep_g["mesh_sha256"])["ok"] is False


def test_cli_verify_registry_and_stale_output(tmp_path):
    ds = tmp_path / "dataset"
    R = ds / "sr"
    (R / "rain").mkdir(parents=True)
    cfg = R / "config.yaml"
    cfg.write_text("dataset: ..\nranks: 4\ndt_s: 900\n", encoding="utf-8")
    ev1 = _make_event(R, "2026-03-08T18:00:00Z", (10.0, 10.0), eid="ev_cli_1")
    ev2 = _make_event(R, "2026-03-09T23:00:00Z", (10.0, 10.0, 10.0), eid="ev_cli_2")
    (R / "rain" / "events.yaml").write_text(
        yaml.safe_dump({"version": 1, "crs": "EPSG:32140", "dt_s": 900, "events": [ev1, ev2]}),
        encoding="utf-8",
    )
    tpl = _make_template(R / "template" / "coarse", ranks=4)
    run1, run2 = R / "runs" / "coarse" / ev1["id"], R / "runs" / "coarse" / ev2["id"]
    sr.stage_run(tpl, ev1, run1)
    _write_outputs(run1, ev1, ranks=4)
    sr.stage_run(tpl, ev2, run2)
    out2 = _write_outputs(run2, ev2, ranks=4)

    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", ev1["id"]]) == 0
    assert (R / "checks" / "mesh_identity_coarse.json").is_file()
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", ev2["id"]]) == 0

    # Backdating rank 0 map before stage.json must fail as stale output.
    old = (run2 / "stage.json").stat().st_mtime - 600
    os.utime(out2 / "DFM_0000_map.nc", (old, old))
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", ev2["id"]]) == 1
    assert sr.main(["--config", str(cfg), "verify", "--mesh", "coarse", "--event", "../escape"]) == 1
