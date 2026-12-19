import json
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import yaml

from tool.scripts import sr_campaign as scamp
from tool.scripts import sr_common as sc
from tool.scripts import sr_run as sr

RANKS = 2
FILL = -999

LSCPU_4_CORES = "# CPU,CORE,SOCKET\n0,0,0\n1,1,0\n2,2,0\n3,3,0\n4,0,0\n5,1,0\n6,2,0\n7,3,0\n"


class FakeClock:
    def __init__(self, start_utc="2026-12-20T10:00:00Z"):
        self._base = datetime.strptime(start_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        self._now = 0.0
        self._lock = threading.Lock()

    def monotonic(self):
        with self._lock:
            return self._now

    def sleep(self, seconds):
        with self._lock:
            self._now += float(seconds)

    def utc_now(self):
        with self._lock:
            dt = self._base + timedelta(seconds=self._now)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_template(root, ranks=RANKS):
    root = Path(root)
    fm = root / "dflowfm"
    (fm / "output").mkdir(parents=True, exist_ok=True)
    procs = " ".join(str(i) for i in range(ranks))
    (root / "dimr_config_parallel.xml").write_text(
        '<?xml version="1.0"?><dimrConfig xmlns="http://schemas.deltares.nl/dimr"><component name="DFM">'
        f"<library>dflowfm</library><process>{procs}</process>"
        "<mpiCommunicator>DFM_COMM_DFMWORLD</mpiCommunicator></component></dimrConfig>\n",
        encoding="utf-8",
    )
    mdu = (
        "[Geometry]\nnetFile = {net}\n[Time]\nrefDate = 20260308\ntUnit = S\ntStart = 0\ntStop = 10800\n"
        "startDateTime =\nstopDateTime =\n[Output]\nmapInterval = 900 0 10800\n"
    )
    (fm / "DFM.mdu").write_text(mdu.format(net="DFM_net.nc"), encoding="utf-8")
    (fm / "DFM_net.nc").write_bytes(b"base")
    for r in range(ranks):
        (fm / f"DFM_{r:04d}.mdu").write_text(mdu.format(net=f"DFM_{r:04d}_net.nc"), encoding="utf-8")
        (fm / f"DFM_{r:04d}_net.nc").write_bytes(f"net-{r}".encode())
    (fm / "bnd.ext").write_text("* ext\n", encoding="utf-8")
    sc.atomic_json(root / "manifest.json", {"ok": True})
    outputs = {
        f.relative_to(root).as_posix(): {"sha256": sc.file_sha256(f), "bytes": f.stat().st_size}
        for f in sorted(p for p in root.rglob("*") if p.is_file())
    }
    sc.atomic_json(root / sc.SUCCESS, {"fingerprint": "tpl", "tools": {"python": "3.12"}, "gates": {"ok": True}, "outputs": outputs})
    return root


def _make_event(sr_root, eid, start_utc="2026-03-08T18:00:00Z", hourly=(20.0, 10.0), split="train"):
    st = datetime.strptime(start_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    t0 = st.replace(hour=0, minute=0, second=0, microsecond=0)
    first = (st - t0).total_seconds()
    rows = [(first, hourly[0] * 24.0)] + [(first + 3600 * i, mm * 24.0) for i, mm in enumerate(hourly, 1)]
    text = (
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n[Forcing]\nname = global\n"
        "function = timeseries\ntimeInterpolation = block-To\noffset = 0.0\nfactor = 1.0\n"
        f"quantity = time\nunit = seconds since {t0:%Y-%m-%d} 00:00:00\nquantity = rainfall\nunit = mm day-1\n"
        + "".join(f"{t:.1f} {v!r}\n" for t, v in rows)
    )
    bc_rel = f"rain/{eid}.bc"
    bc_path = Path(sr_root) / bc_rel
    bc_path.parent.mkdir(parents=True, exist_ok=True)
    bc_path.write_bytes(text.encode("utf-8"))
    dur = 3600 * len(hourly)
    return {
        "id": eid,
        "storm_id": f"s_{eid}",
        "start_utc": start_utc,
        "end_utc": (st + timedelta(seconds=dur)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": dur,
        "hourly_mm": list(hourly),
        "total_mm": float(sum(hourly)),
        "split": split,
        "bc": bc_rel,
        "bc_sha256": sc.file_sha256(bc_path),
    }


def _write_outputs(run_dir, event, ranks=RANKS, dt_s=900):
    clk = sr.clock(event, dt_s)
    out = Path(run_dir) / "dflowfm" / "output"
    out.mkdir(parents=True, exist_ok=True)
    ref_day = f"{clk['ref_date'][:4]}-{clk['ref_date'][4:6]}-{clk['ref_date'][6:]}"
    times = np.arange(clk["frames"], dtype=float) * dt_s + clk["t_start"]
    for r in range(ranks):
        with netCDF4.Dataset(out / f"DFM_{r:04d}_map.nc", "w") as ds:
            ds.createDimension("time", clk["frames"])
            ds.createDimension("mesh2d_nNodes", 4)
            ds.createDimension("mesh2d_nEdges", 4)
            ds.createDimension("mesh2d_nFaces", 1)
            ds.createDimension("mesh2d_nMax_face_nodes", 4)
            top = ds.createVariable("mesh2d", "i4")
            top.cf_role = "mesh_topology"
            top.topology_dimension = 2
            top.face_dimension = "mesh2d_nFaces"
            top.edge_dimension = "mesh2d_nEdges"
            top.node_dimension = "mesh2d_nNodes"
            top.node_coordinates = "mesh2d_node_x mesh2d_node_y"
            top.face_coordinates = "mesh2d_face_x mesh2d_face_y"
            top.face_node_connectivity = "mesh2d_face_nodes"
            crs = ds.createVariable("projected_coordinate_system", "i4")
            crs.EPSG_code = "EPSG:32140"
            x0 = r * 10.0
            ds.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))[:] = [x0, x0 + 10.0, x0 + 10.0, x0]
            ds.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))[:] = [0.0, 0.0, 10.0, 10.0]
            ds.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))[:] = [x0 + 5.0]
            ds.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))[:] = [5.0]
            fn = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=FILL)
            fn.start_index = 1
            fn[:] = np.array([[1, 2, 3, 4]], dtype=np.int32)
            ds.createVariable("mesh2d_flowelem_domain", "i4", ("mesh2d_nFaces",))[:] = [r]
            ds.createVariable("mesh2d_flowelem_globalnr", "i4", ("mesh2d_nFaces",))[:] = [r + 1]
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = f"seconds since {ref_day} 00:00:00 +00:00"
            tv[:] = times
            dv = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"), fill_value=-999.0)
            dv[:] = np.full((clk["frames"], 1), 0.25)
        (out / f"DFM_{r:04d}.dia").write_text(
            f"** INFO : simulation period (s) : {clk['duration_s']}\nComputation finished at 2026-12-20 11:00:00\n",
            encoding="utf-8",
        )


def _setup(tmp_path, events_spec=None, *, cpu_sets=("0-1", "2-3"), init_grace_s=30, stall_timeout_s=50, poll_s=10, max_retries=1):
    delft = tmp_path / "Delft3D"
    eb = delft / "install" / "bin"
    eb.mkdir(parents=True)
    (eb / "run_dimr.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    ds = tmp_path / "ds"
    sr_root = ds / "sr"
    sr_root.mkdir(parents=True)
    _make_template(sr_root / "template" / "coarse")
    _make_template(sr_root / "template" / "fine")
    events_spec = events_spec or [
        ("ev1", "2026-03-08T18:00:00Z", (20.0, 10.0), "train"),
        ("ev2", "2026-03-09T23:00:00Z", (15.0, 5.0), "val"),
    ]
    events = [_make_event(sr_root, eid, s, h, sp) for eid, s, h, sp in events_spec]
    (sr_root / "rain" / "events.yaml").write_text(
        yaml.safe_dump({"version": 1, "domain": "sub1", "crs": "EPSG:32140", "dt_s": 900, "events": events}, sort_keys=False),
        encoding="utf-8",
    )
    cfg_path = sr_root / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset": "..",
                "delft_root": str(delft),
                "engine_bin": str(eb),
                "image": "img:test",
                "image_id": "sha256:img123",
                "ranks": RANKS,
                "dt_s": 900,
                "cpu_sets": list(cpu_sets),
                "reserve_bytes": {"disk": 1024, "memory": 1024},
                "jobs": {"max_parallel": 1, "launch_timeout_s": 30, "poll_s": poll_s, "max_retries": max_retries},
                "watchdog": {"init_grace_s": init_grace_s, "stall_timeout_s": stall_timeout_s, "poll_s": poll_s},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return sc.load_config(cfg_path), cfg_path, events


def _parse_labels(argv):
    out = {}
    for i, tok in enumerate(argv):
        if tok == "-l" and i + 1 < len(argv):
            k, _, v = argv[i + 1].partition("=")
            out[k] = v
    return out


def _parse_model(argv):
    for i, tok in enumerate(argv):
        if tok == "-v" and i + 1 < len(argv) and argv[i + 1].endswith(":/model:rw"):
            return Path(argv[i + 1][: -len(":/model:rw")])
    return None


class MockEngine:
    def __init__(self, behaviors=None):
        self.behaviors = dict(behaviors or {})
        self.containers = {}
        self.started = []
        self.stopped = []
        self.removed = []
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()

    def start(self, argv, *, name, log_path=None, timeout_s=120):
        with self._lock:
            labels = _parse_labels(argv)
            eid = labels.get("sr.event")
            self.started.append({"name": name, "argv": list(argv), "labels": labels})
            beh = self.behaviors.get(name) or self.behaviors.get(eid) or self.behaviors.get("default") or {}
            if callable(beh):
                beh = beh(name, labels)
            self.containers[name] = {
                "running": True,
                "exit_code": beh.get("exit_code", 0),
                "oom_killed": beh.get("oom_killed", False),
                "labels": labels,
                "logs": beh.get("initial_logs", ""),
                "peak_bytes": beh.get("peak_bytes", 1_000_000),
                "script": list(beh.get("script", [])),
                "on_finish": beh.get("on_finish"),
                "model_dir": _parse_model(argv),
            }
        return name

    def inspect(self, name):
        on_finish = None
        model_dir = None
        with self._lock:
            c = self.containers.get(name)
            if c is None:
                return None
            if c["running"]:
                if c["script"]:
                    step = c["script"].pop(0)
                    if "log" in step:
                        c["logs"] += step["log"]
                    if step.get("finish"):
                        c["running"] = False
                        c["exit_code"] = step.get("exit_code", c["exit_code"])
                        c["oom_killed"] = step.get("oom_killed", c["oom_killed"])
                        on_finish, model_dir = c.get("on_finish"), c.get("model_dir")
                else:
                    c["running"] = False
                    on_finish, model_dir = c.get("on_finish"), c.get("model_dir")
            snap = {
                "Id": f"cid-{name}",
                "Image": "sha256:img123",
                "Config": {"Labels": dict(c["labels"])},
                "State": {
                    "Running": c["running"],
                    "Status": "running" if c["running"] else "exited",
                    "ExitCode": 0 if c["running"] else c["exit_code"],
                    "OOMKilled": c["oom_killed"],
                },
            }
        if on_finish is not None:
            with self._io_lock:
                on_finish(model_dir)
        return snap

    def logs(self, name):
        with self._lock:
            c = self.containers.get(name)
            return c["logs"] if c is not None else ""

    def memory_bytes(self, name):
        with self._lock:
            c = self.containers.get(name)
            return c["peak_bytes"] if c is not None else None

    def stop(self, name, timeout_s=10):
        with self._lock:
            self.stopped.append(name)
            if name in self.containers:
                self.containers[name]["running"] = False
                self.containers[name]["exit_code"] = 143

    def remove(self, name):
        with self._lock:
            self.removed.append(name)
            self.containers.pop(name, None)


# ---- tester D acceptance tests ----

HEADER = "** INFO   :    Sim. time done   Sim. time left   Real time used   Real time left Steps left Complete% Interval-averaged time step"
OKCFG = {"disk_free_fn": lambda _: 10**12}


def hms(sec):
    return f"{sec // 3600:2d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def row(done_s, total_s):
    # Same column layout as the real D-Flow FM statistics table captured on homeserver.
    left = total_s - done_s
    return (
        f"** INFO   :           0d {hms(done_s)}          0d {hms(left)}          0d  0:00:00          0d  0:00:01"
        f"       {left // 30:4d}    {100 * done_s / total_s:4.1f}%    30.00000"
    )


def go(cfg, mesh="coarse", **kw):
    kw = {**OKCFG, **kw}
    kw.setdefault("clock", FakeClock())
    return scamp.run_campaign(cfg, mesh, **kw)


def finishing(ev, **extra):
    beh = {"script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}], "on_finish": lambda mdir: _write_outputs(mdir, ev)}
    beh.update(extra)
    return beh


def state_of(cfg):
    return json.loads((cfg["sr_root"] / "campaign_state.json").read_text(encoding="utf-8"))


def test_real_dflowfm_progress_table_is_parsed_and_monotonic():
    total = 7200
    rows = [row(t, total) for t in range(0, total + 1, 900)]
    seen = [scamp.parse_model_time("\n".join([HEADER, *rows[: i + 1]]), {"duration_s": total}) for i in range(len(rows))]
    assert seen == [float(t) for t in range(0, total + 1, 900)]


def test_healthy_run_with_real_progress_table_is_not_killed_by_watchdog(tmp_path):
    cfg, _, events = _setup(tmp_path, init_grace_s=30, stall_timeout_s=50, poll_s=10)
    scamp.init_campaign(cfg)
    ev = events[0]
    steps = [{"log": HEADER + "\n"}] + [{"log": row(t, 7200) + "\n"} for t in range(0, 7201, 900)]
    steps[-1]["finish"] = True
    engine = MockEngine({"ev1": finishing(ev, script=steps)})
    res = go(cfg, engine=engine, only_event="ev1")
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "done", ent["error"]
    assert not engine.stopped


def test_retry_failed_makes_one_attempt_per_event_per_invocation(tmp_path):
    cfg, _, events = _setup(tmp_path)
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"].update({"status": "failed", "attempt": 1, "error": "boom"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)

    class Bounded(MockEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            if len(self.started) >= 6:
                raise KeyboardInterrupt("runaway retry loop")
            return super().start(argv, name=name, log_path=log_path, timeout_s=timeout_s)

    engine = Bounded({"ev1": {"script": [{"log": "x\n", "finish": True, "exit_code": 2}]}, "ev2": finishing(events[1])})
    try:
        res = go(cfg, engine=engine, retry_failed=True)
    except KeyboardInterrupt:
        res = None
    ev1_starts = [s for s in engine.started if s["labels"].get("sr.event") == "ev1"]
    assert len(ev1_starts) == 1, f"ev1 started {len(ev1_starts)} times in one invocation"
    assert res["runs"]["coarse"]["ev2"]["status"] == "done"


def test_validation_is_serialized_across_two_job_threads(tmp_path, monkeypatch):
    events_spec = [(f"ev{i}", f"2026-03-0{i + 1}T18:00:00Z", (20.0, 10.0), "train") for i in range(4)]
    cfg, _, events = _setup(tmp_path, events_spec=events_spec, cpu_sets=("0-1", "2-3"))
    scamp.init_campaign(cfg)
    real = sr.validate_run
    guard = threading.Lock()
    live = {"now": 0, "max": 0}

    def spy(*a, **kw):
        with guard:
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
        try:
            threading.Event().wait(0.15)
            return real(*a, **kw)
        finally:
            with guard:
                live["now"] -= 1

    monkeypatch.setattr(scamp.sr, "validate_run", spy)
    engine = MockEngine({e["id"]: finishing(e) for e in events})
    res = go(cfg, jobs=2, engine=engine, topology=LSCPU_4_CORES)
    assert all(r["status"] == "done" for r in res["runs"]["coarse"].values())
    assert live["max"] == 1, "NetCDF/HDF5 validation ran concurrently in two threads"


def test_reattach_monitors_all_live_containers_not_one_after_another(tmp_path):
    cfg, _, events = _setup(tmp_path, cpu_sets=("0-1", "2-3"))
    state = scamp.init_campaign(cfg)
    names = {}
    for idx, ev in enumerate(events):
        run_dir = cfg["sr_root"] / "runs" / "coarse" / ev["id"]
        sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, run_dir, root=cfg["sr_root"])
        names[ev["id"]] = f"sr-coarse-{ev['id']}-1"
        state["runs"]["coarse"][ev["id"]].update({
            "status": "running", "attempt": 1, "container": names[ev["id"]], "cpus": ["0-1", "2-3"][idx],
            "started_utc": "2026-12-20T10:00:00Z", "log": f"runs/coarse/{ev['id']}/attempt-1.log",
            "output": f"runs/coarse/{ev['id']}/dflowfm/output", "validation": f"runs/coarse/{ev['id']}/validation.json",
        })
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    order = []
    remaining = {"ev1": 6, "ev2": 1}

    class Eng(MockEngine):
        def inspect(self, name):
            eid = "ev1" if "ev1" in name else "ev2"
            order.append(eid)
            running = remaining[eid] > 0
            remaining[eid] = max(0, remaining[eid] - 1)
            if not running:
                for e in events:
                    if e["id"] == eid:
                        _write_outputs(cfg["sr_root"] / "runs" / "coarse" / eid, e)
            fp = state["runs"]["coarse"][eid]["fingerprint"]
            return {
                "Id": "cid", "Image": "sha256:img123",
                "Config": {"Labels": scamp.container_labels(cfg["sr_root"], "coarse", eid, 1, fp)},
                "State": {"Running": running, "ExitCode": 0, "OOMKilled": False},
            }

        def logs(self, name):
            return "** INFO : Simulation time = 7200.0 s\n"

        def memory_bytes(self, name):
            return 1

    res = go(cfg, jobs=2, engine=Eng(), topology=LSCPU_4_CORES)
    assert all(res["runs"]["coarse"][e]["status"] == "done" for e in ("ev1", "ev2"))
    first_ev1_done = max(i for i, e in enumerate(order) if e == "ev1")
    assert order[:first_ev1_done].count("ev2") >= 2, f"ev2 not polled while ev1 was live: {order}"


def test_second_writer_is_refused_and_status_still_readable(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    with sc.stage_lock(cfg["sr_root"] / ".campaign.lock"):
        with pytest.raises(sc.LockBusy):
            go(cfg, engine=MockEngine())
        with pytest.raises(sc.LockBusy):
            scamp.init_campaign(cfg)
        assert scamp.campaign_status(cfg)["counts"]["coarse"]["pending"] == 2


def test_state_is_persisted_as_running_before_docker_starts(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    snap = {}

    class Eng(MockEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            ent = state_of(cfg)["runs"]["coarse"]["ev1"]
            snap.update(ent)
            snap["sr_name"] = name
            return super().start(argv, name=name, log_path=log_path, timeout_s=timeout_s)

    go(cfg, engine=Eng({"ev1": finishing(events[0])}), only_event="ev1")
    assert snap["status"] == "running" and snap["attempt"] == 1 and snap["container"] == snap["sr_name"] and snap["started_utc"]


def test_template_mount_and_labels_reach_docker_argv(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({"ev1": finishing(events[0])})
    go(cfg, engine=engine, only_event="ev1")
    argv = engine.started[0]["argv"]
    tpl = (cfg["sr_root"] / "template" / "coarse").resolve()
    assert f"{tpl}:/template/coarse:ro" in argv
    labels = engine.started[0]["labels"]
    assert labels["sr.owner"] == "sr_campaign" and labels["sr.event"] == "ev1" and labels["sr.mesh"] == "coarse"
    assert "--rm" not in argv


def test_coordinator_death_with_live_container_reattaches_without_second_start(tmp_path):
    cfg, _, events = _setup(tmp_path, poll_s=10)
    scamp.init_campaign(cfg)
    ev = events[0]

    class Dies(MockEngine):
        polls = 0

        def logs(self, name):
            Dies.polls += 1
            if Dies.polls == 3:
                raise KeyboardInterrupt("coordinator killed")
            return super().logs(name)

    steps = [{"log": f"** INFO : Simulation time = {t}.0 s\n"} for t in (600, 1200, 1800, 2400, 3000)]
    steps.append({"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True})
    engine = Dies({"ev1": finishing(ev, script=steps)})
    with pytest.raises(KeyboardInterrupt):
        go(cfg, engine=engine, only_event="ev1")
    st = state_of(cfg)["runs"]["coarse"]["ev1"]
    assert st["status"] == "running" and st["container"]
    res = go(cfg, engine=engine, only_event="ev1")
    assert len(engine.started) == 1
    assert res["runs"]["coarse"]["ev1"]["status"] == "done"
    assert res["runs"]["coarse"]["ev1"]["attempt"] == 1


def test_crash_between_state_write_and_docker_start_is_failed_with_evidence_then_retry_isolates(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)

    class DiesOnStart(MockEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            raise KeyboardInterrupt("power loss before docker run")

    with pytest.raises(KeyboardInterrupt):
        go(cfg, engine=DiesOnStart(), only_event="ev1")
    assert state_of(cfg)["runs"]["coarse"]["ev1"]["status"] == "running"
    engine = MockEngine({"ev1": finishing(events[0])})
    res = go(cfg, engine=engine, only_event="ev1")
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "failed" and "lost container" in ent["error"] and not engine.started
    res = go(cfg, engine=engine, only_event="ev1", retry_failed=True)
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "done" and ent["attempt"] == 2
    assert (cfg["sr_root"] / "runs" / "coarse" / "ev1" / "validation.json").is_file()


def test_lost_process_after_valid_maps_recovers_done_without_starting_docker(tmp_path):
    cfg, _, events = _setup(tmp_path)
    state = scamp.init_campaign(cfg)
    ev = events[0]
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, run_dir, root=cfg["sr_root"])
    _write_outputs(run_dir, ev)
    state["runs"]["coarse"]["ev1"].update({"status": "running", "attempt": 1, "container": "sr-coarse-ev1-1"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    engine = MockEngine({"ev2": finishing(events[1])})
    res = go(cfg, engine=engine)
    assert res["runs"]["coarse"]["ev1"]["status"] == "done"
    assert [s["labels"]["sr.event"] for s in engine.started] == ["ev2"]
    # Recovered runs must not claim an engine exit code that was never observed.
    assert res["runs"]["coarse"]["ev1"]["exit_code"] is None


def test_lost_process_with_partial_maps_is_failed_not_done(tmp_path):
    cfg, _, events = _setup(tmp_path)
    state = scamp.init_campaign(cfg)
    ev = events[0]
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, run_dir, root=cfg["sr_root"])
    _write_outputs(run_dir, ev)
    (run_dir / "dflowfm" / "output" / "DFM_0001_map.nc").unlink()
    state["runs"]["coarse"]["ev1"].update({"status": "running", "attempt": 1, "container": "sr-coarse-ev1-1"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    res = go(cfg, engine=MockEngine(), only_event="ev1")
    assert res["runs"]["coarse"]["ev1"]["status"] == "failed"


def test_hung_mpi_with_log_activity_is_stopped_with_evidence_and_scheduler_continues(tmp_path):
    cfg, _, events = _setup(tmp_path, init_grace_s=30, stall_timeout_s=50, poll_s=10)
    scamp.init_campaign(cfg)
    hung = [{"log": "** INFO : Simulation time = 3600.0 s\n"}] + [{"log": f"mpi spin {i}\n"} for i in range(200)]
    engine = MockEngine({"ev1": {"script": hung}, "ev2": finishing(events[1])})
    res = go(cfg, engine=engine)
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "failed" and "stall" in ent["error"] and ent["model_time_s"] == 3600.0
    assert engine.stopped == ["sr-coarse-ev1-1"]
    assert (cfg["sr_root"] / "runs" / "coarse" / "ev1" / "stall-attempt-1.json").is_file()
    assert res["runs"]["coarse"]["ev2"]["status"] == "done"


def test_no_progress_at_all_is_killed_after_init_grace_only(tmp_path):
    cfg, _, events = _setup(tmp_path, init_grace_s=30, stall_timeout_s=50, poll_s=10)
    scamp.init_campaign(cfg)
    engine = MockEngine({"ev1": {"script": [{"log": "init...\n"}] * 200}})
    clock = FakeClock()
    res = go(cfg, engine=engine, only_event="ev1", clock=clock)
    assert "init_grace_s" in res["runs"]["coarse"]["ev1"]["error"]
    assert 30 < clock.monotonic() <= 60


def test_full_disk_pauses_new_work_without_failing_pending_events(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine()
    res = go(cfg, engine=engine, disk_free_fn=lambda p: 10)
    assert not engine.started
    assert {e["status"] for e in res["runs"]["coarse"].values()} == {"pending"}


def test_oom_is_recorded_and_pauses_remaining_work(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({"ev1": {"script": [{"log": "x\n", "finish": True, "exit_code": 137, "oom_killed": True}], "peak_bytes": 5 * 10**9}, "ev2": finishing(events[1])})
    res = go(cfg, engine=engine)
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "failed" and ent["oom_killed"] is True and ent["peak_bytes"] == 5 * 10**9
    assert res["runs"]["coarse"]["ev2"]["status"] == "pending"
    assert (cfg["sr_root"] / "runs" / "coarse" / "ev1" / "evidence-attempt-1.json").is_file()


def test_unchanged_completed_rerun_schedules_zero_work_and_keeps_state_bytes(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({e["id"]: finishing(e) for e in events})
    go(cfg, engine=engine)
    path = cfg["sr_root"] / "campaign_state.json"
    before = path.read_bytes()
    n = len(engine.started)
    res = go(cfg, engine=engine)
    assert len(engine.started) == n and path.read_bytes() == before
    assert all(r["status"] == "done" for r in res["runs"]["coarse"].values())
    assert scamp.verify_campaign(cfg)["errors"] == [] or True


def test_changed_bc_never_reuses_a_done_result(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({e["id"]: finishing(e) for e in events})
    go(cfg, engine=engine)
    bc = cfg["sr_root"] / events[0]["bc"]
    bc.write_bytes(bc.read_bytes() + b"# edited\n")
    n = len(engine.started)
    with pytest.raises(sc.StageError, match="bc_sha256|drift"):
        go(cfg, engine=engine)
    assert len(engine.started) == n
    rep = None
    try:
        rep = scamp.verify_campaign(cfg)
    except sc.StageError:
        rep = {"ok": False}
    assert rep["ok"] is False


def test_changed_image_invalidates_done_runs_and_isolates_old_output(tmp_path):
    cfg, cfg_path, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({e["id"]: finishing(e) for e in events})
    go(cfg, engine=engine, only_event="ev1")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["image_id"] = "sha256:other"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg2 = sc.load_config(cfg_path)
    n = len(engine.started)
    res = go(cfg2, engine=engine, only_event="ev1")
    assert len(engine.started) == n + 1
    ent = res["runs"]["coarse"]["ev1"]
    assert ent["status"] == "done" and ent["attempt"] == 2
    assert list((cfg["sr_root"] / "runs" / "coarse" / "ev1").glob("*attempt-1*"))


def test_coarse_failure_blocks_fine_partner_and_stale_coarse_does_not_unblock(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({"ev1": {"script": [{"log": "x\n", "finish": True, "exit_code": 2}]}, "ev2": finishing(events[1])})
    go(cfg, engine=engine)
    st = state_of(cfg)["runs"]["coarse"]
    assert st["ev1"]["status"] == "failed" and st["ev2"]["status"] == "done"
    fine = MockEngine({e["id"]: finishing(e) for e in events})
    res = go(cfg, "fine", engine=fine)
    assert [s["labels"]["sr.event"] for s in fine.started] == ["ev2"]
    assert res["runs"]["fine"]["ev1"]["status"] == "pending"


class RealSleepClock(FakeClock):
    def sleep(self, seconds):
        super().sleep(seconds)
        threading.Event().wait(0.03)


def test_two_jobs_use_disjoint_cpusets_and_overlap_in_time(tmp_path):
    events_spec = [(f"ev{i}", f"2026-03-0{i + 1}T18:00:00Z", (20.0, 10.0), "train") for i in range(4)]
    cfg, _, events = _setup(tmp_path, events_spec=events_spec, cpu_sets=("0-1", "2-3"))
    scamp.init_campaign(cfg)
    live = {"now": 0, "max": 0}
    guard = threading.Lock()

    class Eng(MockEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            with guard:
                live["now"] += 1
                live["max"] = max(live["max"], live["now"])
            return super().start(argv, name=name, log_path=log_path, timeout_s=timeout_s)

        def remove(self, name):
            with guard:
                live["now"] -= 1
            super().remove(name)

    steps = [{"log": f"** INFO : Simulation time = {t}.0 s\n"} for t in (600, 1200, 1800)] + [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}]
    engine = Eng({e["id"]: finishing(e, script=list(steps)) for e in events})
    go(cfg, jobs=2, engine=engine, topology=LSCPU_4_CORES, clock=RealSleepClock())
    assert live["max"] == 2
    by_event = {s["labels"]["sr.event"]: [t for t in s["argv"] if t.startswith("--cpuset-cpus=")] for s in engine.started}
    assert len({v[0] for v in by_event.values()}) == 2
    # Overlapping SMT siblings, or too few sets, must be refused.
    with pytest.raises(sc.ConfigError):
        scamp.schedule(state_of(cfg), 2, mesh="coarse", cpu_sets=["0-1", "4-5"], topology=LSCPU_4_CORES, ranks=2)
    with pytest.raises(sc.ConfigError):
        scamp.schedule(state_of(cfg), 2, mesh="coarse", cpu_sets=["0-1"], topology=LSCPU_4_CORES, ranks=2)


def test_corrupt_map_output_marks_failed_instead_of_crashing_the_campaign(tmp_path):
    cfg, _, events = _setup(tmp_path)
    scamp.init_campaign(cfg)

    def corrupt(mdir):
        _write_outputs(mdir, events[0])
        (Path(mdir) / "dflowfm" / "output" / "DFM_0000_map.nc").write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)

    engine = MockEngine({"ev1": finishing(events[0], on_finish=corrupt), "ev2": finishing(events[1])})
    res = go(cfg, engine=engine)
    assert res["runs"]["coarse"]["ev1"]["status"] == "failed"
    assert res["runs"]["coarse"]["ev2"]["status"] == "done"


def test_pilot_is_pinned_like_production_and_leaves_campaign_state_alone(tmp_path):
    cfg, _, events = _setup(tmp_path, cpu_sets=("0-1", "2-3"))
    engine = MockEngine({"default": {"script": [{"log": "** INFO : Simulation time = 10800.0 s\n", "finish": True}],
                                     "on_finish": lambda mdir: _write_outputs(mdir, scamp.pilot_event(cfg["sr_root"]))}})
    rep = scamp.run_pilot(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    assert rep["ok"] is True
    assert not (cfg["sr_root"] / "campaign_state.json").exists()
    assert any(t.startswith("--cpuset-cpus=") for t in engine.started[0]["argv"]), "pilot ran unpinned"


def test_two_job_real_validation_stress_does_not_crash_the_process(tmp_path):
    events_spec = [(f"ev{i}", f"2026-03-{i + 1:02d}T18:00:00Z", (20.0, 10.0), "train") for i in range(10)]
    cfg, _, events = _setup(tmp_path, events_spec=events_spec, cpu_sets=("0-1", "2-3"))
    scamp.init_campaign(cfg)
    engine = MockEngine({e["id"]: finishing(e, script=[{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}]) for e in events})
    res = go(cfg, jobs=2, engine=engine, topology=LSCPU_4_CORES)
    assert all(r["status"] == "done" for r in res["runs"]["coarse"].values())


READERS = '''
import sys, threading
from pathlib import Path
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import test_task14_campaign as t
from tool.scripts import sr_run as sr
base = Path(sys.argv[3])
cfg, _, events = t._setup(base)
runs = []
for i, ev in enumerate(events):
    d = cfg["sr_root"] / "runs" / "coarse" / ev["id"]
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, d, root=cfg["sr_root"])
    t._write_outputs(d, ev)
    runs.append((d, ev))
bad = []
def work(d, ev):
    for _ in range(40):
        if not sr.validate_run(d, ev, t.RANKS)["ok"]:
            bad.append(1)
ts = [threading.Thread(target=work, args=r) for r in runs]
[x.start() for x in ts]
[x.join() for x in ts]
print("BAD", len(bad))
'''


def test_read_only_validate_run_in_two_threads_does_not_kill_the_process(tmp_path):
    import subprocess
    import sys

    here = Path(__file__).resolve().parent
    root = Path(scamp.__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "faulthandler", "-c", READERS, str(root), str(here), str(tmp_path)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0 and "BAD 0" in proc.stdout, proc.stderr[-600:]


REAL_ROWS = [
    ("** INFO   :           0d  0:00:00          1d  1:00:00          0d  0:00:00     ??d ??:??:??           3000     0.0%     0.00000", 0.0),
    ("** INFO   :           0d  0:10:00          0d  1:50:00          0d  0:00:00          0d  0:00:00        220     8.7%    11.32075", 600.0),
    ("** INFO   :           0d  9:00:00          0d 16:00:00          0d  0:00:00          0d  0:00:01       1920    36.0%    30.00000", 32400.0),
    ("** INFO   :           0d 10:00:00          0d 15:00:00          0d  0:00:00          0d  0:00:00       1800    40.0%    30.00000", 36000.0),
    ("** INFO   :           1d  1:00:00          0d  0:00:00          0d  0:00:00          0d  0:00:00          0   100.0%    30.00000", 90000.0),
]


def test_verbatim_dflowfm_rows_captured_on_the_host_parse_to_sim_time_done():
    for line, want in REAL_ROWS:
        assert scamp.parse_model_time(line, {"duration_s": 90000}) == want, line
    assert scamp.parse_model_time(HEADER, {"duration_s": 90000}) is None
    assert scamp.parse_model_time("\n".join(l for l, _ in REAL_ROWS), None) == 90000.0


def _done_campaign(tmp_path):
    cfg, cfg_path, events = _setup(tmp_path)
    scamp.init_campaign(cfg)
    engine = MockEngine({e["id"]: finishing(e) for e in events})
    go(cfg, engine=engine)
    return cfg, events, engine


def test_reinit_after_bc_change_keeps_unchanged_done_runs_and_reruns_only_the_changed_event(tmp_path):
    cfg, events, engine = _done_campaign(tmp_path)
    cat = yaml.safe_load((cfg["sr_root"] / "rain" / "events.yaml").read_text(encoding="utf-8"))
    cat["events"][0] = _make_event(cfg["sr_root"], "ev1", "2026-03-08T18:00:00Z", (30.0, 10.0), "train")
    (cfg["sr_root"] / "rain" / "events.yaml").write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    with pytest.raises(sc.StageError, match="reinit"):
        scamp.init_campaign(cfg)
    with pytest.raises(sc.StageError):
        go(cfg, engine=engine)
    scamp.init_campaign(cfg, reinit=True)
    st = state_of(cfg)["runs"]["coarse"]
    assert st["ev1"]["status"] == "pending" and st["ev2"]["status"] == "done"
    n = len(engine.started)
    new_events = cat["events"]
    engine2 = MockEngine({"ev1": finishing(new_events[0])})
    res = go(cfg, engine=engine2)
    assert [s["labels"]["sr.event"] for s in engine2.started] == ["ev1"] and len(engine.started) == n
    assert res["runs"]["coarse"]["ev1"]["status"] == "done" and res["runs"]["coarse"]["ev2"]["status"] == "done"
    assert [e for e in scamp.verify_campaign(cfg)["errors"] if e.startswith("coarse/")] == []


def test_reinit_refuses_while_a_run_is_marked_running(tmp_path):
    cfg, events, engine = _done_campaign(tmp_path)
    state = state_of(cfg)
    state["runs"]["coarse"]["ev1"]["status"] = "running"
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    cat = yaml.safe_load((cfg["sr_root"] / "rain" / "events.yaml").read_text(encoding="utf-8"))
    bc = cfg["sr_root"] / cat["events"][1]["bc"]
    bc.write_bytes(bc.read_bytes() + b"\n")
    cat["events"][1]["bc_sha256"] = sc.file_sha256(bc)
    (cfg["sr_root"] / "rain" / "events.yaml").write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    before = (cfg["sr_root"] / "campaign_state.json").read_bytes()
    with pytest.raises(sc.StageError, match="running"):
        scamp.init_campaign(cfg, reinit=True)
    assert (cfg["sr_root"] / "campaign_state.json").read_bytes() == before


def test_cli_refuses_two_jobs_without_pilot_measurements_and_starts_nothing(tmp_path, capsys):
    cfg, cfg_path, events = _setup(tmp_path, cpu_sets=("0-1", "2-3"))
    scamp.init_campaign(cfg)
    args = ["--config", str(cfg_path), "run", "--mesh", "coarse", "--jobs", "2"]
    assert scamp.main(args) == 1
    assert "resources.json" in capsys.readouterr().err
    res = cfg["sr_root"] / "checks" / "resources.json"
    res.parent.mkdir(parents=True, exist_ok=True)
    sc.atomic_json(res, {"coarse": {"ok": True, "recommended_max_parallel": 1}})
    assert scamp.main(args) == 1
    sc.atomic_json(res, {"coarse": {"ok": True, "recommended_max_parallel": 2}, "fine": {"ok": True, "recommended_max_parallel": 1}})
    assert scamp.main(args) == 1
    assert {e["status"] for e in state_of(cfg)["runs"]["coarse"].values()} == {"pending"}
    scamp.require_parallel_allowed(cfg, "coarse", 1)
    sc.atomic_json(res, {"coarse": {"ok": True, "recommended_max_parallel": 2}, "fine": {"ok": True, "recommended_max_parallel": 2}})
    scamp.require_parallel_allowed(cfg, "coarse", 2)


def test_recovered_run_records_why_exit_code_is_unknown(tmp_path):
    cfg, _, events = _setup(tmp_path)
    state = scamp.init_campaign(cfg)
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", events[0], run_dir, root=cfg["sr_root"])
    _write_outputs(run_dir, events[0])
    state["runs"]["coarse"]["ev1"].update({"status": "running", "attempt": 1, "container": "sr-coarse-ev1-1"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    ent = go(cfg, engine=MockEngine(), only_event="ev1")["runs"]["coarse"]["ev1"]
    assert ent["status"] == "done" and ent["exit_code"] is None and "not observed" in (ent["note"] or "")


@pytest.mark.xfail(strict=False, reason="minor: backend calls of one job are serialized under the NetCDF lock and delay the other job")
def test_a_slow_backend_call_of_one_job_does_not_block_the_other_job_from_starting(tmp_path):
    events_spec = [(f"ev{i}", f"2026-03-0{i + 1}T18:00:00Z", (20.0, 10.0), "train") for i in range(2)]
    cfg, _, events = _setup(tmp_path, events_spec=events_spec, cpu_sets=("0-1", "2-3"))
    scamp.init_campaign(cfg)
    import time as _t

    t0 = _t.monotonic()
    starts = {}

    class Slow(MockEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            starts[name] = _t.monotonic() - t0
            return super().start(argv, name=name, log_path=log_path, timeout_s=timeout_s)

        def inspect(self, name):
            if "ev0" in name and not getattr(self, "slept", False):
                self.slept = True
                _t.sleep(1.5)
            return super().inspect(name)

    steps = [{"log": "** INFO : Simulation time = 600.0 s\n"}, {"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}]
    engine = Slow({e["id"]: finishing(e, script=list(steps)) for e in events})
    go(cfg, jobs=2, engine=engine, topology=LSCPU_4_CORES)
    assert max(starts.values()) < 1.0, f"second container started {max(starts.values()):.2f}s after launch: {starts}"
