import json
import os
import threading
import time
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

BASE_MDU = """\
[General]
program = D-Flow FM
[Geometry]
netFile = DFM_net.nc
[Time]
refDate = 20260308
tUnit = S
dtUser = 900.0
tStart = 0.0
tStop = 10800.0
startDateTime =
stopDateTime =
[Output]
mapInterval = 900.0 0.0 10800.0
hisInterval = 0.0
"""

RANK_MDU = """\
[General]
program = D-Flow FM
[Geometry]
netFile = DFM_{r:04d}_net.nc
[Time]
refDate = 20260308
tUnit = S
tStart = 0.0
tStop = 10800.0
startDateTime =
stopDateTime =
[Output]
mapInterval = 900.0 0.0 10800.0
"""

LSCPU_4_CORES = """\
# CPU,CORE,SOCKET
0,0,0
1,1,0
2,2,0
3,3,0
4,0,0
5,1,0
6,2,0
7,3,0
"""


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

    def advance(self, seconds):
        self.sleep(seconds)

    def utc_now(self):
        with self._lock:
            dt = self._base + timedelta(seconds=self._now)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_template(root, ranks=RANKS, validated=True):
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
    (fm / "DFM.mdu").write_text(BASE_MDU, encoding="utf-8")
    (fm / "DFM_net.nc").write_bytes(b"base-net")
    for r in range(ranks):
        (fm / f"DFM_{r:04d}.mdu").write_text(RANK_MDU.format(r=r), encoding="utf-8")
        (fm / f"DFM_{r:04d}_net.nc").write_bytes(f"net-{r}".encode())
    (fm / "bnd.ext").write_text("* ext\n", encoding="utf-8")
    (fm / "fieldFile.ini").write_text("[General]\n", encoding="utf-8")
    if validated:
        sc.atomic_json(root / "manifest.json", {"ok": True})
        outputs = {}
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = f.relative_to(root).as_posix()
            outputs[rel] = {"sha256": sc.file_sha256(f), "bytes": f.stat().st_size}
        sc.atomic_json(root / sc.SUCCESS, {
            "fingerprint": "tpl-fp",
            "tools": {"python": "3.12"},
            "gates": {"partition": True},
            "outputs": outputs,
        })
    return root


def write_rain_bc(path, start_utc, hourly_mm):
    st = datetime.strptime(start_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    t0 = st.replace(hour=0, minute=0, second=0, microsecond=0)
    first = (st - t0).total_seconds()
    rows = [(first, hourly_mm[0] * 24.0)]
    for i, mm in enumerate(hourly_mm, 1):
        rows.append((first + 3600 * i, mm * 24.0))
    text = (
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n[Forcing]\nname = global\n"
        "function = timeseries\ntimeInterpolation = block-To\noffset = 0.0\nfactor = 1.0\n"
        f"quantity = time\nunit = seconds since {t0:%Y-%m-%d} 00:00:00\n"
        "quantity = rainfall\nunit = mm day-1\n"
        + "".join(f"{t:.1f} {v!r}\n" for t, v in rows)
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return sc.file_sha256(path)


def make_event(sr_root, eid, start_utc="2026-03-08T18:00:00Z", hourly=(20.0, 10.0), split="train"):
    st = datetime.strptime(start_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    dur = 3600 * len(hourly)
    bc_rel = f"rain/{eid}.bc"
    sha = write_rain_bc(Path(sr_root) / bc_rel, start_utc, hourly)
    return {
        "id": eid,
        "storm_id": f"storm_{eid}",
        "start_utc": start_utc,
        "end_utc": (st + timedelta(seconds=dur)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": dur,
        "hourly_mm": list(hourly),
        "total_mm": float(sum(hourly)),
        "peak_mm_h": float(max(hourly)),
        "intensity_class": "heavy",
        "source": "mrms",
        "synthetic": False,
        "return_period_y": None,
        "fallback_reason": None,
        "split": split,
        "bc": bc_rel,
        "bc_sha256": sha,
        "provenance": f"rain/provenance/{eid}.json",
    }


def write_valid_outputs(run_dir, event, ranks=RANKS, dt_s=900):
    clk = sr.clock(event, dt_s)
    out = Path(run_dir) / "dflowfm" / "output"
    out.mkdir(parents=True, exist_ok=True)
    ref_day = f"{clk['ref_date'][:4]}-{clk['ref_date'][4:6]}-{clk['ref_date'][6:]}"
    times = np.arange(clk["frames"], dtype=float) * dt_s + clk["t_start"]
    for r in range(ranks):
        mp = out / f"DFM_{r:04d}_map.nc"
        with netCDF4.Dataset(mp, "w") as ds:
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
            nx = ds.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))
            ny = ds.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))
            nx[:] = np.array([x0, x0 + 10.0, x0 + 10.0, x0])
            ny[:] = np.array([0.0, 0.0, 10.0, 10.0])
            fx = ds.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))
            fy = ds.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))
            fx[:] = np.array([x0 + 5.0])
            fy[:] = np.array([5.0])
            fn = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=FILL)
            fn.start_index = 1
            fn[:] = np.array([[1, 2, 3, 4]], dtype=np.int32)
            dom = ds.createVariable("mesh2d_flowelem_domain", "i4", ("mesh2d_nFaces",))
            dom[:] = np.array([r], dtype=np.int32)
            gnr = ds.createVariable("mesh2d_flowelem_globalnr", "i4", ("mesh2d_nFaces",))
            gnr[:] = np.array([r + 1], dtype=np.int32)
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = f"seconds since {ref_day} 00:00:00 +00:00"
            tv[:] = times
            dv = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"), fill_value=-999.0)
            dv[:] = np.full((clk["frames"], 1), 0.25)
        (out / f"DFM_{r:04d}.dia").write_text(
            f"** INFO : simulation period (s) : {clk['duration_s']}\nComputation finished at 2026-12-20 11:00:00\n",
            encoding="utf-8",
        )


def parse_labels_from_argv(argv):
    labels = {}
    i = 0
    while i < len(argv):
        if argv[i] == "-l" and i + 1 < len(argv):
            k, _, v = argv[i + 1].partition("=")
            labels[k] = v
            i += 2
        else:
            i += 1
    return labels


def parse_model_dir_from_argv(argv):
    for i, tok in enumerate(argv):
        if tok == "-v" and i + 1 < len(argv) and argv[i + 1].endswith(":/model:rw"):
            return Path(argv[i + 1][: -len(":/model:rw")])
    return None


class FakeEngine:
    def __init__(self, behaviors=None, *, image_id="sha256:img123"):
        self.behaviors = dict(behaviors or {})
        self.image_id = image_id
        self.containers = {}
        self.started = []
        self.stopped = []
        self.removed = []
        self._lock = threading.Lock()

    def seed_container(self, name, *, running=True, exit_code=0, oom_killed=False, labels=None,
                       logs="", peak_bytes=1_000_000, script=None):
        with self._lock:
            self.containers[name] = {
                "name": name,
                "running": running,
                "exit_code": exit_code,
                "oom_killed": oom_killed,
                "labels": dict(labels or {}),
                "logs": logs,
                "peak_bytes": peak_bytes,
                "script": list(script or []),
                "polls": 0,
            }

    def start(self, argv, *, name, log_path=None, timeout_s=120):
        with self._lock:
            if name in self.containers:
                raise sc.StageError(f"container {name} already exists")
            labels = parse_labels_from_argv(argv)
            model_dir = parse_model_dir_from_argv(argv)
            self.started.append({"name": name, "argv": list(argv), "labels": labels, "model_dir": model_dir})
            beh = self.behaviors.get(name) or self.behaviors.get(labels.get("sr.event")) or self.behaviors.get("default") or {}
            if beh.get("start_error"):
                raise sc.StageError(beh["start_error"])
            self.containers[name] = {
                "name": name,
                "running": True,
                "exit_code": beh.get("exit_code", 0),
                "oom_killed": beh.get("oom_killed", False),
                "labels": labels,
                "logs": beh.get("initial_logs", ""),
                "peak_bytes": beh.get("peak_bytes", 500_000_000),
                "script": list(beh.get("script", [])),
                "on_finish": beh.get("on_finish"),
                "model_dir": model_dir,
                "polls": 0,
            }
        return name

    def inspect(self, name):
        with self._lock:
            c = self.containers.get(name)
            if c is None:
                return None
            if c["running"]:
                c["polls"] += 1
                if c["script"]:
                    step = c["script"].pop(0)
                    if "log" in step:
                        c["logs"] += step["log"]
                    if "peak_bytes" in step:
                        c["peak_bytes"] = max(c["peak_bytes"], step["peak_bytes"])
                    if step.get("finish"):
                        c["running"] = False
                        c["exit_code"] = step.get("exit_code", c["exit_code"])
                        c["oom_killed"] = step.get("oom_killed", c["oom_killed"])
                        if c.get("on_finish"):
                            c["on_finish"](c.get("model_dir"))
                elif not c.get("stay_running"):
                    c["running"] = False
                    if c.get("on_finish"):
                        c["on_finish"](c.get("model_dir"))
            return {
                "Id": f"cid-{name}",
                "Image": self.image_id,
                "Config": {"Labels": dict(c["labels"])},
                "State": {
                    "Running": c["running"],
                    "Status": "running" if c["running"] else "exited",
                    "ExitCode": 0 if c["running"] else c["exit_code"],
                    "OOMKilled": c["oom_killed"],
                },
            }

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
            c = self.containers.get(name)
            if c is not None:
                c["running"] = False
                c["exit_code"] = 143

    def remove(self, name):
        with self._lock:
            self.removed.append(name)
            self.containers.pop(name, None)


def setup_workspace(tmp_path, events_spec=None, *, ranks=RANKS, cpu_sets=(), reserve_disk=1024,
                    init_grace_s=60, stall_timeout_s=120, poll_s=10, validate_templates=True):
    delft = tmp_path / "Delft3D"
    eb = delft / "install" / "bin"
    eb.mkdir(parents=True)
    (eb / "run_dimr.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    ds = tmp_path / "houston_white_oak_bayou"
    sr_root = ds / "sr"
    sr_root.mkdir(parents=True)
    make_template(sr_root / "template" / "coarse", ranks=ranks, validated=validate_templates)
    make_template(sr_root / "template" / "fine", ranks=ranks, validated=validate_templates)

    events_spec = events_spec or [
        ("ev1", "2026-03-08T18:00:00Z", (20.0, 10.0), "train"),
        ("ev2", "2026-03-09T12:00:00Z", (15.0, 5.0), "val"),
    ]
    events = [make_event(sr_root, eid, start, hourly, split) for eid, start, hourly, split in events_spec]
    cat = {
        "version": 1,
        "domain": "sub1",
        "crs": "EPSG:32140",
        "dt_s": 900,
        "seed": 42,
        "split_counts": {"train": 1, "val": 1, "test": 0},
        "landuse_calibrated": False,
        "events": events,
    }
    (sr_root / "rain" / "events.yaml").write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")

    cfg_path = sr_root / "config.yaml"
    cfg_data = {
        "dataset": "..",
        "delft_root": str(delft),
        "engine_bin": str(eb),
        "image": "containers.deltares.nl/delft3d:test",
        "image_id": "sha256:img123",
        "ranks": ranks,
        "dt_s": 900,
        "cpu_sets": list(cpu_sets),
        "reserve_bytes": {"disk": reserve_disk, "memory": 1024},
        "jobs": {"max_parallel": 1, "launch_timeout_s": 30, "poll_s": poll_s, "max_retries": 1},
        "watchdog": {"init_grace_s": init_grace_s, "stall_timeout_s": stall_timeout_s, "poll_s": poll_s},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    cfg = sc.load_config(cfg_path)
    return cfg, cfg_path, events


def test_init_requires_validated_templates_and_is_idempotent(tmp_path):
    cfg_bad, _, _ = setup_workspace(tmp_path / "bad", validate_templates=False)
    with pytest.raises(sc.StageError, match="template"):
        scamp.init_campaign(cfg_bad)

    cfg, _, events = setup_workspace(tmp_path / "ok")
    state1 = scamp.init_campaign(cfg)
    assert state1["version"] == 1
    assert set(state1["template_sha256"]) == {"coarse", "fine"}
    assert set(state1["runs"]["coarse"]) == {e["id"] for e in events}
    assert all(r["status"] == "pending" for r in state1["runs"]["coarse"].values())

    state2 = scamp.init_campaign(cfg)
    assert state2 == state1


def test_run_one_and_unchanged_completed_rerun(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    clock = FakeClock()
    ev = events[0]
    engine = FakeEngine({
        "ev1": {
            "peak_bytes": 2_400_000_000,
            "script": [
                {"log": "** INFO : Simulation time = 900.0 s\n", "peak_bytes": 1_800_000_000},
                {"log": "** INFO : Simulation time = 7200.0 s\n", "peak_bytes": 2_400_000_000, "finish": True},
            ],
            "on_finish": lambda mdir: write_valid_outputs(mdir, ev),
        }
    })
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    entry = res["runs"]["coarse"]["ev1"]
    assert entry["status"] == "done"
    assert entry["attempt"] == 1
    assert entry["exit_code"] == 0
    assert entry["peak_bytes"] == 2_400_000_000
    assert entry["model_time_s"] == 7200
    assert entry["log"] == "runs/coarse/ev1/attempt-1.log"
    assert entry["output"] == "runs/coarse/ev1/dflowfm/output"
    assert entry["validation"] == "runs/coarse/ev1/validation.json"
    assert entry["error"] is None
    assert len(engine.started) == 1
    # Verify template mount was passed to docker_argv
    argv = engine.started[0]["argv"]
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert any(":ro" in m and "template" in m for m in mounts)

    # Unchanged completed rerun must launch nothing and preserve output mtimes
    map0 = cfg["sr_root"] / "runs" / "coarse" / "ev1" / "dflowfm" / "output" / "DFM_0000_map.nc"
    mtime_before = map0.stat().st_mtime_ns
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    assert len(engine.started) == 1
    assert map0.stat().st_mtime_ns == mtime_before


def test_duplicate_start_prevented(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"]["status"] = "running"
    state["runs"]["coarse"]["ev1"]["attempt"] = 1
    state["runs"]["coarse"]["ev1"]["container"] = "sr-coarse-ev1-1"

    planned = scamp.schedule(state, 1, mesh="coarse")
    assert planned == []

    planned2 = scamp.schedule(state, 2, mesh="coarse", cpu_sets=["0-1", "2-3"], topology=LSCPU_4_CORES, ranks=RANKS)
    assert [p["event_id"] for p in planned2] == ["ev2"]


def test_coordinator_death_with_live_container_reattaches(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    ev = events[0]
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, run_dir, root=cfg["sr_root"])

    fp = state["runs"]["coarse"]["ev1"]["fingerprint"]
    cname = "sr-coarse-ev1-1"
    labels = scamp.container_labels(cfg["sr_root"], "coarse", "ev1", 1, fp)
    state["runs"]["coarse"]["ev1"].update({
        "status": "running",
        "attempt": 1,
        "container": cname,
        "started_utc": "2026-12-20T10:00:00Z",
        "log": "runs/coarse/ev1/attempt-1.log",
        "output": "runs/coarse/ev1/dflowfm/output",
        "validation": "runs/coarse/ev1/validation.json",
    })
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)

    engine = FakeEngine()
    engine.seed_container(
        cname,
        running=True,
        labels=labels,
        peak_bytes=1_500_000_000,
        script=[
            {"log": "** INFO : Simulation time = 3600.0 s\n"},
            {"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True},
        ],
    )
    engine.containers[cname]["on_finish"] = lambda _: write_valid_outputs(run_dir, ev)

    clock = FakeClock("2026-12-20T10:01:00Z")
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    assert len(engine.started) == 0
    assert res["runs"]["coarse"]["ev1"]["status"] == "done"
    assert cname in engine.removed


def test_lost_process_after_successful_maps_recovers_done(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    ev = events[0]
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    sr.stage_run(cfg["sr_root"] / "template" / "coarse", ev, run_dir, root=cfg["sr_root"])
    write_valid_outputs(run_dir, ev)

    state["runs"]["coarse"]["ev1"].update({
        "status": "running",
        "attempt": 1,
        "container": "sr-coarse-ev1-1",
        "started_utc": "2026-12-20T10:00:00Z",
    })
    engine = FakeEngine()
    clock = FakeClock("2026-12-20T11:00:00Z")
    reconciled = scamp.reconcile(state, engine, cfg=cfg, catalog={"events": events}, clock=clock)
    assert reconciled["runs"]["coarse"]["ev1"]["status"] == "done"
    assert reconciled["runs"]["coarse"]["ev1"]["error"] is None
    assert reconciled["runs"]["coarse"]["ev1"]["exit_code"] is None
    assert "exit code not observed" in reconciled["runs"]["coarse"]["ev1"]["note"]

    # Lost process WITHOUT valid outputs must mark failed
    state["runs"]["coarse"]["ev2"].update({
        "status": "running",
        "attempt": 1,
        "container": "sr-coarse-ev2-1",
        "started_utc": "2026-12-20T10:00:00Z",
    })
    reconciled = scamp.reconcile(state, engine, cfg=cfg, catalog={"events": events}, clock=clock)
    assert reconciled["runs"]["coarse"]["ev2"]["status"] == "failed"
    assert reconciled["runs"]["coarse"]["ev2"]["error"]


def test_foreign_container_never_stopped_or_removed(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"].update({
        "status": "running",
        "attempt": 1,
        "container": "sr-coarse-ev1-1",
        "started_utc": "2026-12-20T10:00:00Z",
    })
    engine = FakeEngine()
    engine.seed_container("sr-coarse-ev1-1", running=True, labels={"sr.owner": "other_tool"})
    reconciled = scamp.reconcile(state, engine, cfg=cfg, catalog={"events": events}, clock=FakeClock())
    assert reconciled["runs"]["coarse"]["ev1"]["status"] == "failed"
    assert "foreign" in reconciled["runs"]["coarse"]["ev1"]["error"].lower()
    assert engine.stopped == []
    assert engine.removed == []


def test_hung_mpi_despite_cpu_activity_triggers_watchdog(tmp_path):
    cfg, _, events = setup_workspace(tmp_path, init_grace_s=30, stall_timeout_s=50, poll_s=10)
    scamp.init_campaign(cfg)
    clock = FakeClock()

    # Container makes one progress step then hangs with repeated non-advancing lines + memory fluctuations
    script = [{"log": "** INFO : Simulation time = 900.0 s\n", "peak_bytes": 2_000_000_000}]
    for i in range(20):
        script.append({"log": f"** INFO : CPU busy tick {i}\n", "peak_bytes": 2_000_000_000 + i * 1024})

    engine = FakeEngine({"ev1": {"script": script}})
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    entry = res["runs"]["coarse"]["ev1"]
    assert entry["status"] == "failed"
    assert "stall" in entry["error"].lower()
    assert "sr-coarse-ev1-1" in engine.stopped
    assert "sr-coarse-ev1-1" in engine.removed
    stall_file = cfg["sr_root"] / "runs" / "coarse" / "ev1" / "stall-attempt-1.json"
    assert stall_file.is_file()


def test_full_disk_pauses_new_work(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path, reserve_disk=10_000_000)
    scamp.init_campaign(cfg)
    engine = FakeEngine()
    clock = FakeClock()
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, disk_free_fn=lambda _: 5_000_000)
    assert len(engine.started) == 0
    assert res["runs"]["coarse"]["ev1"]["status"] == "pending"
    assert res["runs"]["coarse"]["ev2"]["status"] == "pending"


def test_oom_marks_failed_and_pauses_new_work(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    engine = FakeEngine({
        "ev1": {
            "exit_code": 137,
            "oom_killed": True,
            "script": [{"log": "starting\n", "finish": True, "exit_code": 137, "oom_killed": True}],
        }
    })
    clock = FakeClock()
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, disk_free_fn=lambda _: 10**12)
    assert res["runs"]["coarse"]["ev1"]["status"] == "failed"
    assert res["runs"]["coarse"]["ev1"]["oom_killed"] is True
    assert res["runs"]["coarse"]["ev1"]["exit_code"] == 137
    # Resource failure pauses new work: ev2 must remain pending and never start
    assert res["runs"]["coarse"]["ev2"]["status"] == "pending"
    assert len(engine.started) == 1


def test_explicit_retry_isolates_partial_files_and_preserves_logs(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    ev = events[0]
    clock = FakeClock()

    def write_partial(mdir):
        out = mdir / "dflowfm" / "output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "DFM_0000_map.nc").write_bytes(b"corrupt-partial")

    engine1 = FakeEngine({
        "ev1": {
            "exit_code": 2,
            "script": [{"log": "attempt 1 boom\n", "finish": True, "exit_code": 2}],
            "on_finish": write_partial,
        }
    })
    res1 = scamp.run_campaign(cfg, "coarse", engine=engine1, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    assert res1["runs"]["coarse"]["ev1"]["status"] == "failed"
    assert res1["runs"]["coarse"]["ev1"]["attempt"] == 1

    # Without --retry-failed, ev1 is not re-run
    engine2 = FakeEngine()
    scamp.run_campaign(cfg, "coarse", engine=engine2, clock=clock, only_event="ev1", retry_failed=False, disk_free_fn=lambda _: 10**12)
    assert len(engine2.started) == 0

    # With --retry-failed, partial files are isolated, attempt-1.log preserved, attempt-2 succeeds
    engine3 = FakeEngine({
        "ev1": {
            "script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}],
            "on_finish": lambda mdir: write_valid_outputs(mdir, ev),
        }
    })
    res3 = scamp.run_campaign(cfg, "coarse", engine=engine3, clock=clock, only_event="ev1", retry_failed=True, disk_free_fn=lambda _: 10**12)
    entry = res3["runs"]["coarse"]["ev1"]
    assert entry["status"] == "done"
    assert entry["attempt"] == 2
    run_dir = cfg["sr_root"] / "runs" / "coarse" / "ev1"
    assert (run_dir / "attempt-1.log").is_file()
    assert (run_dir / "attempt-2.log").is_file()
    assert (run_dir / "failed-attempt-1" / "output" / "DFM_0000_map.nc").is_file()


def test_changed_bc_invalidates_stale_done(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    ev = events[0]
    clock = FakeClock()
    engine = FakeEngine({
        "ev1": {
            "script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}],
            "on_finish": lambda mdir: write_valid_outputs(mdir, ev),
        }
    })
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)

    # Case 1: BC file mutated on disk without updating events.yaml -> rejected immediately
    bc_path = cfg["sr_root"] / ev["bc"]
    bc_path.write_text(bc_path.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    with pytest.raises(sc.StageError, match="bc_sha256|drift"):
        scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)

    # Case 2: events.yaml updated with new bc_sha256 -> verify and run detect catalog drift
    new_sha = sc.file_sha256(bc_path)
    cat_path = cfg["sr_root"] / "rain" / "events.yaml"
    cat = yaml.safe_load(cat_path.read_text(encoding="utf-8"))
    cat["events"][0]["bc_sha256"] = new_sha
    cat_path.write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    with pytest.raises(sc.StageError, match="catalog|drift"):
        scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    rep = scamp.verify_campaign(cfg)
    assert rep["ok"] is False


def test_second_writer_blocked_by_lock(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    lock_path = cfg["sr_root"] / ".campaign.lock"
    with sc.stage_lock(lock_path):
        with pytest.raises(sc.LockBusy):
            scamp.run_campaign(cfg, "coarse", engine=FakeEngine(), clock=FakeClock(), disk_free_fn=lambda _: 10**12)


def test_coarse_failure_blocks_fine_partner(tmp_path):
    cfg, _, _ = setup_workspace(
        tmp_path,
        events_spec=[
            ("ev1", "2026-03-08T18:00:00Z", (20.0, 10.0), "train"),
            ("ev2", "2026-03-09T12:00:00Z", (15.0, 5.0), "val"),
            ("ev3", "2026-03-10T12:00:00Z", (12.0, 8.0), "test"),
        ],
    )
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"]["status"] = "done"
    state["runs"]["coarse"]["ev2"]["status"] = "failed"
    state["runs"]["coarse"]["ev3"]["status"] = "pending"

    planned = scamp.schedule(state, 1, mesh="fine")
    assert [p["event_id"] for p in planned] == ["ev1"]


def test_two_job_schedule_with_disjoint_physical_cores(tmp_path):
    cfg, _, events = setup_workspace(tmp_path, cpu_sets=["0-1", "2-3"])
    state = scamp.init_campaign(cfg)

    # Overlapping SMT siblings (CPU 0 and CPU 4 share physical core 0) must be rejected
    with pytest.raises(sc.ConfigError, match="physical core|SMT"):
        scamp.schedule(state, 2, mesh="coarse", cpu_sets=["0-1", "4-5"], topology=LSCPU_4_CORES, ranks=RANKS)

    # Disjoint physical cores schedule 2 jobs with distinct slots and CPU sets
    planned = scamp.schedule(state, 2, mesh="coarse", cpu_sets=["0-1", "2-3"], topology=LSCPU_4_CORES, ranks=RANKS)
    assert len(planned) == 2
    assert {p["slot"] for p in planned} == {0, 1}
    assert {p["cpus"] for p in planned} == {"0-1", "2-3"}

    # End-to-end 2-job concurrent run passes disjoint --cpuset-cpus to Docker
    by_id = {e["id"]: e for e in events}
    engine = FakeEngine({
        eid: {
            "script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}],
            "on_finish": lambda mdir, e=ev: write_valid_outputs(mdir, e),
        }
        for eid, ev in by_id.items()
    })
    res = scamp.run_campaign(
        cfg, "coarse", jobs=2, engine=engine, clock=FakeClock(),
        topology=LSCPU_4_CORES, disk_free_fn=lambda _: 10**12,
    )
    assert res["runs"]["coarse"]["ev1"]["status"] == "done"
    assert res["runs"]["coarse"]["ev2"]["status"] == "done"
    cpuset_args = {tok for s in engine.started for tok in s["argv"] if tok.startswith("--cpuset-cpus=")}
    assert cpuset_args == {"--cpuset-cpus=0-1", "--cpuset-cpus=2-3"}


def test_pilot_separate_state_and_resources(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path)
    # Remove events.yaml to prove pilot is independent of Stage 6 catalogue
    (cfg["sr_root"] / "rain" / "events.yaml").unlink()

    def on_finish(mdir):
        pilot_ev = scamp.pilot_event(cfg["sr_root"])
        write_valid_outputs(mdir, pilot_ev)

    engine = FakeEngine({
        "default": {
            "peak_bytes": 3_000_000_000,
            "script": [{"log": "** INFO : Simulation time = 10800.0 s\n", "finish": True}],
            "on_finish": on_finish,
        }
    })
    rep = scamp.run_pilot(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    assert rep["ok"] is True
    assert (cfg["sr_root"] / "checks" / "pilot" / "pilot_state.json").is_file()
    assert not (cfg["sr_root"] / "campaign_state.json").exists()
    resources = json.loads((cfg["sr_root"] / "checks" / "resources.json").read_text(encoding="utf-8"))
    assert resources["coarse"]["peak_bytes"] == 3_000_000_000
    assert resources["coarse"]["template_unchanged"] is True


def test_status_and_verify_full_paired_campaign(tmp_path, capsys):
    cfg, cfg_path, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    by_id = {e["id"]: e for e in events}
    engine = FakeEngine({
        eid: {
            "script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}],
            "on_finish": lambda mdir, e=ev: write_valid_outputs(mdir, e),
        }
        for eid, ev in by_id.items()
    })
    clock = FakeClock()
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, disk_free_fn=lambda _: 10**12)
    scamp.run_campaign(cfg, "fine", engine=engine, clock=clock, disk_free_fn=lambda _: 10**12)

    assert scamp.main(["--config", str(cfg_path), "status"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["counts"]["coarse"]["done"] == 2
    assert status_out["counts"]["fine"]["done"] == 2

    assert scamp.main(["--config", str(cfg_path), "verify"]) == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["ok"] is True
    assert (cfg["sr_root"] / "checks" / "campaign.json").is_file()


def test_hung_mpi_init_grace_timeout(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path, init_grace_s=30, stall_timeout_s=120, poll_s=10)
    scamp.init_campaign(cfg)
    clock = FakeClock()
    script = [{"log": "MPI rank init...\n", "peak_bytes": 512_000_000} for _ in range(10)]
    engine = FakeEngine({"ev1": {"script": script}})
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=clock, only_event="ev1", disk_free_fn=lambda _: 10**12)
    entry = res["runs"]["coarse"]["ev1"]
    assert entry["status"] == "failed"
    assert "init_grace_s" in entry["error"]
    assert "sr-coarse-ev1-1" in engine.stopped


def test_attempt_identity_persisted_before_docker_start(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    ev = events[0]
    seen_on_disk = {}

    class InspectingEngine(FakeEngine):
        def start(self, argv, *, name, log_path=None, timeout_s=120):
            disk = json.loads((cfg["sr_root"] / "campaign_state.json").read_text(encoding="utf-8"))
            seen_on_disk.update(disk["runs"]["coarse"]["ev1"])
            return super().start(argv, name=name, log_path=log_path, timeout_s=timeout_s)

    engine = InspectingEngine({
        "ev1": {
            "script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}],
            "on_finish": lambda mdir: write_valid_outputs(mdir, ev),
        }
    })
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=FakeClock(), only_event="ev1", disk_free_fn=lambda _: 10**12)
    assert seen_on_disk["status"] == "running"
    assert seen_on_disk["attempt"] == 1
    assert seen_on_disk["container"] == "sr-coarse-ev1-1"


def test_parse_model_time_and_mem_usage():
    clk = {"duration_s": 7200}
    assert scamp.parse_model_time("no progress yet", clk) is None
    assert scamp.parse_model_time("** INFO : Simulation time = 1800.5 s\n", clk) == 1800.5
    assert scamp.parse_model_time("t = 2700 s\n", clk) == 2700.0
    assert scamp.parse_model_time("** INFO :   50.0%  remaining\n", clk) == 3600.0
    row = "** INFO   :           0d {a}          0d {b}          0d  0:02:25          0d  0:13:17         11    15.4%     0.00000\n"
    assert scamp.parse_model_time(row.format(a=" 1:30:00", b=" 0:30:00"), clk) == 5400.0
    assert scamp.parse_model_time(row.format(a=" 0:15:00", b="11:45:00"), clk) == 900.0
    assert scamp.parse_model_time("** INFO   :           1d  2:00:00          0d  1:00:00          1d  0:00:00     ??d ??:??:??  3   9.9%  0.1\n", clk) == 93600.0
    assert scamp.parse_model_time(row.format(a=" 0:15:00", b=" 2:45:00") + row.format(a=" 0:30:00", b=" 2:30:00"), clk) == 1800.0
    assert scamp._parse_mem_usage("9.5GiB / 64GiB") == int(9.5 * 1024**3)
    assert scamp._parse_mem_usage("512MiB / 64GiB") == 512 * 1024**2
    assert scamp._parse_mem_usage("bad") is None



def _finishing(ev, **extra):
    beh = {"script": [{"log": "** INFO : Simulation time = 7200.0 s\n", "finish": True}], "on_finish": lambda mdir: write_valid_outputs(mdir, ev)}
    beh.update(extra)
    return beh


def test_retry_failed_makes_one_attempt_per_event_per_invocation(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"].update({"status": "failed", "attempt": 1, "error": "boom"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    failing = {"script": [{"log": "x\n", "finish": True, "exit_code": 2}]}
    engine = FakeEngine({"ev1": failing, "ev2": _finishing(events[1])})
    res = scamp.run_campaign(cfg, "coarse", engine=engine, clock=FakeClock(), retry_failed=True, disk_free_fn=lambda _: 10**12)
    assert [s["labels"]["sr.event"] for s in engine.started].count("ev1") == 1
    assert res["runs"]["coarse"]["ev1"]["status"] == "failed" and res["runs"]["coarse"]["ev1"]["attempt"] == 2
    assert res["runs"]["coarse"]["ev2"]["status"] == "done"


def test_next_run_starts_as_soon_as_a_slot_frees_without_batch_barrier(tmp_path):
    spec = [(f"ev{i}", f"2026-03-0{i + 1}T18:00:00Z", (20.0, 10.0), "train") for i in range(3)]
    cfg, _, events = setup_workspace(tmp_path, events_spec=spec, cpu_sets=["0-1", "2-3"], init_grace_s=10**9, stall_timeout_s=10**9)
    scamp.init_campaign(cfg)
    ev0_polls = {"n": 0, "ev2_started_while_ev0_live": False}

    class Eng(FakeEngine):
        def inspect(self, name):
            if "ev0" in name:
                ev0_polls["n"] += 1
                started = {s["labels"]["sr.event"] for s in self.started}
                if "ev2" not in started and ev0_polls["n"] < 3000:
                    time.sleep(0.001)
                    return {"Id": "c", "Image": "sha256:img123", "Config": {"Labels": dict(self.containers[name]["labels"])}, "State": {"Running": True}}
                ev0_polls["ev2_started_while_ev0_live"] = "ev2" in started
            return super().inspect(name)

    engine = Eng({e["id"]: _finishing(e) for e in events})
    res = scamp.run_campaign(cfg, "coarse", jobs=2, engine=engine, clock=FakeClock(), topology=LSCPU_4_CORES, disk_free_fn=lambda _: 10**12)
    assert ev0_polls["ev2_started_while_ev0_live"]
    assert all(r["status"] == "done" for r in res["runs"]["coarse"].values())


def test_parallel_jobs_need_pilot_resources(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path)
    scamp.require_parallel_allowed(cfg, "coarse", 1)
    with pytest.raises(sc.ConfigError, match="resources"):
        scamp.require_parallel_allowed(cfg, "coarse", 2)
    res_path = cfg["sr_root"] / "checks" / "resources.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)
    sc.atomic_json(res_path, {"coarse": {"ok": True, "recommended_max_parallel": 1}})
    with pytest.raises(sc.ConfigError, match="recommends 1"):
        scamp.require_parallel_allowed(cfg, "coarse", 2)
    sc.atomic_json(res_path, {"coarse": {"ok": True, "recommended_max_parallel": 2}})
    scamp.require_parallel_allowed(cfg, "coarse", 2)
    with pytest.raises(sc.ConfigError, match="no pilot measurement"):
        scamp.require_parallel_allowed(cfg, "fine", 2)
    sc.atomic_json(res_path, {"coarse": {"ok": True, "recommended_max_parallel": 2}, "fine": {"ok": False, "recommended_max_parallel": 2}})
    with pytest.raises(sc.ConfigError, match="fine"):
        scamp.require_parallel_allowed(cfg, "coarse", 2)


def test_cli_run_refuses_two_jobs_without_resources(tmp_path, capsys):
    cfg, cfg_path, _ = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    assert scamp.main(["--config", str(cfg_path), "run", "--mesh", "coarse", "--jobs", "2"]) == 1
    assert "resources.json" in capsys.readouterr().err
    assert all(e["status"] == "pending" for e in json.loads((cfg["sr_root"] / "campaign_state.json").read_text(encoding="utf-8"))["runs"]["coarse"].values())


def test_reinit_keeps_matching_done_runs_after_catalogue_change(tmp_path):
    cfg, _, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    engine = FakeEngine({e["id"]: _finishing(e) for e in events})
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    kept = json.loads((cfg["sr_root"] / "campaign_state.json").read_text(encoding="utf-8"))["runs"]["coarse"]["ev1"]

    cat_path = cfg["sr_root"] / "rain" / "events.yaml"
    cat = yaml.safe_load(cat_path.read_text(encoding="utf-8"))
    cat["events"].append(make_event(cfg["sr_root"], "ev3", "2026-03-10T12:00:00Z", (12.0, 8.0), "test"))
    cat_path.write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    with pytest.raises(sc.StageError, match="--reinit"):
        scamp.init_campaign(cfg)

    state = scamp.init_campaign(cfg, reinit=True)
    assert state["runs"]["coarse"]["ev1"] == kept
    assert state["runs"]["coarse"]["ev3"]["status"] == "pending"
    assert state["runs"]["fine"]["ev3"]["status"] == "pending"
    assert scamp.init_campaign(cfg)["catalog_sha256"] == state["catalog_sha256"]

    bc = cfg["sr_root"] / events[1]["bc"]
    bc.write_bytes(bc.read_bytes() + b"# edited\n")
    cat = yaml.safe_load(cat_path.read_text(encoding="utf-8"))
    cat["events"][1]["bc_sha256"] = sc.file_sha256(bc)
    cat_path.write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    state = scamp.init_campaign(cfg, reinit=True)
    assert state["runs"]["coarse"]["ev1"] == kept
    assert state["runs"]["coarse"]["ev2"]["status"] == "pending" and state["runs"]["coarse"]["ev2"]["attempt"] == 1


def test_reinit_refuses_while_runs_are_marked_running(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path)
    state = scamp.init_campaign(cfg)
    state["runs"]["coarse"]["ev1"].update({"status": "running", "attempt": 1, "container": "sr-coarse-ev1-1"})
    sc.atomic_json(cfg["sr_root"] / "campaign_state.json", state)
    cat_path = cfg["sr_root"] / "rain" / "events.yaml"
    cat = yaml.safe_load(cat_path.read_text(encoding="utf-8"))
    cat["events"].append(make_event(cfg["sr_root"], "ev3", "2026-03-10T12:00:00Z", (12.0, 8.0), "test"))
    cat_path.write_text(yaml.safe_dump(cat, sort_keys=False), encoding="utf-8")
    with pytest.raises(sc.StageError, match="running"):
        scamp.init_campaign(cfg, reinit=True)


def test_fine_waits_for_a_stale_coarse_partner(tmp_path):
    cfg, cfg_path, events = setup_workspace(tmp_path)
    scamp.init_campaign(cfg)
    engine = FakeEngine({e["id"]: _finishing(e) for e in events})
    scamp.run_campaign(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    state_path = cfg["sr_root"] / "campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["runs"]["coarse"]["ev1"]["status"] == "done"
    state["runs"]["coarse"]["ev1"]["fingerprint"] = "stale-coarse-fp"
    sc.atomic_json(state_path, state)
    fine = FakeEngine({e["id"]: _finishing(e) for e in events})
    res = scamp.run_campaign(cfg, "fine", engine=fine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    assert [s["labels"]["sr.event"] for s in fine.started] == ["ev2"]
    assert res["runs"]["fine"]["ev1"]["status"] == "pending"


def test_pilot_is_pinned_like_production(tmp_path):
    cfg, _, _ = setup_workspace(tmp_path, cpu_sets=["0-1", "2-3"])
    engine = FakeEngine({"default": {
        "script": [{"log": "** INFO : Simulation time = 10800.0 s\n", "finish": True}],
        "on_finish": lambda mdir: write_valid_outputs(mdir, scamp.pilot_event(cfg["sr_root"])),
    }})
    rep = scamp.run_pilot(cfg, "coarse", engine=engine, clock=FakeClock(), disk_free_fn=lambda _: 10**12)
    assert rep["ok"] is True
    argv = engine.started[0]["argv"]
    assert "--cpuset-cpus=0-1" in argv and "I_MPI_PIN_PROCESSOR_LIST=allcores" in argv
