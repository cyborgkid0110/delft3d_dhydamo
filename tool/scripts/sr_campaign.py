"""Restartable campaign scheduler, watchdog, reconciliation and pilot resource measurement."""
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from tool.scripts import sr_common as sc
from tool.scripts import sr_engine as eng
from tool.scripts import sr_run as sr

STATE_VERSION = 1
STATE_FILE = "campaign_state.json"
LOCK_FILE = ".campaign.lock"
PILOT_DIR = Path("checks") / "pilot"
PILOT_STATE_FILE = PILOT_DIR / "pilot_state.json"
PILOT_LOCK_FILE = PILOT_DIR / ".pilot.lock"
RESOURCES_FILE = Path("checks") / "resources.json"
CAMPAIGN_REPORT_FILE = Path("checks") / "campaign.json"
TAIL_LINES = 40

_MEM_UNITS = {
    "b": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12,
    "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4,
}
_MEM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)")
_SIM_TIME_RE = re.compile(
    r"(?:simulation\s+time|model_time_s|model\s+time|current\s+time)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
    re.I,
)
_T_EQ_RE = re.compile(r"\bt\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s\b)?", re.I)
_PCT_RE = re.compile(r"^\s*(?:\*\*\s*INFO\s*:\s*)?(\d{1,3}(?:\.\d+)?)\s*%")
_DFM_ROW_RE = re.compile(r"^\s*(?:\*\*\s*INFO\s*:\s*)?(\d+)d\s+(\d{1,2}):(\d{2}):(\d{2})\s+\d+d\s+\d{1,2}:\d{2}:\d{2}\b")
_NETCDF_LOCK = sr.NETCDF_LOCK


class ResourcePause(sc.SrError):
    pass


class _SerializedEngine:
    """Run backend calls under the process-wide NetCDF lock: backends and validate_run may touch HDF5, which is not thread-safe."""

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        attr = getattr(self._engine, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            with _NETCDF_LOCK:
                return attr(*args, **kwargs)

        return call


class SystemClock:
    def monotonic(self):
        return time.monotonic()

    def sleep(self, seconds):
        time.sleep(seconds)

    def utc_now(self):
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _parse_mem_usage(text):
    part = (text or "").split("/", 1)[0].strip()
    m = _MEM_RE.fullmatch(part)
    if not m:
        return None
    mult = _MEM_UNITS.get(m.group(2).lower())
    return int(float(m.group(1)) * mult) if mult else None


def _cgroup_peak_bytes(cid):
    if not cid:
        return None
    candidates = (
        Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.peak"),
        Path(f"/sys/fs/cgroup/docker/{cid}/memory.peak"),
        Path(f"/sys/fs/cgroup/memory/docker/{cid}/memory.max_usage_in_bytes"),
    )
    for path in candidates:
        try:
            if path.is_file():
                val = path.read_text(encoding="utf-8").strip()
                if val.isdigit():
                    return int(val)
        except OSError:
            continue
    return None


class DockerBackend:
    def start(self, argv, *, name, log_path=None, timeout_s=120):
        cmd = list(argv)
        if len(cmd) >= 2 and cmd[0] == "docker" and cmd[1] == "run" and "-d" not in cmd[2:4]:
            cmd.insert(2, "-d")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise sc.StageError(f"docker start failed for {name}: {exc}") from exc
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or "").strip()[:300]
            raise sc.StageError(f"docker start failed ({proc.returncode}) for {name}: {msg}")
        return (proc.stdout or "").strip() or name

    def inspect(self, name):
        try:
            proc = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return None
        try:
            data = json.loads(proc.stdout)
            return data[0] if isinstance(data, list) and data else data
        except ValueError:
            return None

    def logs(self, name):
        try:
            proc = subprocess.run(["docker", "logs", name], capture_output=True, text=True, errors="replace", timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return (proc.stdout or "") + (proc.stderr or "")

    def memory_bytes(self, name):
        info = self.inspect(name)
        if isinstance(info, dict):
            peak = _cgroup_peak_bytes(info.get("Id"))
            if peak is not None:
                return peak
        try:
            proc = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0:
            return None
        return _parse_mem_usage(proc.stdout.strip())

    def stop(self, name, timeout_s=10):
        try:
            subprocess.run(["docker", "stop", "-t", str(int(timeout_s)), name], capture_output=True, text=True, timeout=int(timeout_s) + 30)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def remove(self, name):
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _host_lscpu():
    try:
        proc = subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise sc.ConfigError(f"cannot read host lscpu topology: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout.strip():
        raise sc.ConfigError(f"lscpu failed: {(proc.stderr or '').strip()}")
    return proc.stdout


def _host_available_memory():
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _dir_bytes(path):
    total = 0
    for base, _, names in os.walk(path):
        for name in names:
            p = Path(base, name)
            try:
                if not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    return total


def _tail(path, lines=TAIL_LINES):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def _rel(root, path):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def parse_model_time(text, clk=None):
    """Highest elapsed simulation time in seconds from DIMR/D-Flow FM log text (the 'Sim. time done' column)."""
    best = None
    dur = float(clk["duration_s"]) if isinstance(clk, dict) and clk.get("duration_s") else None
    for line in (text or "").splitlines():
        val = None
        if m := _DFM_ROW_RE.match(line):
            val = int(m.group(1)) * 86400 + int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        elif m := _SIM_TIME_RE.search(line):
            val = float(m.group(1))
        elif m := _T_EQ_RE.search(line):
            val = float(m.group(1))
        elif dur is not None and (m := _PCT_RE.match(line)):
            pct = float(m.group(1))
            if 0.0 <= pct <= 100.0:
                val = dur * pct / 100.0
        if val is not None and (best is None or val > best):
            best = val
    return best


def validate_template(tpl_dir, mesh):
    """Verify that a template directory is complete and validated, returning its fingerprint."""
    tpl = Path(tpl_dir)
    if not tpl.is_dir():
        raise sc.StageError(f"template for {mesh} missing: {tpl}")
    if not (tpl / "dimr_config_parallel.xml").is_file() or not (tpl / "dflowfm" / "DFM.mdu").is_file():
        raise sc.StageError(f"template for {mesh} lacks dimr_config_parallel.xml or dflowfm/DFM.mdu")
    success_file = tpl / sc.SUCCESS
    manifest_file = tpl / "manifest.json"
    if success_file.is_file():
        try:
            rec = json.loads(success_file.read_text(encoding="utf-8"))
            key = rec["fingerprint"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise sc.StageError(f"template {mesh} has unreadable {sc.SUCCESS}: {exc}") from exc
        if not sc.valid_stage(tpl, key):
            raise sc.StageError(f"template {mesh} failed stage validation ({sc.SUCCESS})")
    elif manifest_file.is_file():
        try:
            man = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise sc.StageError(f"template {mesh} has unreadable manifest.json: {exc}") from exc
        if not isinstance(man, dict) or man.get("ok") is False:
            raise sc.StageError(f"template {mesh} manifest.json is not valid")
        if isinstance(man.get("files"), dict):
            for rel, want in man["files"].items():
                expected = want["sha256"] if isinstance(want, dict) else want
                f = sc.safe_join(tpl, rel)
                if not f.is_file() or sc.file_sha256(f) != expected:
                    raise sc.StageError(f"template {mesh} file mismatch for {rel}")
    else:
        raise sc.StageError(f"template {mesh} is not validated (missing {sc.SUCCESS} and manifest.json)")
    return sc.fingerprint([tpl], {"mesh": mesh})


def load_catalog(sr_root):
    path = Path(sr_root) / "rain" / "events.yaml"
    if not path.is_file():
        raise sc.StageError(f"event catalogue missing: {path}")
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise sc.StageError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("events"), list):
        raise sc.StageError(f"catalogue {path} must define an 'events' list")
    seen = set()
    for ev in doc["events"]:
        eid = sc.safe_id(ev.get("id"))
        if eid in seen:
            raise sc.StageError(f"duplicate event id in catalogue: {eid}")
        seen.add(eid)
        bc_path = sc.safe_join(sr_root, ev.get("bc", ""))
        if not bc_path.is_file():
            raise sc.StageError(f"event {eid}: missing rain BC {bc_path}")
        if ev.get("bc_sha256") != sc.file_sha256(bc_path):
            raise sc.StageError(f"event {eid}: rain BC bc_sha256 drift detected on {bc_path.name}")
    return doc, sc.file_sha256(path)


def run_fingerprint(mesh, event, template_sha256, *, ranks, image_id, dt_s):
    clk = sr.clock(event, dt_s)
    return sc.fingerprint([], {
        "mesh": mesh,
        "event_id": event["id"],
        "bc_sha256": event.get("bc_sha256"),
        "clock": clk,
        "template_sha256": template_sha256,
        "ranks": int(ranks),
        "image_id": image_id,
    })


def make_container_name(mesh, eid, attempt, *, pilot=False):
    prefix = f"sr-pilot-{mesh}-" if pilot else f"sr-{mesh}-"
    suffix = f"-{int(attempt)}"
    raw = f"{prefix}{eid}{suffix}"
    if len(raw) <= 100:
        return sc.safe_id(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    trimmed = f"{prefix}{eid[: max(1, 100 - len(prefix) - len(suffix) - 13)]}-{digest}{suffix}"
    return sc.safe_id(trimmed)


def container_labels(sr_root, mesh, eid, attempt, fp):
    root_hash = hashlib.sha256(str(Path(sr_root).resolve()).encode()).hexdigest()[:16]
    return {
        "sr.owner": "sr_campaign",
        "sr.root": root_hash,
        "sr.mesh": str(mesh),
        "sr.event": str(eid),
        "sr.attempt": str(int(attempt)),
        "sr.fingerprint": str(fp),
    }


def _is_owned(inspect_data, expected_labels):
    if not isinstance(inspect_data, dict):
        return False
    labels = (inspect_data.get("Config") or {}).get("Labels")
    if not isinstance(labels, dict):
        return False
    return all(labels.get(k) == v for k, v in expected_labels.items())


def _empty_entry(fp):
    return {
        "status": "pending",
        "attempt": 0,
        "fingerprint": fp,
        "container": None,
        "started_utc": None,
        "ended_utc": None,
        "last_progress_utc": None,
        "model_time_s": None,
        "exit_code": None,
        "peak_bytes": None,
        "wall_s": None,
        "disk_bytes": None,
        "image_id": None,
        "oom_killed": None,
        "cpus": None,
        "log": None,
        "output": None,
        "validation": None,
        "error": None,
        "note": None,
    }


def _load_state(path):
    path = Path(path)
    if not path.is_file():
        raise sc.StageError(f"campaign state missing (run init first): {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise sc.StageError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or "runs" not in data:
        raise sc.StageError(f"invalid campaign state in {path}")
    return data


def _validation_matches(run_dir, event, dt_s):
    vpath = Path(run_dir) / "validation.json"
    if not vpath.is_file():
        return False
    try:
        rep = json.loads(vpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if rep.get("ok") is not True or rep.get("event") != event["id"]:
        return False
    if rep.get("clock") != sr.clock(event, dt_s):
        return False
    files = rep.get("files") or {}
    return files.get("dflowfm/rainfall.bc") == event.get("bc_sha256")


def _isolate_previous_attempt(run_dir, prev_attempt):
    run_dir = Path(run_dir)
    out = run_dir / sr.OUTPUT
    vpath = run_dir / "validation.json"
    spath = run_dir / "stage.json"
    has_out = out.is_dir() and any(out.iterdir())
    if not has_out and not vpath.exists() and not spath.exists():
        return
    tag = f"failed-attempt-{prev_attempt}" if prev_attempt > 0 else "stale-attempt"
    dest = run_dir / tag
    idx = 1
    while dest.exists():
        idx += 1
        dest = run_dir / f"{tag}-{idx}"
    dest.mkdir(parents=True, exist_ok=True)
    if has_out:
        shutil.move(str(out), str(dest / "output"))
    for extra in (vpath, spath):
        if extra.is_file():
            shutil.move(str(extra), str(dest / extra.name))


def _collect_stall_evidence(run_dir, attempt, log_path, reason, clock):
    out = Path(run_dir) / sr.OUTPUT
    dia_tails = {}
    if out.is_dir():
        for dia in sorted(out.glob("DFM_*.dia")):
            dia_tails[dia.name] = _tail(dia)
    evidence = {
        "attempt": attempt,
        "recorded_utc": clock.utc_now(),
        "reason": reason,
        "log_tail": _tail(log_path),
        "dia_tails": dia_tails,
    }
    sc.atomic_json(Path(run_dir) / f"stall-attempt-{attempt}.json", evidence)
    return evidence


def _validate_and_finalize(entry, *, run_dir, event, cfg, clock, start_mono, exit_code, oom_killed, image_id,
                           peak_bytes, inspect_data, labels, engine, expect_mesh=None):
    sr_root = cfg["sr_root"]
    ranks = int(cfg.get("ranks", 20))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    crs = cfg.get("crs", sr.CRS)
    clk = sr.clock(event, dt_s)

    wall_s = round(max(0.0, clock.monotonic() - start_mono), 3)
    if wall_s == 0.0 and entry.get("started_utc"):
        try:
            wall_s = round(max(0.0, (_parse_utc(clock.utc_now()) - _parse_utc(entry["started_utc"])).total_seconds()), 3)
        except ValueError:
            pass
    disk_bytes = _dir_bytes(run_dir) if Path(run_dir).is_dir() else None
    entry.update({
        "ended_utc": clock.utc_now(),
        "exit_code": exit_code,
        "oom_killed": oom_killed,
        "image_id": image_id or entry.get("image_id"),
        "peak_bytes": peak_bytes if peak_bytes is not None else entry.get("peak_bytes"),
        "wall_s": wall_s,
        "disk_bytes": disk_bytes,
    })

    if inspect_data is not None:
        sc.atomic_json(Path(run_dir) / f"evidence-attempt-{entry['attempt']}.json", {
            "container": entry.get("container"),
            "exit_code": exit_code,
            "oom_killed": oom_killed,
            "image_id": entry.get("image_id"),
            "peak_bytes": entry.get("peak_bytes"),
            "disk_bytes": disk_bytes,
            "wall_s": wall_s,
            "inspect": inspect_data,
        })
        if _is_owned(inspect_data, labels):
            engine.remove(entry["container"])

    if oom_killed or exit_code == 137:
        entry["status"] = "failed"
        entry["oom_killed"] = True
        entry["error"] = f"OOM killed (exit_code={exit_code})"
        return entry
    if exit_code not in (0, None):
        entry["status"] = "failed"
        entry["error"] = f"engine exited with code {exit_code}"
        return entry

    with _NETCDF_LOCK:
        rep = sr.validate_run(run_dir, event, ranks, crs=crs, dt_s=dt_s, expect_mesh=expect_mesh)
    entry["validation"] = _rel(sr_root, Path(run_dir) / "validation.json")
    if rep["ok"]:
        entry["status"] = "done"
        entry["error"] = None
        if exit_code is None:
            entry["note"] = "recovered after lost process: outputs validated, engine exit code not observed"
        entry["model_time_s"] = max(entry.get("model_time_s") or 0, clk["duration_s"])
    else:
        entry["status"] = "failed"
        entry["error"] = "validation failed: " + "; ".join(rep["errors"][:3])
    return entry


def _monitor_container(entry, *, run_dir, event, cfg, engine, clock, labels, start_mono, save, expect_mesh=None):
    wd = cfg.get("watchdog") or {}
    init_grace_s = float(wd.get("init_grace_s", 900))
    stall_timeout_s = float(wd.get("stall_timeout_s", 1800))
    poll_s = float(wd.get("poll_s", (cfg.get("jobs") or {}).get("poll_s", 10)))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    clk = sr.clock(event, dt_s)

    cname = entry["container"]
    log_path = Path(cfg["sr_root"]) / entry["log"] if entry.get("log") else Path(run_dir) / f"attempt-{entry['attempt']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    last_model_time = entry.get("model_time_s")
    last_progress_mono = start_mono
    peak_bytes = entry.get("peak_bytes")

    while True:
        info = engine.inspect(cname)
        log_text = engine.logs(cname) if info is not None else ""
        if log_text:
            log_path.write_text(log_text, encoding="utf-8")
        mem = engine.memory_bytes(cname) if info is not None else None
        if mem is not None:
            peak_bytes = max(peak_bytes or 0, mem)
            entry["peak_bytes"] = peak_bytes

        parsed = parse_model_time(log_text, clk)
        now = clock.monotonic()
        if parsed is not None and (last_model_time is None or parsed > last_model_time):
            last_model_time = parsed
            last_progress_mono = now
            entry["model_time_s"] = parsed
            entry["last_progress_utc"] = clock.utc_now()
            if save:
                save()

        if info is None:
            return _validate_and_finalize(
                entry, run_dir=run_dir, event=event, cfg=cfg, clock=clock, start_mono=start_mono,
                exit_code=None, oom_killed=None, image_id=entry.get("image_id"),
                peak_bytes=peak_bytes, inspect_data=None, labels=labels, engine=engine, expect_mesh=expect_mesh,
            )

        if not _is_owned(info, labels):
            entry["status"] = "failed"
            entry["ended_utc"] = clock.utc_now()
            entry["error"] = f"foreign container name collision: {cname}"
            if save:
                save()
            return entry

        state = info.get("State") or {}
        if not state.get("Running"):
            return _validate_and_finalize(
                entry, run_dir=run_dir, event=event, cfg=cfg, clock=clock, start_mono=start_mono,
                exit_code=state.get("ExitCode"), oom_killed=bool(state.get("OOMKilled")),
                image_id=info.get("Image"), peak_bytes=peak_bytes, inspect_data=info,
                labels=labels, engine=engine, expect_mesh=expect_mesh,
            )

        stalled = None
        if last_model_time is None and (now - start_mono) > init_grace_s:
            stalled = f"watchdog stall: no model time within init_grace_s ({init_grace_s:g}s)"
        elif last_model_time is not None and (now - last_progress_mono) > stall_timeout_s:
            stalled = f"watchdog stall: model time stuck at {last_model_time:g}s for >{stall_timeout_s:g}s"

        if stalled:
            _collect_stall_evidence(run_dir, entry["attempt"], log_path, stalled, clock)
            if _is_owned(info, labels):
                engine.stop(cname)
            final_log = engine.logs(cname)
            if final_log:
                log_path.write_text(final_log, encoding="utf-8")
            final_info = engine.inspect(cname) or info
            final_state = final_info.get("State") or {}
            final_mem = engine.memory_bytes(cname)
            if final_mem is not None:
                peak_bytes = max(peak_bytes or 0, final_mem)
            entry.update({
                "status": "failed",
                "ended_utc": clock.utc_now(),
                "exit_code": final_state.get("ExitCode"),
                "oom_killed": bool(final_state.get("OOMKilled")),
                "image_id": final_info.get("Image") or entry.get("image_id"),
                "peak_bytes": peak_bytes,
                "wall_s": round(max(0.0, clock.monotonic() - start_mono), 3),
                "disk_bytes": _dir_bytes(run_dir) if Path(run_dir).is_dir() else None,
                "error": stalled,
            })
            if _is_owned(final_info, labels):
                engine.remove(cname)
            if save:
                save()
            return entry

        clock.sleep(poll_s)


def reconcile(state, engine, *, cfg=None, catalog=None, clock=None, save=None, mesh=None, pilot=False):
    """Reconcile any 'running' entries against live containers and on-disk outputs."""
    clock = clock or SystemClock()
    events_by_id = {e["id"]: e for e in (catalog or {}).get("events", [])}
    meshes = (mesh,) if mesh else tuple(state.get("runs", {}).keys())
    changed = False

    for m in meshes:
        runs = state.get("runs", {}).get(m, {})
        for eid, entry in runs.items():
            if entry.get("status") != "running":
                continue
            cname = entry.get("container")
            attempt = int(entry.get("attempt", 0))
            fp = entry.get("fingerprint", "")
            sr_root = cfg["sr_root"] if cfg else None
            labels = container_labels(sr_root, m, eid, attempt, fp) if sr_root else {"sr.owner": "sr_campaign", "sr.mesh": m, "sr.event": eid, "sr.attempt": str(attempt)}
            info = engine.inspect(cname) if cname else None

            if info is not None:
                if not _is_owned(info, labels):
                    entry["status"] = "failed"
                    entry["ended_utc"] = clock.utc_now()
                    entry["error"] = f"foreign container name collision: {cname}"
                    changed = True
                    continue
                cstate = info.get("State") or {}
                if cstate.get("Running"):
                    log_text = engine.logs(cname)
                    if log_text and sr_root and entry.get("log"):
                        lp = Path(sr_root) / entry["log"]
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        lp.write_text(log_text, encoding="utf-8")
                    ev = events_by_id.get(eid)
                    clk = sr.clock(ev, int(cfg.get("dt_s", sr.DT_S))) if (ev and cfg) else None
                    parsed = parse_model_time(log_text, clk)
                    if parsed is not None and (entry.get("model_time_s") is None or parsed > entry["model_time_s"]):
                        entry["model_time_s"] = parsed
                        entry["last_progress_utc"] = clock.utc_now()
                        changed = True
                    mem = engine.memory_bytes(cname)
                    if mem is not None and (entry.get("peak_bytes") is None or mem > entry["peak_bytes"]):
                        entry["peak_bytes"] = mem
                        changed = True
                    continue

                if sr_root and entry.get("log"):
                    log_text = engine.logs(cname)
                    if log_text:
                        lp = Path(sr_root) / entry["log"]
                        lp.parent.mkdir(parents=True, exist_ok=True)
                        lp.write_text(log_text, encoding="utf-8")
                mem = engine.memory_bytes(cname)
                peak = max(entry.get("peak_bytes") or 0, mem) if mem is not None else entry.get("peak_bytes")
                ev = events_by_id.get(eid)
                if cfg and ev:
                    run_dir = (sr_root / PILOT_DIR / m) if pilot else sc.safe_join(sr_root, f"runs/{m}/{eid}")
                    _validate_and_finalize(
                        entry, run_dir=run_dir, event=ev, cfg=cfg, clock=clock, start_mono=clock.monotonic(),
                        exit_code=cstate.get("ExitCode"), oom_killed=bool(cstate.get("OOMKilled")),
                        image_id=info.get("Image"), peak_bytes=peak, inspect_data=info,
                        labels=labels, engine=engine,
                    )
                else:
                    engine.remove(cname)
                    ec = cstate.get("ExitCode")
                    oom = bool(cstate.get("OOMKilled"))
                    entry.update({"ended_utc": clock.utc_now(), "exit_code": ec, "oom_killed": oom, "peak_bytes": peak})
                    if oom or ec != 0:
                        entry["status"] = "failed"
                        entry["error"] = f"container exited with code {ec}"
                    else:
                        entry["status"] = "done"
                        entry["error"] = None
                changed = True
            else:
                ev = events_by_id.get(eid)
                if cfg and ev:
                    run_dir = (sr_root / PILOT_DIR / m) if pilot else sc.safe_join(sr_root, f"runs/{m}/{eid}")
                    _validate_and_finalize(
                        entry, run_dir=run_dir, event=ev, cfg=cfg, clock=clock, start_mono=clock.monotonic(),
                        exit_code=None, oom_killed=None, image_id=entry.get("image_id"),
                        peak_bytes=entry.get("peak_bytes"), inspect_data=None,
                        labels=labels, engine=engine,
                    )
                    if entry["status"] == "failed":
                        entry["error"] = f"lost container {cname}: {entry['error']}"
                else:
                    entry["status"] = "failed"
                    entry["ended_utc"] = clock.utc_now()
                    entry["error"] = f"lost container {cname} and no validation context"
                changed = True

    if changed and save:
        save(state)
    return state


def _resolve_cpu_slots(jobs, cpu_sets, topology, ranks):
    jobs = int(jobs)
    if jobs < 1:
        raise sc.ConfigError(f"jobs must be >= 1 (got {jobs})")
    if jobs == 1:
        if cpu_sets:
            validated = eng.validate_disjoint_cpu_sets(cpu_sets, min_cpus=ranks, topology=topology)
            return [validated[0]]
        return [None]
    if not cpu_sets or len(cpu_sets) < jobs:
        raise sc.ConfigError(f"jobs={jobs} requires at least {jobs} disjoint cpu_sets")
    topo = _host_lscpu() if topology is None else topology
    validated = eng.validate_disjoint_cpu_sets(cpu_sets[:jobs], min_cpus=ranks, topology=topo)
    return validated


def schedule(
    state,
    jobs,
    *,
    mesh="coarse",
    events=None,
    retry_failed=False,
    only_event=None,
    expected_fingerprints=None,
    partner_fingerprints=None,
    cpu_sets=None,
    topology=None,
    ranks=None,
    skip=(),
    inflight=None,
):
    """Select runnable events for `mesh` into free slots, enforcing coarse-before-fine and disjoint cores.

    `skip` holds events already attempted in this invocation; `inflight` maps launched-but-unpersisted events to their cpus.
    """
    if mesh not in sr.MESHES:
        raise sc.ConfigError(f"mesh must be one of {sr.MESHES} (got {mesh!r})")
    slot_cpus = _resolve_cpu_slots(jobs, cpu_sets, topology, ranks)
    runs = state.get("runs", {}).get(mesh, {})
    coarse_runs = state.get("runs", {}).get("coarse", {})
    inflight = dict(inflight or {})

    active_ids = {eid for eid, entry in runs.items() if entry.get("status") == "running"} | set(inflight)
    busy_cpus = {runs[eid]["cpus"] for eid in active_ids if eid in runs and runs[eid].get("cpus")}
    busy_cpus |= {c for c in inflight.values() if c}

    free_slots = [(idx, cpu) for idx, cpu in enumerate(slot_cpus) if cpu is None or cpu not in busy_cpus]
    capacity = max(0, int(jobs) - len(active_ids))
    if capacity == 0:
        return []

    ordered_ids = [e["id"] for e in events] if events is not None else list(runs.keys())
    planned = []
    for eid in ordered_ids:
        if len(planned) >= capacity or not free_slots:
            break
        if only_event and eid != only_event:
            continue
        if eid in skip or eid in active_ids:
            continue
        entry = runs.get(eid)
        if entry is None:
            continue
        status = entry.get("status")
        if status == "done":
            if expected_fingerprints is None or entry.get("fingerprint") == expected_fingerprints.get(eid):
                continue
        if status == "failed" and not retry_failed:
            continue
        if mesh == "fine":
            partner = coarse_runs.get(eid)
            if not partner or partner.get("status") != "done" or partner.get("error") is not None:
                continue
            if partner_fingerprints is not None and partner.get("fingerprint") != partner_fingerprints.get(eid):
                continue
        slot_idx, cpus = free_slots.pop(0)
        planned.append({"mesh": mesh, "event_id": eid, "slot": slot_idx, "cpus": cpus})
    return planned


def run_one(
    mesh,
    event,
    slot,
    *,
    cfg,
    state,
    state_path,
    engine=None,
    clock=None,
    template_dir=None,
    template_sha256=None,
    run_root=None,
    cpus=None,
    retry_failed=False,
    pilot=False,
    expect_mesh=None,
    disk_free_fn=None,
    state_lock=None,
):
    """Run or reattach a single (mesh, event) in `slot`, persisting state transitions atomically."""
    if mesh not in sr.MESHES:
        raise sc.ConfigError(f"mesh must be one of {sr.MESHES} (got {mesh!r})")
    eid = sc.safe_id(event["id"])
    sr_root = cfg["sr_root"]
    engine = engine or DockerBackend()
    clock = clock or SystemClock()
    tpl_dir = Path(template_dir) if template_dir else sr_root / "template" / mesh
    tpl_sha = template_sha256 or validate_template(tpl_dir, mesh)
    ranks = int(cfg.get("ranks", 20))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    image_id = eng.resolve_image(cfg)
    expected_fp = run_fingerprint(mesh, event, tpl_sha, ranks=ranks, image_id=image_id, dt_s=dt_s)
    run_dir = Path(run_root) if run_root else (sr_root / PILOT_DIR / mesh if pilot else sc.safe_join(sr_root, f"runs/{mesh}/{eid}"))

    bc_path = sc.safe_join(sr_root, event["bc"]) if not Path(event["bc"]).is_absolute() else Path(event["bc"])
    if not bc_path.is_file() or sc.file_sha256(bc_path) != event.get("bc_sha256"):
        raise sc.StageError(f"event {eid}: rain BC bc_sha256 drift detected")

    def persist():
        if state_lock:
            with state_lock:
                sc.atomic_json(state_path, state)
        else:
            sc.atomic_json(state_path, state)

    entry = state["runs"].setdefault(mesh, {}).setdefault(eid, _empty_entry(expected_fp))

    if entry.get("status") == "done" and entry.get("fingerprint") == expected_fp and _validation_matches(run_dir, event, dt_s):
        return entry

    if entry.get("status") == "failed" and not retry_failed:
        return entry

    if entry.get("status") == "running" and entry.get("container"):
        labels = container_labels(sr_root, mesh, eid, entry["attempt"], entry["fingerprint"])
        _monitor_container(
            entry, run_dir=run_dir, event=event, cfg=cfg, engine=engine, clock=clock,
            labels=labels, start_mono=clock.monotonic(), save=persist, expect_mesh=expect_mesh,
        )
        persist()
        return entry

    free_fn = disk_free_fn or (lambda p: shutil.disk_usage(p).free)
    reserve_disk = int((cfg.get("reserve_bytes") or {}).get("disk", 0))
    free_bytes = free_fn(sr_root)
    if reserve_disk > 0 and free_bytes < reserve_disk:
        raise ResourcePause(f"free disk {free_bytes} bytes < reserve_bytes.disk {reserve_disk}")

    prev_attempt = int(entry.get("attempt", 0))
    _isolate_previous_attempt(run_dir, prev_attempt)
    sr.stage_run(tpl_dir, event, run_dir, root=sr_root, dt_s=dt_s)

    attempt = prev_attempt + 1
    cname = make_container_name(mesh, eid, attempt, pilot=pilot)
    labels = container_labels(sr_root, mesh, eid, attempt, expected_fp)
    log_path = run_dir / f"attempt-{attempt}.log"
    start_mono = clock.monotonic()

    # Persist attempt identity before launching Docker so crash recovery sees it
    entry.update({
        "status": "running",
        "attempt": attempt,
        "fingerprint": expected_fp,
        "container": cname,
        "started_utc": clock.utc_now(),
        "ended_utc": None,
        "last_progress_utc": None,
        "model_time_s": None,
        "exit_code": None,
        "peak_bytes": None,
        "wall_s": None,
        "disk_bytes": None,
        "image_id": image_id,
        "oom_killed": None,
        "cpus": cpus,
        "log": _rel(sr_root, log_path),
        "output": _rel(sr_root, run_dir / sr.OUTPUT),
        "validation": _rel(sr_root, run_dir / "validation.json"),
        "error": None,
        "note": None,
    })
    persist()

    mount = sr.template_mount(tpl_dir, run_dir)
    argv = eng.docker_argv(
        cfg, run_dir, "run", cname, cpus=cpus, extra_mounts=[mount], ranks=ranks, labels=labels, rm=False,
    )
    launch_timeout = float((cfg.get("jobs") or {}).get("launch_timeout_s", 120))
    try:
        engine.start(argv, name=cname, log_path=log_path, timeout_s=launch_timeout)
    except Exception as exc:
        info = engine.inspect(cname)
        entry.update({
            "status": "failed",
            "ended_utc": clock.utc_now(),
            "wall_s": round(max(0.0, clock.monotonic() - start_mono), 3),
            "error": str(exc),
        })
        if info is not None and _is_owned(info, labels):
            engine.remove(cname)
        persist()
        return entry

    _monitor_container(
        entry, run_dir=run_dir, event=event, cfg=cfg, engine=engine, clock=clock,
        labels=labels, start_mono=start_mono, save=persist, expect_mesh=expect_mesh,
    )
    persist()
    return entry


def _carry_over(old_runs, m, ev, fp, run_dir, dt_s):
    """Keep a done run whose inputs still match, else start fresh keeping the attempt counter."""
    old = (old_runs.get(m) or {}).get(ev["id"])
    if old is None:
        return _empty_entry(fp)
    if old.get("status") == "done" and old.get("fingerprint") == fp and _validation_matches(run_dir, ev, dt_s):
        return old
    fresh = _empty_entry(fp)
    fresh["attempt"] = int(old.get("attempt", 0))
    return fresh


def init_campaign(cfg, *, reinit=False):
    sr_root = cfg["sr_root"]
    state_path = sr_root / STATE_FILE
    with sc.stage_lock(sr_root / LOCK_FILE):
        catalog, cat_sha = load_catalog(sr_root)
        tpl_sha = {m: validate_template(sr_root / "template" / m, m) for m in sr.MESHES}
        ranks = int(cfg.get("ranks", 20))
        dt_s = int(cfg.get("dt_s", sr.DT_S))
        image_id = eng.resolve_image(cfg)
        max_parallel = int((cfg.get("jobs") or {}).get("max_parallel", 1))

        state = _load_state(state_path) if state_path.is_file() else None
        drifted = state is not None and (state.get("catalog_sha256") != cat_sha or state.get("template_sha256") != tpl_sha)
        if drifted and not reinit:
            raise sc.StageError("catalogue or template fingerprint drifted since campaign init (use init --reinit to keep matching done runs)")
        if drifted:
            live = [f"{m}/{eid}" for m, runs in state["runs"].items() for eid, e in runs.items() if e.get("status") == "running"]
            if live:
                raise sc.StageError(f"cannot reinit while runs are marked running (resume them first): {live}")
        if state is None or drifted:
            old_runs = state["runs"] if state else {}
            state = {
                "version": STATE_VERSION,
                "catalog_sha256": cat_sha,
                "template_sha256": tpl_sha,
                "max_parallel": max_parallel,
                "runs": {m: {} for m in sr.MESHES},
            }
        else:
            old_runs = state["runs"]

        for m in sr.MESHES:
            runs = state["runs"].setdefault(m, {})
            for ev in catalog["events"]:
                eid = ev["id"]
                if eid in runs:
                    continue
                fp = run_fingerprint(m, ev, tpl_sha[m], ranks=ranks, image_id=image_id, dt_s=dt_s)
                runs[eid] = _carry_over(old_runs, m, ev, fp, sc.safe_join(sr_root, f"runs/{m}/{eid}"), dt_s)
        sc.atomic_json(state_path, state)
        return state


def run_campaign(
    cfg,
    mesh,
    *,
    jobs=None,
    only_event=None,
    retry_failed=False,
    engine=None,
    clock=None,
    topology=None,
    disk_free_fn=None,
):
    if mesh not in sr.MESHES:
        raise sc.ConfigError(f"mesh must be one of {sr.MESHES} (got {mesh!r})")
    sr_root = cfg["sr_root"]
    state_path = sr_root / STATE_FILE
    engine = engine or DockerBackend()
    clock = clock or SystemClock()
    n_jobs = int((cfg.get("jobs") or {}).get("max_parallel", 1) if jobs is None else jobs)
    ranks = int(cfg.get("ranks", 20))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    image_id = eng.resolve_image(cfg)

    with sc.stage_lock(sr_root / LOCK_FILE):
        state = _load_state(state_path)
        catalog, cat_sha = load_catalog(sr_root)
        tpl_dir = sr_root / "template" / mesh
        tpl_sha = validate_template(tpl_dir, mesh)
        if state.get("catalog_sha256") != cat_sha:
            raise sc.StageError("catalogue fingerprint drift detected since init")
        if (state.get("template_sha256") or {}).get(mesh) != tpl_sha:
            raise sc.StageError(f"template {mesh} fingerprint drift detected since init")

        events = catalog["events"]
        by_id = {e["id"]: e for e in events}
        if only_event is not None and sc.safe_id(only_event) not in by_id:
            raise sc.StageError(f"event {only_event!r} is not in the catalogue")

        expected_fps = {e["id"]: run_fingerprint(mesh, e, tpl_sha, ranks=ranks, image_id=image_id, dt_s=dt_s) for e in events}
        partner_fps = None
        if mesh == "fine":
            coarse_sha = validate_template(sr_root / "template" / "coarse", "coarse")
            partner_fps = {e["id"]: run_fingerprint("coarse", e, coarse_sha, ranks=ranks, image_id=image_id, dt_s=dt_s) for e in events}
        state_lock = threading.Lock()

        def save(s):
            with state_lock:
                sc.atomic_json(state_path, s)

        reconcile(state, engine, cfg=cfg, catalog=catalog, clock=clock, save=save, mesh=mesh)

        state["max_parallel"] = n_jobs
        cpu_sets = cfg.get("cpu_sets") or []
        _resolve_cpu_slots(n_jobs, cpu_sets, topology, ranks)

        engine = _SerializedEngine(engine)
        results = queue.Queue()
        inflight = {}
        attempted = set()

        def launch(eid, slot, cpus):
            def body():
                try:
                    ent = run_one(
                        mesh, by_id[eid], slot, cfg=cfg, state=state, state_path=state_path, engine=engine, clock=clock,
                        template_dir=tpl_dir, template_sha256=tpl_sha, cpus=cpus, retry_failed=retry_failed,
                        disk_free_fn=disk_free_fn, state_lock=state_lock,
                    )
                    results.put((eid, ent, None))
                except BaseException as exc:
                    results.put((eid, None, exc))

            inflight[eid] = cpus
            attempted.add(eid)
            threading.Thread(target=body, name=f"sr-{mesh}-{eid}", daemon=True).start()

        live = [
            (eid, ent) for eid, ent in state["runs"].get(mesh, {}).items()
            if ent.get("status") == "running" and (only_event is None or eid == only_event)
        ]
        for slot, (eid, ent) in enumerate(live):
            launch(eid, slot, ent.get("cpus"))

        paused = False
        while True:
            if not paused:
                for item in schedule(
                    state, n_jobs, mesh=mesh, events=events, retry_failed=retry_failed, only_event=only_event,
                    expected_fingerprints=expected_fps, partner_fingerprints=partner_fps, cpu_sets=cpu_sets,
                    topology=topology, ranks=ranks, skip=attempted, inflight=inflight,
                ):
                    launch(item["event_id"], item["slot"], item["cpus"])
            if not inflight:
                break
            try:
                eid, ent, exc = results.get(timeout=0.5)
            except queue.Empty:
                continue
            inflight.pop(eid, None)
            if isinstance(exc, ResourcePause):
                paused = True
            elif exc is not None:
                raise exc
            elif ent.get("oom_killed"):
                paused = True
        return state


def pilot_event(sr_root, *, rate_mm_h=50.0, duration_h=3):
    """Build and write the deterministic uniform stress-case forcing for Stage 5 pilots."""
    pdir = Path(sr_root) / PILOT_DIR
    pdir.mkdir(parents=True, exist_ok=True)
    bc_path = pdir / "pilot_rain.bc"
    dur = int(duration_h) * 3600
    rate_day = float(rate_mm_h) * 24.0
    rows = [(0.0, rate_day)] + [(float(h * 3600), rate_day) for h in range(1, int(duration_h) + 1)]
    text = (
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n[Forcing]\nname = global\n"
        "function = timeseries\ntimeInterpolation = block-To\noffset = 0.0\nfactor = 1.0\n"
        "quantity = time\nunit = seconds since 2026-01-01 00:00:00\n"
        "quantity = rainfall\nunit = mm day-1\n"
        + "".join(f"{t:.1f} {v!r}\n" for t, v in rows)
    )
    bc_path.write_bytes(text.encode("utf-8"))
    return {
        "id": "pilot_uniform_50mmh_3h",
        "start_utc": "2026-01-01T00:00:00Z",
        "end_utc": f"2026-01-01T{int(duration_h):02d}:00:00Z",
        "duration_s": dur,
        "hourly_mm": [float(rate_mm_h)] * int(duration_h),
        "total_mm": float(rate_mm_h) * int(duration_h),
        "bc": (PILOT_DIR / "pilot_rain.bc").as_posix(),
        "bc_sha256": sc.file_sha256(bc_path),
    }


def run_pilot(cfg, mesh, *, engine=None, clock=None, disk_free_fn=None, topology=None):
    """Run an isolated Stage 5 pilot outside campaign_state.json and record measured resources."""
    if mesh not in sr.MESHES:
        raise sc.ConfigError(f"mesh must be one of {sr.MESHES} (got {mesh!r})")
    sr_root = cfg["sr_root"]
    state_path = sr_root / PILOT_STATE_FILE
    resources_path = sr_root / RESOURCES_FILE
    engine = engine or DockerBackend()
    clock = clock or SystemClock()
    ranks = int(cfg.get("ranks", 20))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    image_id = eng.resolve_image(cfg)
    pilot_cpus = _resolve_cpu_slots(1, cfg.get("cpu_sets") or [], topology, ranks)[0]

    with sc.stage_lock(sr_root / PILOT_LOCK_FILE):
        tpl_dir = sr_root / "template" / mesh
        tpl_before = validate_template(tpl_dir, mesh)
        ev = pilot_event(sr_root)
        fp = run_fingerprint(mesh, ev, tpl_before, ranks=ranks, image_id=image_id, dt_s=dt_s)
        if state_path.is_file():
            state = _load_state(state_path)
        else:
            state = {"version": STATE_VERSION, "pilot": True, "template_sha256": {}, "runs": {m: {} for m in sr.MESHES}}
        state["template_sha256"][mesh] = tpl_before
        state["runs"].setdefault(mesh, {}).setdefault(ev["id"], _empty_entry(fp))

        entry = run_one(
            mesh, ev, 0, cfg=cfg, state=state, state_path=state_path, engine=engine, clock=clock,
            template_dir=tpl_dir, template_sha256=tpl_before, run_root=sr_root / PILOT_DIR / mesh,
            cpus=pilot_cpus, retry_failed=True, pilot=True, disk_free_fn=disk_free_fn,
        )
        tpl_after = validate_template(tpl_dir, mesh)
        tpl_unchanged = tpl_before == tpl_after

        resources = json.loads(resources_path.read_text(encoding="utf-8")) if resources_path.is_file() else {}
        avail_mem = _host_available_memory()
        headroom = int((cfg.get("reserve_bytes") or {}).get("memory", 10 * 1024**3))
        peak = entry.get("peak_bytes")
        rec_parallel = 1
        if peak is not None and avail_mem is not None and (2 * peak + headroom) <= avail_mem:
            try:
                cores = len(set(eng.parse_lscpu_topology(_host_lscpu()).values()))
                if cores >= 2 * ranks:
                    rec_parallel = 2
            except sc.ConfigError:
                rec_parallel = 1
        resources[mesh] = {
            "ok": entry.get("status") == "done" and tpl_unchanged,
            "event": ev["id"],
            "peak_bytes": peak,
            "wall_s": entry.get("wall_s"),
            "disk_bytes": entry.get("disk_bytes"),
            "template_sha256": tpl_after,
            "template_unchanged": tpl_unchanged,
            "recommended_max_parallel": rec_parallel,
            "recorded_utc": clock.utc_now(),
        }
        sc.atomic_json(resources_path, resources)
        return resources[mesh]


def campaign_status(cfg):
    state = _load_state(cfg["sr_root"] / STATE_FILE)
    counts = {}
    failed = {}
    running = {}
    for m in sr.MESHES:
        runs = state.get("runs", {}).get(m, {})
        c = {"pending": 0, "running": 0, "done": 0, "failed": 0}
        for eid, ent in runs.items():
            st = ent.get("status", "pending")
            c[st] = c.get(st, 0) + 1
            if st == "failed":
                failed.setdefault(m, {})[eid] = ent.get("error")
            elif st == "running":
                running.setdefault(m, {})[eid] = ent.get("container")
        counts[m] = c
    return {
        "version": state.get("version"),
        "catalog_sha256": state.get("catalog_sha256"),
        "max_parallel": state.get("max_parallel"),
        "counts": counts,
        "running": running,
        "failed": failed,
    }


def verify_campaign(cfg):
    sr_root = cfg["sr_root"]
    errors = []
    state = _load_state(sr_root / STATE_FILE)
    catalog, cat_sha = load_catalog(sr_root)
    if state.get("catalog_sha256") != cat_sha:
        errors.append("catalog_sha256 mismatch between campaign_state.json and events.yaml")

    ranks = int(cfg.get("ranks", 20))
    dt_s = int(cfg.get("dt_s", sr.DT_S))
    image_id = eng.resolve_image(cfg)
    tpl_sha = {}
    for m in sr.MESHES:
        try:
            tpl_sha[m] = validate_template(sr_root / "template" / m, m)
        except sc.SrError as exc:
            errors.append(str(exc))
            continue
        if (state.get("template_sha256") or {}).get(m) != tpl_sha[m]:
            errors.append(f"template {m} sha256 changed since campaign init")

    events = catalog["events"]
    expected_ids = {e["id"] for e in events}
    for m in sr.MESHES:
        extra = sorted(set(state.get("runs", {}).get(m, {})) - expected_ids)
        if extra:
            errors.append(f"{m}: uncatalogued runs present: {extra}")

    verified_pairs = 0
    mesh_ids = {}
    for ev in events:
        eid = ev["id"]
        times_by_mesh = {}
        ok_both = True
        for m in sr.MESHES:
            ent = (state.get("runs", {}).get(m) or {}).get(eid)
            if ent is None:
                errors.append(f"{m}/{eid}: missing from campaign_state.json")
                ok_both = False
                continue
            if ent.get("status") != "done" or ent.get("error") is not None:
                errors.append(f"{m}/{eid}: status={ent.get('status')!r} error={ent.get('error')!r}")
                ok_both = False
                continue
            if m in tpl_sha:
                want_fp = run_fingerprint(m, ev, tpl_sha[m], ranks=ranks, image_id=image_id, dt_s=dt_s)
                if ent.get("fingerprint") != want_fp:
                    errors.append(f"{m}/{eid}: fingerprint mismatch (input drift)")
                    ok_both = False
            vpath = sc.safe_join(sr_root, ent.get("validation") or f"runs/{m}/{eid}/validation.json")
            if not vpath.is_file():
                errors.append(f"{m}/{eid}: missing validation.json")
                ok_both = False
                continue
            try:
                vrep = json.loads(vpath.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                errors.append(f"{m}/{eid}: unreadable validation.json: {exc}")
                ok_both = False
                continue
            if vrep.get("ok") is not True:
                errors.append(f"{m}/{eid}: validation.json ok is not True")
                ok_both = False
                continue
            if (vrep.get("files") or {}).get("dflowfm/rainfall.bc") != ev.get("bc_sha256"):
                errors.append(f"{m}/{eid}: validated rainfall.bc hash differs from catalogue")
                ok_both = False
            msha = vrep.get("mesh_sha256")
            if msha is not None:
                prev_msha = mesh_ids.setdefault(m, msha)
                if msha != prev_msha:
                    errors.append(f"{m}/{eid}: mesh_sha256 differs from earlier {m} runs")
                    ok_both = False
            times_by_mesh[m] = vrep.get("times_utc")
        if ok_both and len(times_by_mesh) == 2:
            if times_by_mesh["coarse"] != times_by_mesh["fine"]:
                errors.append(f"{eid}: coarse/fine partner times_utc mismatch")
            else:
                verified_pairs += 1

    report = {
        "ok": not errors,
        "events_total": len(events),
        "verified_pairs": verified_pairs,
        "catalog_sha256": cat_sha,
        "template_sha256": tpl_sha,
        "errors": errors,
    }
    sc.atomic_json(sr_root / CAMPAIGN_REPORT_FILE, report)
    return report


def require_parallel_allowed(cfg, mesh, jobs):
    """Refuse more than one job unless the pilot's resources.json says that many fit."""
    if int(jobs) < 2:
        return
    path = cfg["sr_root"] / RESOURCES_FILE
    try:
        res = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise sc.ConfigError(f"--jobs {jobs} needs pilot measurements in {path}: {exc}") from exc
    recs = {m: res[m] for m in sr.MESHES if isinstance(res.get(m), dict)}
    if mesh not in recs:
        raise sc.ConfigError(f"--jobs {jobs} refused: no pilot measurement for mesh {mesh} in {path}")
    for m, rec in recs.items():
        if rec.get("ok") is not True or int(rec.get("recommended_max_parallel") or 1) < int(jobs):
            raise sc.ConfigError(f"--jobs {jobs} refused: pilot {m} recommends {rec.get('recommended_max_parallel')} job(s) (ok={rec.get('ok')})")


def _cmd_init(cfg, args):
    state = init_campaign(cfg, reinit=args.reinit)
    print(json.dumps({"ok": True, "events": len(state["runs"]["coarse"]), "catalog_sha256": state["catalog_sha256"]}, indent=2))
    return 0


def _cmd_pilot(cfg, args):
    rep = run_pilot(cfg, args.mesh)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep.get("ok") else 1


def _cmd_run(cfg, args):
    jobs = int((cfg.get("jobs") or {}).get("max_parallel", 1) if args.jobs is None else args.jobs)
    require_parallel_allowed(cfg, args.mesh, jobs)
    state = run_campaign(cfg, args.mesh, jobs=jobs, only_event=args.event, retry_failed=args.retry_failed)
    runs = state["runs"].get(args.mesh, {})
    target = [runs[args.event]] if args.event else list(runs.values())
    counts = {s: sum(1 for r in target if r.get("status") == s) for s in ("pending", "running", "done", "failed")}
    print(json.dumps({"mesh": args.mesh, "counts": counts}, indent=2, sort_keys=True))
    return 0 if counts["failed"] == 0 and counts["pending"] == 0 and counts["running"] == 0 else 1


def _cmd_status(cfg, args):
    print(json.dumps(campaign_status(cfg), indent=2, sort_keys=True))
    return 0


def _cmd_verify(cfg, args):
    rep = verify_campaign(cfg)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["ok"] else 1


def main(argv=None):
    def add_pilot(p):
        p.add_argument("--mesh", choices=sr.MESHES, required=True)

    def add_init(p):
        p.add_argument("--reinit", action="store_true", help="rebuild state after a catalogue or template change, keeping done runs whose fingerprints still match")

    def add_run(p):
        p.add_argument("--mesh", choices=sr.MESHES, required=True)
        p.add_argument("--resume", action="store_true", default=True)
        p.add_argument("--jobs", type=int, default=None)
        p.add_argument("--event", default=None)
        p.add_argument("--retry-failed", action="store_true")

    return sc.cli(
        "Restartable paired D-Flow FM campaign scheduler",
        {
            "pilot": (_cmd_pilot, add_pilot),
            "init": (_cmd_init, add_init),
            "run": (_cmd_run, add_run),
            "status": (_cmd_status, None),
            "verify": (_cmd_verify, None),
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
