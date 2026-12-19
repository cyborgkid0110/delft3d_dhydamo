"""Containerized Delft3D-FM execution and partition verification primitives."""
import json
import os
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from hydrolib.core.dimr.parser import DIMRParser

from tool.scripts.sr_common import ConfigError, atomic_json, cli, need, safe_id

CONTAINER_DELFT_ROOT = PurePosixPath("/workspaces/delft3d")
CONTAINER_MODEL_ROOT = PurePosixPath("/model")
DEFAULT_SHM_SIZE = "16g"
DEFAULT_DIMR_XML = "dimr_config_parallel.xml"


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_cpu_list(cpus):
    """Parse a Linux CPU list string (e.g. '0-19' or '0,2,4-6') or int sequence into sorted unique ints."""
    if cpus is None or cpus == "" or cpus == []:
        return []
    out = []
    seen = set()
    if isinstance(cpus, str):
        tokens = [t.strip() for t in cpus.split(",")]
        for tok in tokens:
            if not tok:
                raise ConfigError(f"empty token in CPU list: {cpus!r}")
            if "-" in tok:
                parts = tok.split("-")
                if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                    raise ConfigError(f"invalid CPU range: {tok!r}")
                lo, hi = int(parts[0]), int(parts[1])
                if lo > hi:
                    raise ConfigError(f"reversed CPU range: {tok!r}")
                vals = range(lo, hi + 1)
            else:
                if not tok.isdigit():
                    raise ConfigError(f"invalid CPU index: {tok!r}")
                vals = (int(tok),)
            for v in vals:
                if v in seen:
                    raise ConfigError(f"duplicate CPU {v} in {cpus!r}")
                seen.add(v)
                out.append(v)
    else:
        for item in cpus:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ConfigError(f"invalid CPU index: {item!r}")
            if item in seen:
                raise ConfigError(f"duplicate CPU {item} in {cpus!r}")
            seen.add(item)
            out.append(item)
    return sorted(out)


def format_cpu_list(cpus):
    """Format parsed CPU indices into compact range notation (e.g. '0-19')."""
    vals = parse_cpu_list(cpus)
    if not vals:
        return ""
    ranges = []
    start = prev = vals[0]
    for v in vals[1:]:
        if v == prev + 1:
            prev = v
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = v
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)


def parse_lscpu_topology(text):
    """Parse ``lscpu -p=CPU,CORE,SOCKET`` output into {cpu_id: (socket_id, core_id)}."""
    if not isinstance(text, str):
        raise ConfigError(f"lscpu output must be a string, got {type(text).__name__}")
    core_map = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ConfigError(f"invalid lscpu topology line: {line!r}")
        cpu = int(parts[0])
        core = int(parts[1])
        socket = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
        core_map[cpu] = (socket, core)
    if not core_map:
        raise ConfigError("lscpu topology contains no CPU entries")
    return core_map


def validate_disjoint_cpu_sets(cpu_sets, *, min_cpus=None, topology=None):
    """Validate that CPU sets are a sequence of non-empty, valid, pairwise-disjoint sets."""
    if isinstance(cpu_sets, (str, bytes)) or not isinstance(cpu_sets, (list, tuple)):
        raise ConfigError(f"cpu_sets must be a list or tuple of CPU specs, got {type(cpu_sets).__name__}")
    core_map = None
    if topology is not None:
        if isinstance(topology, str):
            core_map = parse_lscpu_topology(topology)
        elif isinstance(topology, dict):
            core_map = {int(k): v for k, v in topology.items()}
        else:
            raise ConfigError(f"topology must be lscpu text or a dict, got {type(topology).__name__}")
    used = set()
    used_cores = set()
    formatted = []
    for idx, spec in enumerate(cpu_sets):
        vals = parse_cpu_list(spec)
        if not vals:
            raise ConfigError(f"cpu_sets[{idx}] must not be empty")
        if min_cpus is not None and len(vals) < min_cpus:
            raise ConfigError(f"cpu_sets[{idx}] has {len(vals)} CPUs, need at least {min_cpus}")
        overlap = used.intersection(vals)
        if overlap:
            raise ConfigError(f"cpu_sets[{idx}] overlaps earlier CPU set on {sorted(overlap)}")
        if core_map is not None:
            missing = [v for v in vals if v not in core_map]
            if missing:
                raise ConfigError(f"cpu_sets[{idx}] references CPUs not in topology: {missing}")
            local_cores = set()
            for v in vals:
                c = core_map[v]
                if c in local_cores:
                    raise ConfigError(f"cpu_sets[{idx}] includes SMT siblings sharing physical core {c}")
                if c in used_cores:
                    raise ConfigError(f"cpu_sets[{idx}] overlaps earlier CPU set on physical core {c}")
                local_cores.add(c)
            used_cores.update(local_cores)
        used.update(vals)
        formatted.append(format_cpu_list(vals))
    return formatted


def resolve_image(cfg):
    """Return the recorded Docker image ID (preferred) or image tag from config."""
    image = cfg.get("image_id") or cfg.get("image")
    if not isinstance(image, str) or not image.strip() or any(ch.isspace() for ch in image):
        raise ConfigError(f"config 'image' must be a non-empty Docker image reference (got {image!r})")
    return image


def _docker_user(cfg):
    if cfg.get("docker_user"):
        return str(cfg["docker_user"])
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def _container_engine_bin(cfg):
    delft_root = need(cfg, "delft_root").resolve()
    engine_bin = need(cfg, "engine_bin").resolve()
    try:
        rel_bin = engine_bin.relative_to(delft_root)
    except ValueError as exc:
        raise ConfigError(f"engine_bin {engine_bin} must lie inside delft_root {delft_root}") from exc
    return delft_root, CONTAINER_DELFT_ROOT / rel_bin.as_posix()


def _normalize_mount(item):
    if len(item) == 2:
        host, container, mode = item[0], item[1], "ro"
    elif len(item) == 3:
        host, container, mode = item
    else:
        raise ConfigError(f"mount entry must be (host, container[, mode]), got {item!r}")
    if mode not in ("ro", "rw"):
        raise ConfigError(f"mount mode must be 'ro' or 'rw', got {mode!r}")
    host_path = Path(host).resolve()
    if not host_path.exists():
        raise ConfigError(f"mount source does not exist: {host_path}")
    cont_str = str(container)
    if not cont_str.startswith("/") or cont_str in (str(CONTAINER_DELFT_ROOT), str(CONTAINER_MODEL_ROOT)):
        raise ConfigError(f"invalid container mount target: {cont_str!r}")
    return host_path, cont_str, mode


def docker_argv(
    cfg,
    model,
    action,
    name,
    cpus=None,
    *,
    partition_args=(),
    extra_mounts=(),
    working_subdir="dflowfm",
    dimr_xml=DEFAULT_DIMR_XML,
    ranks=None,
    labels=None,
    rm=False,
):
    """Build the Docker CLI argv for partitioning or running a Delft3D-FM model."""
    if action not in ("partition", "run"):
        raise ValueError(f"action must be 'partition' or 'run' (got {action!r})")
    safe_id(name)
    model_dir = Path(model).resolve()
    if not model_dir.is_dir():
        raise ConfigError(f"model directory does not exist: {model_dir}")
    delft_root, container_bin = _container_engine_bin(cfg)
    image = resolve_image(cfg)
    n_ranks = int(cfg.get("ranks", 20) if ranks is None else ranks)
    if n_ranks < 1:
        raise ConfigError(f"ranks must be >= 1 (got {n_ranks})")

    cpu_spec = format_cpu_list(cpus)
    shm_size = str(cfg.get("shm_size", DEFAULT_SHM_SIZE))

    argv = ["docker", "run"]
    if rm:
        argv.append("--rm")
    argv.extend([
        "--init",
        "--name", name,
        "--user", _docker_user(cfg),
        "--ulimit", "stack=-1:-1",
        f"--shm-size={shm_size}",
        "-e", "OMP_NUM_THREADS=1",
        "-e", "I_MPI_FABRICS=shm",
    ])
    if cpu_spec:
        argv.extend([f"--cpuset-cpus={cpu_spec}", "-e", "I_MPI_PIN_PROCESSOR_LIST=allcores"])
    if labels:
        for k, v in sorted(labels.items()):
            argv.extend(["-l", f"{k}={v}"])

    argv.extend([
        "-v", f"{delft_root}:{CONTAINER_DELFT_ROOT}:ro",
        "-v", f"{model_dir}:{CONTAINER_MODEL_ROOT}:rw",
    ])
    for item in extra_mounts:
        host_p, cont_p, mode = _normalize_mount(item)
        argv.extend(["-v", f"{host_p}:{cont_p}:{mode}"])

    if action == "partition":
        sub = str(working_subdir).strip("/")
        workdir = str(CONTAINER_MODEL_ROOT / sub) if sub and sub != "." else str(CONTAINER_MODEL_ROOT)
        if partition_args:
            p_args = [str(a) for a in partition_args]
        else:
            seed = int(cfg.get("seed", 0))
            opts = f"ndomains={n_ranks}:contiguous=1:method=1:icgsolver=6"
            if seed:
                opts += f":seed={seed}"
            p_args = [f"--partition:{opts}", "DFM.mdu"]
        if any("genpolygon" in a.lower() for a in p_args):
            raise ConfigError("genpolygon is forbidden for 1D2D partitioning")
        inner = [str(container_bin / "run_dflowfm.sh"), *p_args]
    else:
        workdir = str(CONTAINER_MODEL_ROOT)
        run_dimr = str(container_bin / "run_dimr.sh")
        cmd_str = " ".join(shlex.quote(tok) for tok in (run_dimr, "-c", str(n_ranks), "-m", str(dimr_xml)))
        inner = ["bash", "-lc", cmd_str]

    argv.extend(["-w", workdir, image, *inner])
    return argv


def _inspect_container(name, runner):
    try:
        proc = runner(["docker", "inspect", name], capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return None
    try:
        data = json.loads(proc.stdout)
        return data[0] if isinstance(data, list) and data else data
    except ValueError:
        return None


def _remove_container(name, runner):
    try:
        runner(["docker", "rm", "-f", name], capture_output=True, text=True)
    except OSError:
        pass


def run_container(argv, *, name, log_path=None, evidence_path=None, runner=None):
    """Run a named container, capture exit evidence before cleanup, and remove it if we owned it."""
    run_fn = subprocess.run if runner is None else runner
    started = _utc_now()
    returncode = None
    inspect_data = None
    try:
        if log_path is not None:
            log_file = Path(log_path)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file, "w", encoding="utf-8") as fh:
                proc = run_fn(argv, stdout=fh, stderr=subprocess.STDOUT)
        else:
            proc = run_fn(argv)
        returncode = proc.returncode
    finally:
        inspect_data = _inspect_container(name, run_fn)
        ended = _utc_now()
        state = (inspect_data or {}).get("State", {}) if isinstance(inspect_data, dict) else {}
        evidence = {
            "name": name,
            "argv": list(argv),
            "returncode": returncode,
            "started_utc": started,
            "ended_utc": ended,
            "oom_killed": state.get("OOMKilled"),
            "status": state.get("Status"),
            "image": (inspect_data or {}).get("Image") if isinstance(inspect_data, dict) else None,
            "inspect": inspect_data,
        }
        if evidence_path is not None:
            atomic_json(evidence_path, evidence)
        if returncode != 125:
            _remove_container(name, run_fn)
    return evidence


def _parse_processes(raw):
    if raw is None:
        return []
    if isinstance(raw, int):
        return [raw]
    if isinstance(raw, str):
        return [int(tok) for tok in raw.split()]
    if isinstance(raw, (list, tuple)):
        return [int(tok) for tok in raw]
    raise ValueError(f"unsupported process specification: {raw!r}")


def verify_partition(model, ranks, *, icgsolver=6):
    """Verify partitioned MDUs, rank networks, 1D coverage, extra files and parallel DIMR XML."""
    from tool.scripts import partition_wob_submodel as part

    ranks = int(ranks)
    if ranks < 1:
        raise ValueError(f"ranks must be >= 1 (got {ranks})")

    errors = []
    missing = []
    wrong_net = []
    duplicate_net = set()
    pure_2d = []
    icgsolver_mismatch = []
    extra = []
    domains = []
    xml_processes = []
    comm = None
    has_1d = False
    mdu_name = None
    net_base = None

    try:
        model_dir = part.find_model_dir(model)
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "model": str(model),
            "ranks": ranks,
            "errors": [str(exc)],
            "missing": [],
            "wrong_net": [],
            "duplicate_net": [],
            "pure_2d": [],
            "icgsolver_mismatch": [],
            "extra": [],
            "domains": [],
            "xml_processes": [],
            "mpi_communicator": None,
        }

    xml_path = model_dir / part.PARALLEL_DIMR
    if not xml_path.is_file():
        errors.append(f"missing {part.PARALLEL_DIMR} in {model_dir}")
        working_dir = None
        input_file = None
        try:
            _, working_dir, input_file = part.fm_component(model_dir)
        except ValueError as exc:
            errors.append(str(exc))
    else:
        try:
            data = DIMRParser.parse(xml_path)
        except Exception as exc:
            errors.append(f"cannot parse {part.PARALLEL_DIMR}: {exc}")
            data = None
        if data is None:
            working_dir = input_file = None
        else:
            comps = data.get("component", [])
            comps = comps if isinstance(comps, list) else [comps]
            fm_comp = next((c for c in comps if c.get("library", "").lower() == "dflowfm"), None)
            if fm_comp is None:
                errors.append(f"{xml_path}: no dflowfm component")
                working_dir = input_file = None
            else:
                working_dir = fm_comp.get("workingDir", ".")
                input_file = fm_comp.get("inputFile")
                comm = fm_comp.get("mpiCommunicator")
                if comm != part.MPI_COMMUNICATOR:
                    errors.append(f"{part.PARALLEL_DIMR}: mpiCommunicator={comm!r}, expected {part.MPI_COMMUNICATOR!r}")
                try:
                    xml_processes = _parse_processes(fm_comp.get("process"))
                except ValueError as exc:
                    errors.append(f"{part.PARALLEL_DIMR}: {exc}")
                expected_procs = list(range(ranks))
                if xml_processes != expected_procs:
                    errors.append(f"{part.PARALLEL_DIMR}: process list {xml_processes} != {expected_procs}")

    if working_dir is not None and input_file:
        fm_dir = (model_dir / working_dir).resolve()
        mdu = fm_dir / input_file
        mdu_name = mdu.name
        if not mdu.is_file():
            errors.append(f"missing base MDU: {mdu}")
        else:
            try:
                doc = part.read_ini(mdu)
            except Exception as exc:
                errors.append(f"cannot parse base MDU {mdu}: {exc}")
                doc = None
            netprop = part.ini_property(doc, "geometry", "netFile") if doc is not None else None
            netfile = (netprop.value or "").strip() if netprop else ""
            base_net = fm_dir / netfile if netfile else None
            if doc is not None and (not netfile or not base_net.is_file()):
                errors.append(f"missing base netFile: {base_net}")
            elif doc is not None and not part.is_partitionable_netname(Path(netfile).name):
                errors.append(f"base netFile is not partitionable (*_net.nc): {netfile}")
            elif doc is not None:
                net_base = Path(netfile).name[: -len("_net.nc")]
                try:
                    has_1d = part.net_has_1d(base_net)
                except Exception as exc:
                    errors.append(f"unreadable base netFile {base_net.name}: {exc}")
                    has_1d = None
                if has_1d is not None:
                    seen_nets = {}
                    expected_nets = set()
                    expected_mdus = set()
                    for i in range(ranks):
                        dmdu = fm_dir / f"{mdu.stem}_{i:04d}.mdu"
                        dnet = fm_dir / f"{net_base}_{i:04d}_net.nc"
                        expected_mdus.add(dmdu.name)
                        expected_nets.add(dnet.name)
                        if not dmdu.is_file() or not dnet.is_file():
                            missing.append(i)
                            errors.append(f"rank {i:04d}: missing MDU or net file")
                            continue
                        try:
                            ddoc = part.read_ini(dmdu)
                        except Exception as exc:
                            errors.append(f"rank {i:04d}: cannot parse MDU {dmdu.name}: {exc}")
                            continue
                        ref_prop = part.ini_property(ddoc, "geometry", "netFile")
                        ref_raw = (ref_prop.value or "").strip() if ref_prop and ref_prop.value else ""
                        ref_path = (fm_dir / ref_raw).resolve() if ref_raw else None
                        if not ref_raw or Path(ref_raw).is_absolute() or ref_path != dnet.resolve():
                            wrong_net.append(i)
                            errors.append(f"rank {i:04d}: netFile={ref_raw!r}, expected {dnet.name!r}")
                        if ref_raw:
                            if ref_raw in seen_nets:
                                duplicate_net.add(ref_raw)
                                errors.append(f"rank {i:04d}: duplicate netFile reference {ref_raw!r} (also rank {seen_nets[ref_raw]:04d})")
                            else:
                                seen_nets[ref_raw] = i
                        icg_prop = part.ini_property(ddoc, "numerics", "icgSolver")
                        icg_val = (icg_prop.value or "").strip() if icg_prop and icg_prop.value else ""
                        if icgsolver is not None and icg_val != str(icgsolver):
                            icgsolver_mismatch.append(i)
                            errors.append(f"rank {i:04d}: icgSolver={icg_val!r}, expected {str(icgsolver)!r}")
                        try:
                            rank_has_1d = part.net_has_1d(dnet)
                            summary = part.domain_summary(dnet, i)
                        except Exception as exc:
                            errors.append(f"rank {i:04d}: unreadable net file {dnet.name}: {exc}")
                            continue
                        if has_1d and not rank_has_1d:
                            pure_2d.append(i)
                            errors.append(f"rank {i:04d}: pure 2D partition (no 1D nodes)")
                        domains.append({
                            "rank": i,
                            "cells_2d": summary[0] if summary else None,
                            "nodes_1d": summary[1] if summary else None,
                            "faces_2d_total": summary[2] if summary else None,
                        })

                    mdu_pat = re.compile(rf"^{re.escape(mdu.stem)}_(\d{{4}})\.mdu$")
                    net_pat = re.compile(r"^.+_(\d{4})_net\.nc$")
                    for entry in sorted(fm_dir.iterdir()):
                        if not entry.is_file():
                            continue
                        if mdu_pat.match(entry.name) and entry.name not in expected_mdus:
                            extra.append(entry.name)
                        elif net_pat.match(entry.name) and entry.name not in expected_nets:
                            extra.append(entry.name)
                    if extra:
                        errors.append(f"spurious extra rank files: {extra}")

    return {
        "ok": not errors,
        "model": str(model_dir),
        "ranks": ranks,
        "mdu": mdu_name,
        "net_base": net_base,
        "has_1d": has_1d,
        "xml_processes": xml_processes,
        "mpi_communicator": comm,
        "missing": missing,
        "wrong_net": wrong_net,
        "duplicate_net": sorted(duplicate_net),
        "pure_2d": pure_2d,
        "icgsolver_mismatch": icgsolver_mismatch,
        "extra": sorted(extra),
        "domains": domains,
        "errors": errors,
    }


def _cmd_verify(cfg, args):
    ranks = args.ranks if args.ranks is not None else int(cfg.get("ranks", 20))
    report = verify_partition(args.model, ranks, icgsolver=args.icgsolver)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


def main(argv=None):
    def add_verify(p):
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--ranks", type=int, default=None)
        p.add_argument("--icgsolver", type=int, default=6)

    return cli("Delft3D-FM Docker engine and partition checks", {"verify": (_cmd_verify, add_verify)}, argv)


if __name__ == "__main__":
    raise SystemExit(main())
