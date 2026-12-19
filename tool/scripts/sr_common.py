"""Shared configuration, fingerprint, atomic-publish and CLI primitives for the sr_* scripts.

Run a script as ``python -m tool.scripts.<module> --config <yaml> <subcommand>`` from the repo root.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import yaml

try:
    import fcntl
except ImportError:
    fcntl = None
    import msvcrt

SUCCESS = "_SUCCESS.json"
PATH_KEYS = ("dataset", "adapter_root", "delft_root", "engine_bin", "dem_dir", "params")
_SAFE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")
_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(f"{d}{i}" for d in ("COM", "LPT") for i in range(1, 10))}


class SrError(Exception):
    pass


class ConfigError(SrError):
    pass


class StageError(SrError):
    pass


class LockBusy(SrError):
    pass


def load_config(path):
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} must be a YAML mapping")
    base = path.resolve().parent
    cfg = dict(raw)
    for key in PATH_KEYS:
        if isinstance(cfg.get(key), str):
            p = Path(cfg[key]).expanduser()
            cfg[key] = (p if p.is_absolute() else base / p).resolve()
    if not isinstance(cfg.get("dataset"), Path) or not cfg["dataset"].is_dir():
        raise ConfigError(f"config 'dataset' must name an existing directory (got {raw.get('dataset')!r})")
    cfg["sr_root"] = cfg["dataset"] / "sr"
    return cfg


def need(cfg, key):
    value = cfg.get(key)
    if not isinstance(value, Path):
        raise ConfigError(f"config key '{key}' is not set to a path")
    if not value.exists():
        raise ConfigError(f"config key '{key}' points to a missing path: {value}")
    return value


def safe_id(name):
    portable = (
        isinstance(name, str)
        and _SAFE_ID.fullmatch(name)
        and not name.endswith(".")
        and name.split(".")[0].upper() not in _WINDOWS_DEVICES
    )
    if not portable:
        raise ConfigError(f"unsafe identifier: {name!r}")
    return name


def safe_join(root, rel):
    rel = str(rel)
    if not rel or PurePosixPath(rel).is_absolute() or PureWindowsPath(rel).anchor:
        raise ConfigError(f"path must be relative and non-empty: {rel!r}")
    base = Path(os.path.normpath(root))
    full = Path(os.path.normpath(base / rel))
    real_base = base.resolve()
    if full == base or base not in full.parents or real_base not in full.resolve().parents:
        raise ConfigError(f"path escapes {base}: {rel!r}")
    return full


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _files(root):
    for base, dirs, names in os.walk(root, followlinks=True):
        dirs.sort()
        for name in sorted(names):
            yield Path(base, name)


def _json_default(value):
    if isinstance(value, PurePath):
        return value.as_posix()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def fingerprint(inputs, options):
    h = hashlib.sha256()
    h.update(json.dumps(options, sort_keys=True, separators=(",", ":"), default=_json_default).encode())
    for item in inputs:
        item = Path(item)
        if item.is_dir():
            for f in _files(item):
                h.update(f"\0d:{f.relative_to(item).as_posix()}\0{file_sha256(f)}".encode())
        else:
            h.update(f"\0f:{file_sha256(item)}".encode())
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def tool_versions(*packages):
    versions = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _outputs(root):
    out = {}
    for f in _files(root):
        rel = f.relative_to(root).as_posix()
        out[rel] = {"sha256": file_sha256(safe_join(root, rel)), "bytes": f.stat().st_size}
    return out


def _gates_pass(gates):
    return isinstance(gates, dict) and bool(gates) and all(ok is True for ok in gates.values())


def valid_stage(root, key):
    root = Path(root)
    try:
        rec = json.loads((root / SUCCESS).read_text(encoding="utf-8"))
        outputs, tools = rec["outputs"], rec["tools"]
        if rec["fingerprint"] != key or not _gates_pass(rec["gates"]):
            return False
        if not (isinstance(tools, dict) and tools and isinstance(outputs, dict) and outputs):
            return False
        present = {f.relative_to(root).as_posix() for f in _files(root)} - {SUCCESS}
        if present != set(outputs):
            return False
        return all(
            (f := safe_join(root, rel)).stat().st_size == meta["bytes"] and file_sha256(f) == meta["sha256"]
            for rel, meta in outputs.items()
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SrError):
        return False


def _replace_dir(src, dest):
    src, dest = Path(src), Path(dest)
    old = dest.with_name(f".{dest.name}.old")
    shutil.rmtree(old, ignore_errors=True)
    if dest.exists():
        os.replace(dest, old)
    try:
        os.replace(src, dest)
    except BaseException:
        if old.exists():
            os.replace(old, dest)
        raise
    shutil.rmtree(old, ignore_errors=True)


def run_stage(root, key, build, *, packages=()):
    """Build via build(stage) -> {gate: True|False} and publish atomically; False when already valid."""
    root = Path(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage, old = (root.with_name(f".{root.name}.{s}") for s in ("stage", "old"))
    with stage_lock(root.with_name(f".{root.name}.lock")):
        if old.exists() and not root.exists():
            os.replace(old, root)
        if valid_stage(root, key):
            return False
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        try:
            gates = build(stage)
            if not isinstance(gates, dict) or not gates:
                raise StageError("build must return a non-empty {gate: True|False} dict")
            failed = [name for name, ok in gates.items() if ok is not True]
            if failed:
                raise StageError(f"gate failed: {', '.join(failed)}")
            (stage / SUCCESS).unlink(missing_ok=True)
            outputs = _outputs(stage)
            if not outputs:
                raise StageError("build produced no output files")
            record = {
                "fingerprint": key,
                "tools": tool_versions(*packages),
                "gates": gates,
                "outputs": outputs,
            }
            atomic_json(stage / SUCCESS, record)
            _replace_dir(stage, root)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
    return True


@contextmanager
def stage_lock(path):
    """Exclusive, non-blocking process lock; raises LockBusy when another holder exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+b")
    try:
        fh.seek(0)
        if fcntl:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        fh.close()
        raise LockBusy(f"lock held by another process: {path}") from None
    try:
        yield
    finally:
        fh.close()


def cli(description, commands, argv=None):
    """Dispatch ``--config <yaml> <subcommand> ...``; commands map name -> (handler(cfg, args), add_arguments|None)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (handler, add_arguments) in commands.items():
        p = sub.add_parser(name)
        if add_arguments:
            add_arguments(p)
        p.set_defaults(handler=handler)
    args = parser.parse_args(argv)
    try:
        return int(args.handler(load_config(args.config), args) or 0)
    except SrError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
