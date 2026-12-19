import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tool.scripts import sr_common as sc

REPO = Path(__file__).resolve().parents[2]
EXAMPLE = REPO / "houston" / "sr_sub1.example.yaml"
EXAMPLE_KEYS = (
    "dataset adapter_root delft_root engine_bin image dem_dir roi_layer ranks seed scale "
    "dt_s params cpu_sets reserve_bytes jobs watchdog rain"
).split()


def test_module_importable_as_tool_scripts_package():
    assert sc.__name__ == "tool.scripts.sr_common"


# ---- configuration -------------------------------------------------------


def test_load_config_resolves_paths_relative_to_config(dataset, make_config):
    cfg = sc.load_config(make_config("dataset: ..\nparams: landuse.yaml\nseed: 42\n"))
    assert cfg["dataset"] == dataset.resolve()
    assert cfg["params"] == (dataset / "sr" / "landuse.yaml").resolve()
    assert cfg["sr_root"] == (dataset / "sr").resolve()
    assert cfg["seed"] == 42


def test_sr_root_follows_dataset_not_config_location(dataset, tmp_path):
    copy = tmp_path / "elsewhere" / "config.yaml"
    copy.parent.mkdir()
    copy.write_text(f"dataset: {dataset.as_posix()}\n", encoding="utf-8")
    cfg = sc.load_config(copy)
    assert cfg["sr_root"] == (dataset / "sr").resolve()


def test_load_config_expands_home(dataset, make_config, monkeypatch):
    home = dataset.parent / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    cfg = sc.load_config(make_config("dataset: ..\nadapter_root: ~/HyDAMOAdapter\n"))
    assert cfg["adapter_root"] == (home / "HyDAMOAdapter").resolve()


def test_load_config_absolute_path_kept(dataset, make_config):
    cfg = sc.load_config(make_config(f"dataset: {dataset.as_posix()}\n"))
    assert cfg["dataset"] == dataset.resolve()


@pytest.mark.parametrize(
    "text",
    ["", "- a\n- b\n", "dataset: [unclosed\n", "seed: 1\n", "dataset: ../missing_dir\n"],
)
def test_load_config_rejects_bad_content(make_config, text):
    with pytest.raises(sc.ConfigError):
        sc.load_config(make_config(text))


def test_load_config_missing_file(tmp_path):
    with pytest.raises(sc.ConfigError):
        sc.load_config(tmp_path / "nope.yaml")


def test_need_returns_existing_path_and_names_missing_key(dataset, make_config):
    (dataset / "dem").mkdir()
    cfg = sc.load_config(make_config("dataset: ..\ndem_dir: ../dem\nengine_bin: ../engine\n"))
    assert sc.need(cfg, "dem_dir") == (dataset / "dem").resolve()
    with pytest.raises(sc.ConfigError, match="engine_bin"):
        sc.need(cfg, "engine_bin")
    with pytest.raises(sc.ConfigError, match="image"):
        sc.need(cfg, "image")


def test_example_config_has_contract_keys(dataset):
    shutil_target = dataset / "sr" / "config.yaml"
    shutil_target.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = sc.load_config(shutil_target)
    missing = [k for k in EXAMPLE_KEYS if k not in cfg]
    assert not missing
    assert cfg["dataset"] == dataset.resolve()


# ---- safe names ----------------------------------------------------------


@pytest.mark.parametrize("name", ["obs_20260308T1800Z", "atlas14_100y_3h", "a.b-c_1"])
def test_safe_id_accepts(name):
    assert sc.safe_id(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "", ".", "..", "../x", "a/b", "a\\b", "C:x", "-lead", ".hidden", "sp ace", "x" * 200, 7, None,
        "trailing.", "CON", "nul", "Nul.txt", "com1", "LPT9.log", "AUX.bc",
    ],
)
def test_safe_id_rejects(name):
    with pytest.raises(sc.ConfigError):
        sc.safe_id(name)


def test_safe_join_stays_inside(tmp_path):
    assert sc.safe_join(tmp_path, "a/b.txt") == tmp_path / "a" / "b.txt"
    assert sc.safe_join(tmp_path, "a/../b.txt") == tmp_path / "b.txt"


def test_safe_join_rejects_link_leaving_root(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory links unavailable")
    with pytest.raises(sc.ConfigError):
        sc.safe_join(root, "linked/result.txt")
    (root / "real").mkdir()
    (root / "alias").symlink_to(root / "real", target_is_directory=True)
    assert sc.safe_join(root, "alias/x.txt") == root / "alias" / "x.txt"


@pytest.mark.parametrize("rel", ["../x", "a/../../x", "/abs", "C:/abs", "..", ""])
def test_safe_join_rejects_escapes(tmp_path, rel):
    with pytest.raises(sc.ConfigError):
        sc.safe_join(tmp_path, rel)


# ---- fingerprint ---------------------------------------------------------


def test_fingerprint_tracks_content_and_options(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("one")
    b.write_text("two")
    base = sc.fingerprint([a, b], {"k": 1})
    assert base == sc.fingerprint([a, b], {"k": 1})
    assert base != sc.fingerprint([a, b], {"k": 2})
    assert base != sc.fingerprint([b, a], {"k": 1})
    a.write_text("changed")
    assert base != sc.fingerprint([a, b], {"k": 1})


def test_fingerprint_ignores_location_and_option_order(tmp_path):
    for sub in ("x", "y"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "f.txt").write_text("same")
    assert sc.fingerprint([tmp_path / "x" / "f.txt"], {"a": 1, "b": 2}) == sc.fingerprint(
        [tmp_path / "y" / "f.txt"], {"b": 2, "a": 1}
    )


def test_fingerprint_directory_covers_nested_files_and_names(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "f.txt").write_text("1")
    before = sc.fingerprint([d], {})
    (d / "sub" / "f.txt").write_text("2")
    changed = sc.fingerprint([d], {})
    (d / "sub" / "f.txt").write_text("1")
    (d / "sub" / "f.txt").rename(d / "sub" / "g.txt")
    renamed = sc.fingerprint([d], {})
    assert len({before, changed, renamed}) == 3


def test_fingerprint_missing_input_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        sc.fingerprint([tmp_path / "absent"], {})


def test_fingerprint_accepts_path_options(tmp_path):
    a = sc.fingerprint([], {"dem_dir": tmp_path / "dem", "xs": [tmp_path]})
    assert a == sc.fingerprint([], {"dem_dir": tmp_path / "dem", "xs": [tmp_path]})
    assert a != sc.fingerprint([], {"dem_dir": tmp_path / "other", "xs": [tmp_path]})


def test_fingerprint_rejects_unserialisable_options(tmp_path):
    with pytest.raises(TypeError):
        sc.fingerprint([], {"p": object()})


# ---- atomic json ---------------------------------------------------------


def test_atomic_json_roundtrip_creates_parent(tmp_path):
    target = tmp_path / "deep" / "state.json"
    sc.atomic_json(target, {"b": 1, "a": [1, 2]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": [1, 2], "b": 1}


def test_atomic_json_interrupted_write_keeps_old_file(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    sc.atomic_json(target, {"v": 1})

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(sc.json, "dump", boom)
    with pytest.raises(OSError):
        sc.atomic_json(target, {"v": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_atomic_json_unserialisable_leaves_nothing(tmp_path):
    target = tmp_path / "state.json"
    with pytest.raises(TypeError):
        sc.atomic_json(target, {"v": object()})
    assert list(tmp_path.iterdir()) == []


# ---- staged products -----------------------------------------------------


def _products(parent):
    return sorted(p.name for p in parent.iterdir() if p.suffix != ".lock")


def _builder(counter, text="data", gates=None):
    def build(stage):
        counter.append(1)
        (stage / "out").mkdir()
        (stage / "out" / "a.txt").write_text(text, encoding="utf-8")
        return {"ok": True} if gates is None else gates

    return build


def test_run_stage_publishes_success_record(tmp_path):
    root, calls = tmp_path / "product", []
    built = sc.run_stage(root, "k1", _builder(calls, gates={"ratio": True}), packages=("pytest",))
    assert built is True
    rec = json.loads((root / "_SUCCESS.json").read_text(encoding="utf-8"))
    assert rec["fingerprint"] == "k1"
    assert rec["gates"] == {"ratio": True}
    assert rec["tools"]["python"] and rec["tools"]["pytest"]
    assert rec["outputs"]["out/a.txt"]["sha256"] == sc.file_sha256(root / "out" / "a.txt")
    assert sc.valid_stage(root, "k1")
    assert not sc.valid_stage(root, "other")
    assert _products(tmp_path) == ["product"]


def test_run_stage_second_identical_run_skips_and_keeps_mtimes(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls))
    stamps = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert sc.run_stage(root, "k1", _builder(calls)) is False
    assert len(calls) == 1
    assert stamps == {p: p.stat().st_mtime_ns for p in root.rglob("*")}


def test_run_stage_rebuilds_when_fingerprint_changes(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls, "v1"))
    assert sc.run_stage(root, "k2", _builder(calls, "v2")) is True
    assert (root / "out" / "a.txt").read_text(encoding="utf-8") == "v2"
    assert sc.valid_stage(root, "k2")


def test_run_stage_rebuilds_when_output_tampered_or_missing(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls))
    (root / "out" / "a.txt").write_text("tampered", encoding="utf-8")
    assert not sc.valid_stage(root, "k1")
    sc.run_stage(root, "k1", _builder(calls))
    assert len(calls) == 2 and sc.valid_stage(root, "k1")
    (root / "out" / "a.txt").unlink()
    assert not sc.valid_stage(root, "k1")


def test_run_stage_failed_build_keeps_previous_product(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls, "good"))

    def broken(stage):
        (stage / "partial.txt").write_text("half")
        raise RuntimeError("conversion failed")

    with pytest.raises(RuntimeError):
        sc.run_stage(root, "k2", broken)
    assert (root / "out" / "a.txt").read_text(encoding="utf-8") == "good"
    assert sc.valid_stage(root, "k1")
    assert _products(tmp_path) == ["product"]


def test_run_stage_failed_gate_keeps_previous_product(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls, "good"))
    with pytest.raises(sc.StageError, match="ratio"):
        sc.run_stage(root, "k2", _builder(calls, "bad", gates={"ratio": False, "ok": True}))
    assert (root / "out" / "a.txt").read_text(encoding="utf-8") == "good"
    assert _products(tmp_path) == ["product"]


def test_run_stage_retry_after_failure_never_appends_to_partial(tmp_path):
    root, calls = tmp_path / "product", []
    leftover = tmp_path / ".product.stage"
    leftover.mkdir()
    (leftover / "stale.txt").write_text("from a killed run")
    sc.run_stage(root, "k1", _builder(calls))
    assert not (root / "stale.txt").exists()
    assert not leftover.exists()


def test_run_stage_recovers_product_displaced_by_a_crash(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls))
    root.rename(tmp_path / ".product.old")
    assert sc.run_stage(root, "k1", _builder(calls)) is False
    assert sc.valid_stage(root, "k1") and len(calls) == 1


def test_run_stage_replaces_unmarked_existing_directory(tmp_path):
    root, calls = tmp_path / "product", []
    root.mkdir()
    (root / "old.txt").write_text("legacy")
    sc.run_stage(root, "k1", _builder(calls))
    assert not (root / "old.txt").exists() and sc.valid_stage(root, "k1")


@pytest.mark.parametrize("gates", [{}, {"ok": "false"}, {"ok": 1}, {"ok": "true"}, {"ok": None}])
def test_run_stage_requires_literal_true_gates(tmp_path, gates):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls, "good"))
    with pytest.raises(sc.StageError):
        sc.run_stage(root, "k2", _builder(calls, "bad", gates=gates))
    assert sc.valid_stage(root, "k1") and _products(tmp_path) == ["product"]


def test_run_stage_rejects_build_without_gate_results(tmp_path):
    with pytest.raises(sc.StageError):
        sc.run_stage(tmp_path / "product", "k1", lambda stage: (stage / "a").write_text("x"))
    assert _products(tmp_path) == []


def test_run_stage_rejects_empty_output_and_escaping_link(tmp_path):
    with pytest.raises(sc.StageError):
        sc.run_stage(tmp_path / "product", "k1", lambda stage: {"ok": True})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("secret")

    def linked(stage):
        try:
            (stage / "l").symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("directory links unavailable")
        return {"ok": True}

    with pytest.raises(sc.ConfigError):
        sc.run_stage(tmp_path / "product", "k1", linked)
    assert _products(tmp_path) == ["outside"]


def test_run_stage_ignores_marker_left_by_build(tmp_path):
    root, calls = tmp_path / "product", []
    sc.run_stage(root, "k1", _builder(calls, "good"))
    marker = root / sc.SUCCESS

    def marker_only(stage):
        (stage / sc.SUCCESS).write_text(marker.read_text(encoding="utf-8"), encoding="utf-8")
        return {"ok": True}

    with pytest.raises(sc.StageError):
        sc.run_stage(root, "k2", marker_only)
    assert sc.valid_stage(root, "k1") and _products(tmp_path) == ["product"]

    def with_marker(stage):
        (stage / sc.SUCCESS).write_text("{}", encoding="utf-8")
        return _builder(calls, "new")(stage)

    assert sc.run_stage(root, "k2", with_marker) is True
    rec = json.loads(marker.read_text(encoding="utf-8"))
    assert sc.SUCCESS not in rec["outputs"] and sc.valid_stage(root, "k2")


def _rewrite_record(root, mutate):
    marker = root / "_SUCCESS.json"
    rec = json.loads(marker.read_text(encoding="utf-8"))
    mutate(rec)
    marker.write_text(json.dumps(rec), encoding="utf-8")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop("gates"),
        lambda r: r.pop("tools"),
        lambda r: r.update(gates=None),
        lambda r: r.update(gates={}),
        lambda r: r.update(gates={"ok": "false"}),
        lambda r: r.update(gates={"ok": "true"}),
        lambda r: r.update(gates={"ok": 1}),
        lambda r: r.update(tools={}),
        lambda r: r.update(tools=None),
        lambda r: r.update(outputs={}),
        lambda r: r.update(outputs={"../escape.txt": {"sha256": "0", "bytes": 0}}),
    ],
)
def test_valid_stage_rejects_incomplete_or_loose_record(tmp_path, mutate):
    root = tmp_path / "product"
    sc.run_stage(root, "k1", _builder([]))
    _rewrite_record(root, mutate)
    assert sc.valid_stage(root, "k1") is False


def test_run_stage_refuses_second_concurrent_builder(tmp_path):
    root, calls = tmp_path / "product", []

    def nested(stage):
        with pytest.raises(sc.LockBusy):
            sc.run_stage(root, "k1", _builder(calls))
        return _builder([])(stage)

    sc.run_stage(root, "k1", nested)
    assert calls == []


@pytest.mark.parametrize("record", ["not json", "[]", '{"fingerprint": "k1"}', '{"fingerprint": "k1", "outputs": 3}'])
def test_valid_stage_rejects_malformed_record(tmp_path, record):
    (tmp_path / "_SUCCESS.json").write_text(record, encoding="utf-8")
    assert sc.valid_stage(tmp_path, "k1") is False


def test_valid_stage_rejects_failed_gate_and_missing_root(tmp_path):
    assert sc.valid_stage(tmp_path / "absent", "k1") is False
    rec = {"fingerprint": "k1", "outputs": {}, "gates": {"g": False}, "tools": {}}
    (tmp_path / "_SUCCESS.json").write_text(json.dumps(rec), encoding="utf-8")
    assert sc.valid_stage(tmp_path, "k1") is False


# ---- process lock --------------------------------------------------------


def test_stage_lock_is_exclusive_and_released(tmp_path):
    lock = tmp_path / "x.lock"
    with sc.stage_lock(lock):
        with pytest.raises(sc.LockBusy):
            with sc.stage_lock(lock):
                pass
    with sc.stage_lock(lock):
        pass


def test_stage_lock_released_after_exception(tmp_path):
    lock = tmp_path / "x.lock"
    with pytest.raises(ValueError):
        with sc.stage_lock(lock):
            raise ValueError
    with sc.stage_lock(lock):
        pass


def test_stage_lock_blocks_other_process(tmp_path):
    lock = tmp_path / "x.lock"
    script = tmp_path / "hold.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys
            from tool.scripts import sr_common as sc
            try:
                with sc.stage_lock(sys.argv[1]):
                    pass
            except sc.LockBusy:
                sys.exit(3)
            """
        )
    )
    def attempt():
        return subprocess.run([sys.executable, str(script), str(lock)], cwd=REPO, env=env).returncode

    env = {**os.environ, "PYTHONPATH": str(REPO)}
    with sc.stage_lock(lock):
        busy = attempt()
    free = attempt()
    assert (busy, free) == (3, 0)


# ---- cli -----------------------------------------------------------------


def test_cli_dispatches_with_config_and_subcommand_args(make_config, dataset):
    seen = {}

    def build(cfg, args):
        seen.update(cfg=cfg, mesh=args.mesh)

    def add_mesh(p):
        p.add_argument("--mesh", choices=["coarse", "fine"], required=True)

    cfg_file = make_config("dataset: ..\nseed: 7\n")
    rc = sc.cli("demo", {"build": (build, add_mesh)}, ["--config", str(cfg_file), "build", "--mesh", "fine"])
    assert rc == 0
    assert seen["mesh"] == "fine" and seen["cfg"]["seed"] == 7


def test_cli_returns_handler_exit_code_and_maps_sr_errors(make_config, capsys):
    cfg_file = make_config()

    def fail(cfg, args):
        raise sc.StageError("gate failed")

    commands = {"code": (lambda cfg, args: 5, None), "fail": (fail, None)}
    assert sc.cli("demo", commands, ["--config", str(cfg_file), "code"]) == 5
    assert sc.cli("demo", commands, ["--config", str(cfg_file), "fail"]) == 1
    assert "gate failed" in capsys.readouterr().err


def test_cli_bad_config_and_usage(make_config, tmp_path, capsys):
    commands = {"go": (lambda cfg, args: 0, None)}
    assert sc.cli("demo", commands, ["--config", str(tmp_path / "none.yaml"), "go"]) == 1
    with pytest.raises(SystemExit):
        sc.cli("demo", commands, ["go"])
    with pytest.raises(SystemExit):
        sc.cli("demo", commands, ["--config", str(make_config())])
