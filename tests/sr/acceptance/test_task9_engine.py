import json
import os
import shlex
import subprocess
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from tool.scripts import partition_wob_submodel as part
from tool.scripts import sr_common as sc
from tool.scripts import sr_engine as eng


def _write_net(path, *, n_2d=4, n_1d=2, domain=None, include_1d_dim=True):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("mesh2d_nFaces", n_2d)
        if domain is not None:
            v2 = ds.createVariable("mesh2d_netelem_domain", "i4", ("mesh2d_nFaces",))
            v2[:] = np.full(n_2d, domain, dtype=np.int32)
        if n_1d > 0 or include_1d_dim:
            if n_1d > 0:
                ds.createDimension("mesh1d_nNodes", n_1d)
                if domain is not None:
                    v1 = ds.createVariable("mesh1d_netelem_domain", "i4", ("mesh1d_nNodes",))
                    v1[:] = np.full(n_1d, domain, dtype=np.int32)
            elif include_1d_dim:
                ds.createDimension("mesh1d_nNodes", 0)


def _write_mdu(path, net_name, *, icgsolver=4):
    path.write_text(
        "[geometry]\n"
        f"netFile = {net_name}\n"
        "[numerics]\n"
        f"icgSolver = {icgsolver}\n",
        encoding="utf-8",
    )


def _make_model(root, *, has_1d=True, net_name="DFM_net.nc"):
    fm = root / "dflowfm"
    fm.mkdir(parents=True, exist_ok=True)
    (root / "dimr_config.xml").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<dimrConfig xmlns="http://schemas.deltares.nl/dimr">\n'
        '  <control><start name="DFM"/></control>\n'
        '  <component name="DFM">\n'
        '    <library>dflowfm</library>\n'
        '    <workingDir>dflowfm</workingDir>\n'
        '    <inputFile>DFM.mdu</inputFile>\n'
        '  </component>\n'
        '</dimrConfig>\n',
        encoding="utf-8",
    )
    _write_mdu(fm / "DFM.mdu", net_name, icgsolver=4)
    _write_net(fm / net_name, n_2d=6, n_1d=4 if has_1d else 0, include_1d_dim=has_1d)
    return root


def _write_partitioned(model, ranks, *, has_1d=True, icgsolver=6, pure_2d_ranks=(), zero_dim_ranks=()):
    fm = model / "dflowfm"
    for i in range(ranks):
        _write_mdu(fm / f"DFM_{i:04d}.mdu", f"DFM_{i:04d}_net.nc", icgsolver=icgsolver)
        if not has_1d or i in pure_2d_ranks:
            _write_net(fm / f"DFM_{i:04d}_net.nc", n_2d=3, n_1d=0, domain=i, include_1d_dim=i in zero_dim_ranks)
        else:
            _write_net(fm / f"DFM_{i:04d}_net.nc", n_2d=3, n_1d=2, domain=i)
    part.write_parallel_dimr(model, "DFM", "dflowfm", "DFM.mdu", ranks)


def _make_cfg(tmp_path, *, space_in_paths=False, extra_yaml=""):
    dataset = tmp_path / ("data set" if space_in_paths else "dataset")
    dataset.mkdir(parents=True, exist_ok=True)
    delft = tmp_path / ("Delft 3D" if space_in_paths else "Delft3D")
    engine_bin = delft / "build_fm-suite_release" / "install" / "bin"
    engine_bin.mkdir(parents=True, exist_ok=True)
    (engine_bin / "run_dflowfm.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (engine_bin / "run_dimr.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"dataset: {dataset.as_posix()}\n"
        f"delft_root: {delft.as_posix()}\n"
        f"engine_bin: {engine_bin.as_posix()}\n"
        "image: containers.deltares.nl/delft3d-dev/delft3d-third-party-libs:oneapi-2024-ifx-release\n"
        "ranks: 20\n"
        "seed: 42\n"
        f"{extra_yaml}",
        encoding="utf-8",
    )
    return cfg_path, sc.load_config(cfg_path)


def test_docker_argv_flags_spaces_and_rejections(tmp_path):
    _, cfg = _make_cfg(tmp_path, space_in_paths=True, extra_yaml="image_id: sha256:abc123\n")
    model = _make_model(tmp_path / "stage dir" / "sub 1")
    static = tmp_path / "tpl dir"
    static.mkdir()

    p_argv = eng.docker_argv(
        cfg,
        model,
        "partition",
        "sr-part-test-0",
        None,
        partition_args=("--partition:ndomains=20:contiguous=1:method=1:icgsolver=6:seed=42", "DFM.mdu"),
    )
    assert p_argv[:2] == ["docker", "run"]
    assert "--rm" not in p_argv
    assert "--init" in p_argv
    assert p_argv[p_argv.index("--name") + 1] == "sr-part-test-0"
    user_val = p_argv[p_argv.index("--user") + 1]
    if hasattr(os, "getuid"):
        assert user_val == f"{os.getuid()}:{os.getgid()}"
    else:
        assert ":" in user_val
    assert p_argv[p_argv.index("--ulimit") + 1] == "stack=-1:-1"
    assert "--shm-size=16g" in p_argv
    assert "OMP_NUM_THREADS=1" in p_argv
    assert "I_MPI_FABRICS=shm" in p_argv
    assert f"{cfg['delft_root']}:/workspaces/delft3d:ro" in p_argv
    assert f"{model.resolve()}:/model:rw" in p_argv
    assert "sha256:abc123" in p_argv
    assert p_argv[p_argv.index("-w") + 1] == "/model/dflowfm"

    r_argv = eng.docker_argv(cfg, model, "run", "sr-run-test-1", "0-19", extra_mounts=[(static, "/template", "ro")])
    assert f"{static.resolve()}:/template:ro" in r_argv
    assert r_argv[r_argv.index("-w") + 1] == "/model"
    assert r_argv[-3:-1] == ["bash", "-lc"]
    assert shlex.split(r_argv[-1]) == [
        "/workspaces/delft3d/build_fm-suite_release/install/bin/run_dimr.sh",
        "-c",
        "20",
        "-m",
        "dimr_config_parallel.xml",
    ]

    with pytest.raises(sc.ConfigError, match="genpolygon"):
        eng.docker_argv(cfg, model, "partition", "sr-bad", None, partition_args=("--partition:GenPolygon=1", "DFM.mdu"))
    with pytest.raises(sc.ConfigError):
        eng.docker_argv(cfg, model, "run", "../escape", None)
    with pytest.raises(sc.ConfigError):
        eng.docker_argv(cfg, model, "run", "sr-bad-mount", None, extra_mounts=[(static, "/model", "ro")])
    outside = tmp_path / "outside_bin"
    outside.mkdir()
    bad_cfg = dict(cfg, engine_bin=outside)
    with pytest.raises(sc.ConfigError):
        eng.docker_argv(bad_cfg, model, "run", "sr-bad-bin", None)


def test_docker_argv_nonzero_cpuset_does_not_pass_host_ids_to_intel_mpi(tmp_path):
    _, cfg = _make_cfg(tmp_path)
    model = _make_model(tmp_path / "m_pin")
    argv = eng.docker_argv(cfg, model, "run", "sr-slot-2", "20-39")
    assert "--cpuset-cpus=20-39" in argv
    # Inside --cpuset-cpus=20-39 Intel MPI rejects I_MPI_PIN_PROCESSOR_LIST=20-39 and drops per-rank pinning.
    assert "I_MPI_PIN_PROCESSOR_LIST=20-39" not in argv
    pin_envs = [a for a in argv if a.startswith("I_MPI_PIN_PROCESSOR_LIST=")]
    assert pin_envs in ([], ["I_MPI_PIN_PROCESSOR_LIST=allcores"])


def test_verify_partition_20_ranks_missing_extra_duplicate_1d_and_xml(tmp_path):
    valid = _make_model(tmp_path / "ok20", has_1d=True)
    _write_partitioned(valid, ranks=20, has_1d=True)
    res = eng.verify_partition(valid, ranks=20)
    assert res["ok"] is True
    assert res["xml_processes"] == list(range(20))

    # 19 ranks when expecting 20.
    nineteen = _make_model(tmp_path / "r19", has_1d=True)
    _write_partitioned(nineteen, ranks=20, has_1d=True)
    (nineteen / "dflowfm" / "DFM_0019_net.nc").unlink()
    r19 = eng.verify_partition(nineteen, ranks=20)
    assert r19["ok"] is False and 19 in r19["missing"]

    # 21 ranks when expecting 20.
    twenty_one = _make_model(tmp_path / "r21", has_1d=True)
    _write_partitioned(twenty_one, ranks=20, has_1d=True)
    _write_mdu(twenty_one / "dflowfm" / "DFM_0020.mdu", "DFM_0020_net.nc", icgsolver=6)
    _write_net(twenty_one / "dflowfm" / "DFM_0020_net.nc", n_2d=3, n_1d=2, domain=20)
    r21 = eng.verify_partition(twenty_one, ranks=20)
    assert r21["ok"] is False
    assert "DFM_0020.mdu" in r21["extra"] and "DFM_0020_net.nc" in r21["extra"]

    # Duplicate netFile reference and swapped rank references.
    dup = _make_model(tmp_path / "dup", has_1d=True)
    _write_partitioned(dup, ranks=4, has_1d=True)
    _write_mdu(dup / "dflowfm" / "DFM_0002.mdu", "DFM_0000_net.nc", icgsolver=6)
    rdup = eng.verify_partition(dup, ranks=4)
    assert rdup["ok"] is False and "DFM_0000_net.nc" in rdup["duplicate_net"] and 2 in rdup["wrong_net"]

    # Empty 1D (both missing dim and zero-length mesh1d_nNodes).
    empty_1d = _make_model(tmp_path / "empty1d", has_1d=True)
    _write_partitioned(empty_1d, ranks=4, has_1d=True, pure_2d_ranks=(1, 2), zero_dim_ranks=(2,))
    r1d = eng.verify_partition(empty_1d, ranks=4)
    assert r1d["ok"] is False and r1d["pure_2d"] == [1, 2]

    # XML rank mismatch (wrong count, reversed order, missing XML).
    xml_bad = _make_model(tmp_path / "xml_bad", has_1d=True)
    _write_partitioned(xml_bad, ranks=4, has_1d=True)
    part.write_parallel_dimr(xml_bad, "DFM", "dflowfm", "DFM.mdu", ndomains=3)
    assert eng.verify_partition(xml_bad, ranks=4)["ok"] is False

    xml_path = xml_bad / "dimr_config_parallel.xml"
    xml_path.write_text(xml_path.read_text(encoding="utf-8").replace("0 1 2", "3 2 1 0"), encoding="utf-8")
    assert eng.verify_partition(xml_bad, ranks=4)["ok"] is False

    xml_path.unlink()
    assert eng.verify_partition(xml_bad, ranks=4)["ok"] is False


def test_verify_partition_rejects_escaped_netfile_and_corrupt_files(tmp_path):
    esc = _make_model(tmp_path / "escape", has_1d=True)
    _write_partitioned(esc, ranks=2, has_1d=True)
    _write_mdu(esc / "dflowfm" / "DFM_0001.mdu", "../elsewhere/DFM_0001_net.nc", icgsolver=6)
    r_esc = eng.verify_partition(esc, ranks=2)
    assert r_esc["ok"] is False
    assert 1 in r_esc["wrong_net"]

    corrupt_xml = _make_model(tmp_path / "corrupt_xml", has_1d=True)
    _write_partitioned(corrupt_xml, ranks=2, has_1d=True)
    (corrupt_xml / "dimr_config_parallel.xml").write_text("<dimrConfig><broken", encoding="utf-8")
    r_xml = eng.verify_partition(corrupt_xml, ranks=2)
    assert r_xml["ok"] is False and r_xml["errors"]

    corrupt_nc = _make_model(tmp_path / "corrupt_nc", has_1d=True)
    _write_partitioned(corrupt_nc, ranks=2, has_1d=True)
    (corrupt_nc / "dflowfm" / "DFM_0001_net.nc").write_bytes(b"")
    r_nc = eng.verify_partition(corrupt_nc, ranks=2)
    assert r_nc["ok"] is False and r_nc["errors"]


def test_run_container_conflict_does_not_remove_foreign_container(tmp_path):
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["docker", "inspect"]:
            payload = json.dumps([{"Id": "foreign999", "State": {"Running": True, "Status": "running"}}])
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
        if cmd[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(cmd, 125)
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    # Name conflict must not invoke docker rm -f against an existing foreign container.
    try:
        eng.run_container(
            ["docker", "run", "--name", "sr-live-job", "img", "cmd"],
            name="sr-live-job",
            evidence_path=tmp_path / "conflict.json",
            runner=fake_runner,
        )
    except Exception:
        pass
    assert not any(c[:2] == ["docker", "rm"] for c in calls)


def test_run_container_inspects_before_cleanup_on_interrupt(tmp_path):
    calls = []
    evidence = tmp_path / "interrupted.json"

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 10)
        if cmd[:2] == ["docker", "inspect"]:
            payload = json.dumps([{"Id": "cid42", "State": {"ExitCode": 143, "OOMKilled": False, "Status": "exited"}}])
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    with pytest.raises(subprocess.TimeoutExpired):
        eng.run_container(
            ["docker", "run", "--name", "sr-timeout", "img", "cmd"],
            name="sr-timeout",
            evidence_path=evidence,
            runner=fake_runner,
        )
    saved = json.loads(evidence.read_text(encoding="utf-8"))
    assert saved["inspect"] is not None
    assert ["docker", "inspect"] in [c[:2] for c in calls]
    assert calls.index(["docker", "inspect", "sr-timeout"]) < calls.index(["docker", "rm", "-f", "sr-timeout"])


def test_partition_wrapper_distinct_container_names_for_coarse_and_fine(tmp_path, monkeypatch):
    cfg_path, _ = _make_cfg(tmp_path)
    coarse = _make_model(tmp_path / "work" / "coarse" / "delft3d_model", has_1d=True)
    fine = _make_model(tmp_path / "work" / "fine" / "delft3d_model", has_1d=True)
    names = []

    def fake_run_container(cmd, *, name, log_path=None, evidence_path=None, runner=None):
        names.append(name)
        model_root = Path(cmd[cmd.index("-v", cmd.index("-v") + 1) + 1].rsplit(":", 2)[0])
        _write_partitioned(model_root, ranks=2, has_1d=True, icgsolver=6)
        return {"returncode": 0}

    monkeypatch.setattr(eng, "run_container", fake_run_container)
    for model in (coarse, fine):
        args = part.parse_args(
            [str(model), "--ndomains", "2", "--icgsolver", "6", "--seed", "42", "--docker-config", str(cfg_path)]
        )
        part.partition_model(model, args)
    assert len(set(names)) == 2


def test_partition_wrapper_docker_rename_retry_and_legacy(tmp_path, monkeypatch):
    cfg_path, _ = _make_cfg(tmp_path)
    model = _make_model(tmp_path / "rename_stage", has_1d=True, net_name="network.nc")
    calls = []

    monkeypatch.setattr(part, "engine_command", lambda *a, **k: (_ for _ in ()).throw(AssertionError("native called")))

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            calls.append(list(cmd))
            pure = (0,) if len(calls) == 1 else ()
            _write_partitioned(model, ranks=2, has_1d=True, icgsolver=6, pure_2d_ranks=pure)
            return subprocess.CompletedProcess(cmd, 0)
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='[{"State":{"ExitCode":0,"OOMKilled":false}}]', stderr="")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    args = part.parse_args(
        [
            str(model),
            "--ndomains",
            "2",
            "--icgsolver",
            "6",
            "--seed",
            "10",
            "--engine-bin",
            str(tmp_path / "missing_native"),
            "--docker-config",
            str(cfg_path),
        ]
    )
    part.partition_model(model, args)
    assert len(calls) == 2
    assert (model / "dflowfm" / "DFM_net.nc").is_file()
    assert not (model / "dflowfm" / "network.nc").exists()
    assert eng.verify_partition(model, ranks=2)["ok"] is True


def test_published_template_protection_markers_and_readonly_model_dir(tmp_path, monkeypatch):
    cfg_path, _ = _make_cfg(tmp_path)
    monkeypatch.setattr(
        eng.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="blocked in unit test"),
    )
    for marker_loc in ("self_success", "self_manifest", "parent_success"):
        root = tmp_path / marker_loc
        tpl = _make_model(root / "delft3d_model" if marker_loc == "parent_success" else root, has_1d=True)
        _write_partitioned(tpl, ranks=2, has_1d=True)
        marker = (
            tpl / sc.SUCCESS
            if marker_loc == "self_success"
            else tpl / "manifest.json"
            if marker_loc == "self_manifest"
            else root / sc.SUCCESS
        )
        marker.write_text("{}\n", encoding="utf-8")
        sentinel = tpl / "dflowfm" / "DFM_0000.mdu"
        args = part.parse_args(
            [str(tpl), "--ndomains", "2", "--icgsolver", "6", "--seed", "42", "--docker-config", str(cfg_path)]
        )
        with pytest.raises(RuntimeError, match="published|read-only"):
            part.partition_model(tpl, args)
        assert sentinel.is_file()

    if os.name != "nt" and os.geteuid() != 0:
        ro = _make_model(tmp_path / "ro_model_dir", has_1d=True)
        _write_partitioned(ro, ranks=2, has_1d=True)
        sentinel = ro / "dflowfm" / "DFM_0000.mdu"
        os.chmod(ro, 0o555)
        try:
            args = part.parse_args(
                [str(ro), "--ndomains", "2", "--icgsolver", "6", "--seed", "42", "--docker-config", str(cfg_path)]
            )
            with pytest.raises(RuntimeError, match="published|read-only"):
                part.partition_model(ro, args)
            # Stale cleanup must not wipe dflowfm/ when model_dir is read-only.
            assert sentinel.is_file()
        finally:
            os.chmod(ro, 0o755)


def test_cpu_sets_rejects_bare_string_and_supports_physical_core_topology():
    assert eng.validate_disjoint_cpu_sets(["0-19", "20-39"], min_cpus=20) == ["0-19", "20-39"]
    with pytest.raises(sc.ConfigError, match="need at least"):
        eng.validate_disjoint_cpu_sets(["0-18"], min_cpus=20)
    with pytest.raises(sc.ConfigError):
        eng.validate_disjoint_cpu_sets("01")
    epyc_lines = ["# CPU,Core,Socket"]
    for core in range(48):
        epyc_lines.append(f"{core},{core},0")
        epyc_lines.append(f"{core + 48},{core},0")
    epyc_lscpu = "\n".join(epyc_lines) + "\n"
    assert eng.validate_disjoint_cpu_sets(["0-19", "20-39"], min_cpus=20, topology=epyc_lscpu) == ["0-19", "20-39"]
    with pytest.raises(sc.ConfigError, match="physical core"):
        eng.validate_disjoint_cpu_sets(["0-19", "48-67"], min_cpus=20, topology=epyc_lscpu)
    with pytest.raises(sc.ConfigError, match="SMT"):
        eng.validate_disjoint_cpu_sets(["0,48"], topology=epyc_lscpu)
    with pytest.raises(sc.ConfigError, match="topology"):
        eng.validate_disjoint_cpu_sets(["96"], topology=epyc_lscpu)
