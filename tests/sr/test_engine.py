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


def _write_net(path, *, n_2d=4, n_1d=2, domain=None):
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("mesh2d_nFaces", n_2d)
        if domain is not None:
            v2 = ds.createVariable("mesh2d_netelem_domain", "i4", ("mesh2d_nFaces",))
            v2[:] = np.full(n_2d, domain, dtype=np.int32)
        if n_1d > 0:
            ds.createDimension("mesh1d_nNodes", n_1d)
            if domain is not None:
                v1 = ds.createVariable("mesh1d_netelem_domain", "i4", ("mesh1d_nNodes",))
                v1[:] = np.full(n_1d, domain, dtype=np.int32)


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
    _write_net(fm / net_name, n_2d=6, n_1d=4 if has_1d else 0)
    return root


def _write_partitioned_files(model, ranks, *, has_1d=True, icgsolver=6, pure_2d_ranks=()):
    fm = model / "dflowfm"
    for i in range(ranks):
        _write_mdu(fm / f"DFM_{i:04d}.mdu", f"DFM_{i:04d}_net.nc", icgsolver=icgsolver)
        n1d = 0 if (not has_1d or i in pure_2d_ranks) else 2
        _write_net(fm / f"DFM_{i:04d}_net.nc", n_2d=3, n_1d=n1d, domain=i)
    part.write_parallel_dimr(model, "DFM", "dflowfm", "DFM.mdu", ranks)


def _make_engine_cfg(dataset, make_config, *, extra_yaml="", space_in_paths=False):
    delft_name = "Delft 3D Build" if space_in_paths else "Delft3D"
    delft_root = dataset.parent / delft_name
    engine_bin = delft_root / "build_fm-suite_release" / "install" / "bin"
    engine_bin.mkdir(parents=True, exist_ok=True)
    (engine_bin / "run_dflowfm.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (engine_bin / "run_dimr.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    cfg_path = make_config(
        f"dataset: {dataset.as_posix()}\n"
        f"delft_root: {delft_root.as_posix()}\n"
        f"engine_bin: {engine_bin.as_posix()}\n"
        "image: containers.deltares.nl/delft3d-dev/delft3d-third-party-libs:oneapi-2024-ifx-release\n"
        "ranks: 20\n"
        "seed: 42\n"
        f"{extra_yaml}"
    )
    return cfg_path, sc.load_config(cfg_path)


# ---- docker_argv ----------------------------------------------------------


def test_docker_argv_partition_and_run_flags(dataset, make_config):
    _, cfg = _make_engine_cfg(dataset, make_config)
    model = _make_model(dataset / "work" / "m1")
    static = dataset / "sr" / "template" / "coarse"
    static.mkdir(parents=True)

    p_argv = eng.docker_argv(
        cfg,
        model,
        "partition",
        "sr-part-coarse-0",
        cpus=None,
        partition_args=("--partition:ndomains=20:contiguous=1:method=1:icgsolver=6:seed=42", "DFM.mdu"),
    )
    assert p_argv[:2] == ["docker", "run"]
    assert "--rm" not in p_argv
    assert "--init" in p_argv
    assert "--name" in p_argv and p_argv[p_argv.index("--name") + 1] == "sr-part-coarse-0"
    assert "--user" in p_argv and ":" in p_argv[p_argv.index("--user") + 1]
    assert "--ulimit" in p_argv and p_argv[p_argv.index("--ulimit") + 1] == "stack=-1:-1"
    assert "--shm-size=16g" in p_argv
    assert "OMP_NUM_THREADS=1" in p_argv
    assert "I_MPI_FABRICS=shm" in p_argv
    assert f"{cfg['delft_root']}:/workspaces/delft3d:ro" in p_argv
    assert f"{model.resolve()}:/model:rw" in p_argv
    assert p_argv[p_argv.index("-w") + 1] == "/model/dflowfm"
    assert not any(a.startswith("--cpuset-cpus") for a in p_argv)
    assert p_argv[-3:] == [
        "/workspaces/delft3d/build_fm-suite_release/install/bin/run_dflowfm.sh",
        "--partition:ndomains=20:contiguous=1:method=1:icgsolver=6:seed=42",
        "DFM.mdu",
    ]

    r_argv = eng.docker_argv(
        cfg,
        model,
        "run",
        "sr-coarse-evt1-1",
        cpus="20-39",
        extra_mounts=[(static, "/template", "ro")],
    )
    assert "--cpuset-cpus=20-39" in r_argv
    assert "I_MPI_PIN_PROCESSOR_LIST=allcores" in r_argv
    assert "I_MPI_PIN_PROCESSOR_LIST=20-39" not in r_argv
    assert f"{static.resolve()}:/template:ro" in r_argv
    assert r_argv[r_argv.index("-w") + 1] == "/model"
    assert r_argv[-3:-1] == ["bash", "-lc"]
    tokens = shlex.split(r_argv[-1])
    assert tokens == [
        "/workspaces/delft3d/build_fm-suite_release/install/bin/run_dimr.sh",
        "-c",
        "20",
        "-m",
        "dimr_config_parallel.xml",
    ]


def test_docker_argv_prefers_recorded_image_id(dataset, make_config):
    _, cfg = _make_engine_cfg(dataset, make_config, extra_yaml="image_id: sha256:deadbeef1234\n")
    model = _make_model(dataset / "work" / "m1")
    argv = eng.docker_argv(cfg, model, "run", "sr-run-1", cpus=None)
    assert "sha256:deadbeef1234" in argv


def test_docker_argv_handles_paths_with_spaces(dataset, make_config):
    _, cfg = _make_engine_cfg(dataset, make_config, space_in_paths=True)
    model = _make_model(dataset / "work with spaces" / "sub 1 model")
    static = dataset / "static files dir"
    static.mkdir()

    p_argv = eng.docker_argv(
        cfg,
        model,
        "partition",
        "sr-space-part",
        cpus=None,
        extra_mounts=[(static, "/static dir", "ro")],
    )
    assert f"{cfg['delft_root']}:/workspaces/delft3d:ro" in p_argv
    assert f"{model.resolve()}:/model:rw" in p_argv
    assert f"{static.resolve()}:/static dir:ro" in p_argv

    r_argv = eng.docker_argv(cfg, model, "run", "sr-space-run", cpus=None)
    assert f"{model.resolve()}:/model:rw" in r_argv
    assert r_argv[-3:-1] == ["bash", "-lc"]


def test_docker_argv_rejects_genpolygon_and_bad_inputs(dataset, make_config):
    _, cfg = _make_engine_cfg(dataset, make_config)
    model = _make_model(dataset / "work" / "m1")

    with pytest.raises(sc.ConfigError, match="genpolygon"):
        eng.docker_argv(
            cfg,
            model,
            "partition",
            "sr-bad-part",
            cpus=None,
            partition_args=("--partition:ndomains=20:genpolygon=1", "DFM.mdu"),
        )
    with pytest.raises(ValueError):
        eng.docker_argv(cfg, model, "invalid_action", "sr-bad-act", cpus=None)
    with pytest.raises(sc.ConfigError):
        eng.docker_argv(cfg, model, "run", "../escape", cpus=None)


# ---- CPU sets -------------------------------------------------------------


def test_disjoint_cpu_lists_validation():
    assert eng.validate_disjoint_cpu_sets(["0-19", "20-39"]) == ["0-19", "20-39"]
    assert eng.validate_disjoint_cpu_sets([[0, 2, 4], [1, 3, 5]]) == ["0,2,4", "1,3,5"]

    with pytest.raises(sc.ConfigError):
        eng.validate_disjoint_cpu_sets("01")
    with pytest.raises(sc.ConfigError, match="overlap"):
        eng.validate_disjoint_cpu_sets(["0-19", "19-38"])
    with pytest.raises(sc.ConfigError, match="overlap"):
        eng.validate_disjoint_cpu_sets(["0-3,8", "4-7,8"])
    with pytest.raises(sc.ConfigError):
        eng.parse_cpu_list("10-5")
    with pytest.raises(sc.ConfigError):
        eng.parse_cpu_list("-1")
    with pytest.raises(sc.ConfigError):
        eng.parse_cpu_list("0,1,1")

    lscpu_out = "# CPU,Core,Socket\n0,0,0\n1,1,0\n48,0,0\n49,1,0\n"
    assert eng.validate_disjoint_cpu_sets(["0", "1"], topology=lscpu_out) == ["0", "1"]
    with pytest.raises(sc.ConfigError, match="physical core"):
        eng.validate_disjoint_cpu_sets(["0", "48"], topology=lscpu_out)
    with pytest.raises(sc.ConfigError, match="SMT"):
        eng.validate_disjoint_cpu_sets(["0,48"], topology=lscpu_out)


# ---- Container execution & exit evidence ----------------------------------


def test_run_container_preserves_exit_evidence_before_cleanup(tmp_path):
    calls = []
    log_path = tmp_path / "part.log"
    evidence_path = tmp_path / "evidence.json"

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["docker", "run"]:
            if kwargs.get("stdout"):
                kwargs["stdout"].write("simulated error output\n")
            return subprocess.CompletedProcess(cmd, 137)
        if cmd[:2] == ["docker", "inspect"]:
            payload = json.dumps([{"Id": "cid123", "State": {"ExitCode": 137, "OOMKilled": True, "Status": "exited"}}])
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    res = eng.run_container(
        ["docker", "run", "--name", "sr-test-oom", "img", "cmd"],
        name="sr-test-oom",
        log_path=log_path,
        evidence_path=evidence_path,
        runner=fake_runner,
    )
    assert res["returncode"] == 137
    assert res["oom_killed"] is True
    assert [c[:2] for c in calls] == [["docker", "run"], ["docker", "inspect"], ["docker", "rm"]]
    assert evidence_path.is_file()
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert saved["returncode"] == 137
    assert saved["oom_killed"] is True
    assert "simulated error output" in log_path.read_text(encoding="utf-8")


# ---- verify_partition -----------------------------------------------------


def test_verify_partition_valid_1d2d_and_pure_2d_base(tmp_path):
    m1 = _make_model(tmp_path / "valid_1d2d", has_1d=True)
    _write_partitioned_files(m1, ranks=2, has_1d=True)
    res = eng.verify_partition(m1, ranks=2)
    assert res["ok"] is True
    assert res["errors"] == []
    assert res["xml_processes"] == [0, 1]
    assert res["mpi_communicator"] == "DFM_COMM_DFMWORLD"
    assert len(res["domains"]) == 2

    m2 = _make_model(tmp_path / "valid_2d", has_1d=False)
    _write_partitioned_files(m2, ranks=2, has_1d=False)
    res2 = eng.verify_partition(m2, ranks=2)
    assert res2["ok"] is True


def test_verify_partition_catches_missing_network(tmp_path):
    m = _make_model(tmp_path / "missing_net")
    _write_partitioned_files(m, ranks=2)
    (m / "dflowfm" / "DFM_0001_net.nc").unlink()

    res = eng.verify_partition(m, ranks=2)
    assert res["ok"] is False
    assert 1 in res["missing"]
    assert res["errors"]


def test_verify_partition_catches_repeated_rank_reference(tmp_path):
    m = _make_model(tmp_path / "dup_ref")
    _write_partitioned_files(m, ranks=2)
    _write_mdu(m / "dflowfm" / "DFM_0001.mdu", "DFM_0000_net.nc", icgsolver=6)

    res = eng.verify_partition(m, ranks=2)
    assert res["ok"] is False
    assert 1 in res["wrong_net"]
    assert "DFM_0000_net.nc" in res["duplicate_net"]


def test_verify_partition_catches_pure_2d_rank(tmp_path):
    m = _make_model(tmp_path / "pure_2d", has_1d=True)
    _write_partitioned_files(m, ranks=2, has_1d=True, pure_2d_ranks=(1,))

    res = eng.verify_partition(m, ranks=2)
    assert res["ok"] is False
    assert res["pure_2d"] == [1]


def test_verify_partition_catches_spurious_extra_rank(tmp_path):
    m = _make_model(tmp_path / "extra_rank")
    _write_partitioned_files(m, ranks=2)
    _write_mdu(m / "dflowfm" / "DFM_0002.mdu", "DFM_0002_net.nc", icgsolver=6)
    _write_net(m / "dflowfm" / "DFM_0002_net.nc", n_2d=3, n_1d=2, domain=2)

    res = eng.verify_partition(m, ranks=2)
    assert res["ok"] is False
    assert "DFM_0002.mdu" in res["extra"]
    assert "DFM_0002_net.nc" in res["extra"]


def test_verify_partition_catches_xml_rank_mismatch(tmp_path):
    m = _make_model(tmp_path / "xml_mismatch")
    _write_partitioned_files(m, ranks=2)
    part.write_parallel_dimr(m, "DFM", "dflowfm", "DFM.mdu", ndomains=3)

    res = eng.verify_partition(m, ranks=2)
    assert res["ok"] is False
    assert any("process" in e.lower() or "xml" in e.lower() for e in res["errors"])


# ---- partition_wob_submodel.py Docker & legacy modes ----------------------


def test_partition_wrapper_docker_mode_retries_and_no_native_call(dataset, make_config, monkeypatch):
    cfg_path, _ = _make_engine_cfg(dataset, make_config, space_in_paths=True)
    model = _make_model(dataset / "work with spaces" / "stage_model", has_1d=True)
    seen_docker = []
    attempt_counter = {"n": 0}

    def forbid_native(*args, **kwargs):
        raise AssertionError("native engine_command must not be called in --docker-config mode")

    monkeypatch.setattr(part, "engine_command", forbid_native)

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            seen_docker.append(list(cmd))
            attempt_counter["n"] += 1
            pure = (1,) if attempt_counter["n"] == 1 else ()
            _write_partitioned_files(model, ranks=2, has_1d=True, icgsolver=6, pure_2d_ranks=pure)
            return subprocess.CompletedProcess(cmd, 0)
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='[{"State":{"ExitCode":0,"OOMKilled":false}}]', stderr="")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    monkeypatch.setattr(part.subprocess, "run", fake_run)

    monkeypatch.setattr(
        part.sys,
        "argv",
        [
            "partition_wob_submodel.py",
            str(model),
            "--ndomains",
            "2",
            "--icgsolver",
            "6",
            "--seed",
            "42",
            "--engine-bin",
            str(dataset / "nonexistent_native_bin"),
            "--docker-config",
            str(cfg_path),
        ],
    )
    part.main()
    assert len(seen_docker) == 2
    assert any("seed=42" in tok for tok in seen_docker[0])
    assert any("seed=43" in tok for tok in seen_docker[1])
    assert all("genpolygon" not in tok.lower() for cmd in seen_docker for tok in cmd)
    assert eng.verify_partition(model, ranks=2)["ok"] is True


def test_partition_wrapper_docker_mode_nonzero_exit(dataset, make_config, monkeypatch):
    cfg_path, _ = _make_engine_cfg(dataset, make_config)
    model = _make_model(dataset / "work" / "fail_model")

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(cmd, 2)
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='[{"State":{"ExitCode":2,"OOMKilled":false}}]', stderr="")
        if cmd[:2] == ["docker", "rm"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(eng.subprocess, "run", fake_run)
    args = part.parse_args(
        [str(model), "--ndomains", "2", "--icgsolver", "6", "--seed", "42", "--docker-config", str(cfg_path)]
    )
    with pytest.raises(RuntimeError, match="exit code 2"):
        part.partition_model(model, args)
    assert (model / "dflowfm" / "partition_container.json").is_file()


def test_partition_wrapper_refuses_stale_cleanup_on_published_template(dataset, make_config):
    cfg_path, _ = _make_engine_cfg(dataset, make_config)
    tpl = _make_model(dataset / "sr" / "template" / "coarse")
    _write_partitioned_files(tpl, ranks=2)
    (tpl / sc.SUCCESS).write_text('{"fingerprint":"abc"}\n', encoding="utf-8")
    existing = tpl / "dflowfm" / "DFM_0000.mdu"
    assert existing.is_file()

    args = part.parse_args(
        [str(tpl), "--ndomains", "2", "--icgsolver", "6", "--seed", "42", "--docker-config", str(cfg_path)]
    )
    with pytest.raises(RuntimeError, match="published"):
        part.partition_model(tpl, args)
    assert existing.is_file()


def test_partition_wrapper_legacy_cli_unchanged(tmp_path, monkeypatch):
    model = _make_model(tmp_path / "legacy_model", has_1d=True)
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    exe_name = "dflowfm-cli.exe" if os.name == "nt" else "dflowfm"
    fake_exe = fake_bin / exe_name
    fake_exe.write_text("", encoding="utf-8")

    native_calls = []

    def fake_native_run(cmd, **kwargs):
        native_calls.append(list(cmd))
        _write_partitioned_files(model, ranks=2, has_1d=True, icgsolver=6)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(part.subprocess, "run", fake_native_run)
    monkeypatch.setattr(
        part.sys,
        "argv",
        [
            "partition_wob_submodel.py",
            str(model),
            "--ndomains",
            "2",
            "--icgsolver",
            "6",
            "--seed",
            "7",
            "--engine-bin",
            str(fake_bin),
        ],
    )
    part.main()
    assert len(native_calls) == 1
    assert native_calls[0][0] == str(fake_exe)
    assert native_calls[0][1] == "--partition:ndomains=2:contiguous=1:method=1:icgsolver=6:seed=7"
    assert (model / "dimr_config_parallel.xml").is_file()
    assert (model / "run_parallel.bat").is_file()
    assert (model / "run_parallel.sh").is_file()


def test_verify_partition_catches_solver_and_communicator_mismatch(tmp_path):
    m = _make_model(tmp_path / "solver_comm")
    _write_partitioned_files(m, ranks=2, icgsolver=4)
    xml = m / "dimr_config_parallel.xml"
    xml.write_text(xml.read_text(encoding="utf-8").replace("DFM_COMM_DFMWORLD", "WRONG_COMM"), encoding="utf-8")

    res = eng.verify_partition(m, ranks=2, icgsolver=6)
    assert res["ok"] is False
    assert res["icgsolver_mismatch"] == [0, 1]
    assert any("mpiCommunicator" in e for e in res["errors"])


def test_sr_engine_cli_verify_exit_codes(dataset, make_config):
    cfg_path, _ = _make_engine_cfg(dataset, make_config)
    m = _make_model(dataset / "work" / "cli_model")
    _write_partitioned_files(m, ranks=2)

    assert eng.main(["--config", str(cfg_path), "verify", "--model", str(m), "--ranks", "2"]) == 0
    (m / "dflowfm" / "DFM_0001_net.nc").unlink()
    assert eng.main(["--config", str(cfg_path), "verify", "--model", str(m), "--ranks", "2"]) == 1

