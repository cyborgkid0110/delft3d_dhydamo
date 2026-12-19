import json
import os
import re
import shutil
from pathlib import Path

import netCDF4
import numpy as np
import pytest
from hydrolib.core.dflowfm.net.models import Network

from tool.scripts import landuse_fields as fields
from tool.scripts import sr_template as template


@pytest.fixture
def pulse_inputs(tmp_path):
    sr = tmp_path / "sr"
    net = sr / "mesh" / "coarse" / "mesh2d_net.nc"
    net.parent.mkdir(parents=True)
    network = Network()
    network.mesh2d_create_rectilinear_within_extent((1000.0, 1000.0, 1040.0, 1040.0), 10, 10)
    network.to_file(net)
    with netCDF4.Dataset(net, "a") as ds:
        ds["mesh2d_face_z"][:] = 23
    xy = fields.read_faces(net)
    published = sr / "fields" / "coarse"
    published.mkdir(parents=True)
    np.savetxt(published / "manning.xyz", np.column_stack((xy, np.full(len(xy), 0.05))))
    np.savetxt(published / "infiltration.xyz", np.column_stack((xy, np.full(len(xy), 24.0))))
    config = tmp_path / "config.yaml"
    config.write_text("dataset: .\ndelft_root: .\nengine_bin: .\nimage: test-image\n", encoding="utf-8")
    return config, sr, net, published


def test_output_edit_preserves_boundary_and_threshold_settings(tmp_path):
    mdu = tmp_path / "DFM.mdu"
    ext = tmp_path / "bnd.ext"
    boundaries = b"[Boundary]\nquantity = waterlevelbnd\nforcingFile = stage.bc\n"
    ext.write_bytes(boundaries)
    mdu.write_text(
        "[External Forcing]\nExtForceFileNew = bnd.ext\nRainfall = 1\n"
        "[Numerics]\nepsHu = 0.000314\n"
        "[Output]\nmapformat = 1\nMAPFORMAT = 2\nwrimap_waterdepth = 0\n"
        "Wrimap_waterlevel_s1 = 1\nWrimap_wet_waterdepth_threshold = 0.0002718\n",
        encoding="utf-8",
    )
    template.configure_depth_output(mdu)
    text = mdu.read_text(encoding="utf-8")
    assert len(re.findall(r"^mapformat\s*=", text, re.MULTILINE | re.IGNORECASE)) == 1
    for expected in (
        "mapformat = 4", "wrimap_waterdepth = 1", "Wrimap_waterlevel_s1 = 0",
        "ExtForceFileNew = bnd.ext", "Rainfall = 1", "epsHu = 0.000314",
        "Wrimap_wet_waterdepth_threshold = 0.0002718",
    ):
        assert expected in text
    assert ext.read_bytes() == boundaries
    template.configure_depth_output(mdu)
    assert mdu.read_text(encoding="utf-8") == text


def test_attach_published_fields_copies_bytes_into_private_model(pulse_inputs):
    _, sr, net, published = pulse_inputs
    fm = sr / "work" / "model" / "coarse" / "delft3d_model" / "dflowfm"
    fm.mkdir(parents=True)
    shutil.copyfile(net, fm / "DFM_net.nc")
    (fm / "DFM.mdu").write_text("[Geometry]\nnetFile = DFM_net.nc\n", encoding="utf-8")
    initial = "[Initial]\nquantity = waterdepth\nlocationType = 1d\nvalue = 0\n"
    (fm / "fieldFile.ini").write_text(initial, encoding="utf-8")
    fields.attach_fields(fm, published)
    attached = fm / "infiltration.xyz"
    original = (published / attached.name).read_bytes()
    assert attached.read_bytes() == original and not attached.is_symlink()
    assert initial in (fm / "fieldFile.ini").read_text(encoding="utf-8")
    attached.write_bytes(b"modified private copy")
    assert (published / attached.name).read_bytes() == original


def write_map(fm, initial, terminal, time_values, time_units):
    path = fm / "output" / "DFM_map.nc"
    path.parent.mkdir()
    shutil.copyfile(fm / "DFM_net.nc", path)
    with netCDF4.Dataset(path, "a") as ds:
        ds.createDimension("time", 2)
        time = ds.createVariable("time", "f8", ("time",))
        time.units = time_units
        time[:] = time_values
        depths = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"))
        depths[0, :] = initial
        depths[1, :] = terminal


@pytest.mark.parametrize(
    ("mode", "verdict"),
    [
        ("matched", 0), ("24x", 1), ("control_initial", 1), ("control_stop", 1),
        ("control_reference", 1), ("control_equivalent_clock", 0),
    ],
)
def test_pulse_gate_checks_control_storage_and_clock(pulse_inputs, monkeypatch, mode, verdict):
    config, sr, _, published = pulse_inputs
    before = (published / "infiltration.xyz").read_bytes()

    def run(argv, *, name, log_path, evidence_path):
        fm = log_path.parent / "dflowfm"
        ext = (fm / "bnd.ext").read_text(encoding="utf-8").lower()
        mdu = (fm / "DFM.mdu").read_text(encoding="utf-8").lower()
        assert "[boundary]" not in ext and "[meteo]" in ext and "evaporation = 0" in mdu
        with netCDF4.Dataset(fm / "DFM_net.nc") as ds:
            assert not any("1d" in name for name in ds.variables)
            assert np.all(ds["mesh2d_face_z"][:] == 0)
        control = name.endswith("control")
        capacity = np.loadtxt(fm / "infiltration.xyz", usecols=(2,))
        assert np.all(capacity == (0 if control else 24))
        initial = 0.0505 if control and mode == "control_initial" else 0.05
        stop = 450 if control and mode == "control_stop" else 900
        time_values = [0, stop]
        time_units = "seconds since 2026-01-01 00:00:00"
        if control and mode == "control_reference":
            time_units = "seconds since 2026-01-02 00:00:00"
        if control and mode == "control_equivalent_clock":
            time_units = "minutes since 2025-12-31 00:00:00"
            time_values = [1440, 1455]
        loss = 0 if control else (0.006 if mode == "24x" else 0.00025)
        write_map(fm, initial, 0.051 - loss, time_values, time_units)
        return {"returncode": 0}

    monkeypatch.setattr(template.sr_engine, "run_container", run)
    result = template.main(["--config", str(config), "pulse"])
    assert (published / "infiltration.xyz").read_bytes() == before
    assert not (sr / "template").exists()
    assert result == verdict
    report = json.loads((sr / "checks" / "pulse" / "result.json").read_text(encoding="utf-8"))
    assert report["ok"] == (verdict == 0)
    if verdict:
        assert report["error"]


def test_live_pulse_writes_depth_as_only_2d_timeseries(pulse_inputs, monkeypatch):
    engine_root = os.getenv("HYD_QA_DFLOW_ROOT")
    image = os.getenv("HYD_QA_DFLOW_IMAGE")
    if not engine_root or not image:
        pytest.skip("live D-Flow FM scratch test requires HYD_QA_DFLOW_ROOT and HYD_QA_DFLOW_IMAGE")
    config, sr, _, _ = pulse_inputs
    root = Path(engine_root)
    config.write_text(
        f"dataset: .\ndelft_root: {json.dumps(str(root))}\n"
        f"engine_bin: {json.dumps(str(root / 'build_fm-suite_release/install/bin'))}\n"
        f"image: {json.dumps(image)}\n",
        encoding="utf-8",
    )

    docker_argv, run_container = template.sr_engine.docker_argv, template.sr_engine.run_container
    prefix = f"hyd-t10-qa-{os.getpid()}-"
    monkeypatch.setattr(
        template.sr_engine, "docker_argv",
        lambda cfg, model, action, name, **kw: docker_argv(cfg, model, action, prefix + name, **kw),
    )
    monkeypatch.setattr(
        template.sr_engine, "run_container",
        lambda argv, *, name, **kw: run_container(argv, name=prefix + name, **kw),
    )
    code = template.main(["--config", str(config), "pulse"])
    pulse = sr / "checks" / "pulse"
    if code:
        logs = {p.parent.name: p.read_text(encoding="utf-8", errors="replace")[-4000:] for p in pulse.glob("*/pulse.log")}
        pytest.fail(str(logs))
    summary = json.loads((pulse / "result.json").read_text(encoding="utf-8"))
    assert summary["control_gain_m3"] == pytest.approx(1.6, rel=0.05)
    assert summary["measured_m3"] == pytest.approx(0.4, rel=0.05)
    for label in ("control", "active"):
        with netCDF4.Dataset(pulse / label / "dflowfm" / "output" / "DFM_map.nc") as ds:
            depth_series = {
                name for name, var in ds.variables.items()
                if "time" in var.dimensions and any(dim.startswith("mesh2d_") for dim in var.dimensions)
            }
            assert depth_series == {"mesh2d_waterdepth"}
            np.testing.assert_allclose(ds["time"][:], [0, 900], atol=1e-6, rtol=0)
