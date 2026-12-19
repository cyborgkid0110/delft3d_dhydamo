import json
import os
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
from shapely.geometry import LineString, box

from tool.scripts import landuse_fields as lf
from tool.scripts import sr_common as sc
from tool.scripts import sr_template as st


CROSSDEF_BASE = "crossdeffile                   = crsdef.ini       # Cross section definitions file (*.ini)"
CROSSDEF_PARTITION = "CrossDefFile = crsdef.ini       # Cross section definitions file (*.ini)"


def _write_mini_net(path, *, faces=4, z_vals=None, with_1d=True, with_links=True, domain_rank=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.8 UGRID-1.0 Deltares-0.10"
        ds.createDimension("mesh2d_nNodes", faces * 4)
        ds.createDimension("mesh2d_nFaces", faces)
        ds.createDimension("mesh2d_nMax_face_nodes", 4)
        nx = ds.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))
        ny = ds.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))
        fx = ds.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))
        fy = ds.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))
        fz = ds.createVariable("mesh2d_face_z", "f8", ("mesh2d_nFaces",))
        fn = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"))
        fn.start_index = 1
        node_x, node_y, face_x, face_y = [], [], [], []
        face_nodes = []
        for i in range(faces):
            x0, y0 = 930000.0 + i * 20.0, 4225000.0
            base = i * 4 + 1
            node_x.extend([x0, x0 + 10.0, x0 + 10.0, x0])
            node_y.extend([y0, y0, y0 + 10.0, y0 + 10.0])
            face_x.append(x0 + 5.0)
            face_y.append(y0 + 5.0)
            face_nodes.append([base, base + 1, base + 2, base + 3])
        nx[:] = node_x
        ny[:] = node_y
        fx[:] = face_x
        fy[:] = face_y
        fz[:] = np.full(faces, 25.0) if z_vals is None else np.asarray(z_vals, dtype=float)
        fn[:] = np.asarray(face_nodes, dtype=np.int32)
        if domain_rank is not None:
            dom = ds.createVariable("mesh2d_netelem_domain", "i4", ("mesh2d_nFaces",))
            dom[:] = np.full(faces, domain_rank, dtype=np.int32)
        if with_1d:
            ds.createDimension("mesh1d_nNodes", 2)
            x1 = ds.createVariable("mesh1d_node_x", "f8", ("mesh1d_nNodes",))
            y1 = ds.createVariable("mesh1d_node_y", "f8", ("mesh1d_nNodes",))
            x1[:] = [930005.0, 930025.0]
            y1[:] = [4225005.0, 4225005.0]
            if domain_rank is not None:
                d1 = ds.createVariable("mesh1d_netelem_domain", "i4", ("mesh1d_nNodes",))
                d1[:] = np.full(2, domain_rank, dtype=np.int32)
        if with_links:
            ds.createDimension("nLink1D2D", 2)
            ds.createDimension("Two", 2)
            lk = ds.createVariable("link1d2d", "i4", ("nLink1D2D", "Two"))
            lk[:] = [[1, 1], [2, 2]]
            ct = ds.createVariable("link1d2d_contact_type", "i4", ("nLink1D2D",))
            ct[:] = [3, 5]


def _write_mini_map_nc(path, *, faces=4, depths_t0=None, depths_t1=None, extra_2d_var=None, include_depth=True, include_domain=True, times=(0.0, 900.0), face_xy_offset=0.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("mesh2d_nNodes", faces * 4)
        ds.createDimension("mesh2d_nFaces", faces)
        ds.createDimension("mesh2d_nMax_face_nodes", 4)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "seconds since 2026-01-01 00:00:00"
        t[:] = list(times)
        nx = ds.createVariable("mesh2d_node_x", "f8", ("mesh2d_nNodes",))
        ny = ds.createVariable("mesh2d_node_y", "f8", ("mesh2d_nNodes",))
        fx = ds.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))
        fy = ds.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))
        ba = ds.createVariable("mesh2d_flowelem_ba", "f8", ("mesh2d_nFaces",))
        fn = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"))
        fn.start_index = 1
        node_x, node_y, face_x, face_y, face_nodes = [], [], [], [], []
        for i in range(faces):
            x0, y0 = 930000.0 + i * 20.0, 4225000.0
            base = i * 4 + 1
            node_x.extend([x0, x0 + 10.0, x0 + 10.0, x0])
            node_y.extend([y0, y0, y0 + 10.0, y0 + 10.0])
            face_x.append(x0 + 5.0)
            face_y.append(y0 + 5.0)
            face_nodes.append([base, base + 1, base + 2, base + 3])
        nx[:] = node_x
        ny[:] = node_y
        fx[:] = np.asarray(face_x) + face_xy_offset  # FM writes flow-node (circumcentre) positions, not centroids
        fy[:] = np.asarray(face_y) - face_xy_offset
        ba[:] = np.full(faces, 100.0)
        fn[:] = np.asarray(face_nodes, dtype=np.int32)
        if include_domain:
            dom = ds.createVariable("mesh2d_flowelem_domain", "i4", ("mesh2d_nFaces",))
            dom[:] = np.zeros(faces, dtype=np.int32)
        if include_depth:
            wd = ds.createVariable("mesh2d_waterdepth", "f8", ("time", "mesh2d_nFaces"))
            wd[0, :] = np.full(faces, 0.05) if depths_t0 is None else depths_t0
            wd[1, :] = np.full(faces, 0.051) if depths_t1 is None else depths_t1
        if extra_2d_var is not None:
            ex = ds.createVariable(extra_2d_var, "f8", ("time", "mesh2d_nFaces"))
            ex[:] = 0.0


def _mini_mdu_text(*, water_lev_ini="0.0", icg_solver="4"):
    return (
        "[General]\n"
        "fileVersion = 1.09\n"
        "\n"
        "[Geometry]\n"
        "netFile = DFM_net.nc\n"
        f"waterLevIni = {water_lev_ini}\n"
        "bedLevType = 1\n"
        "slotw1D = 0.01\n"
        "structureFile = structures.ini\n"
        "crossLocFile = crsloc.ini\n"
        "crossDefFile = crsdef.ini\n"
        "storageNodeFile = nodeFile.ini\n"
        "frictFile = roughness_0.ini\n"
        "iniFieldFile = fieldFile.ini\n"
        "\n"
        "[Numerics]\n"
        "CFLMax = 0.9\n"
        f"icgSolver = {icg_solver}\n"
        "epsHu = 0.0001\n"
        "\n"
        "[Physics]\n"
        "unifFrictType = 0\n"
        "\n"
        "[Time]\n"
        "refDate = 20260308\n"
        "tUnit = M\n"
        "dtUser = 300.0\n"
        "dtMax = 300.0\n"
        "dtInit = 5.0\n"
        "autoTimestep = 0\n"
        "tStart = 0.0\n"
        "tStop = 10800.0\n"
        "\n"
        "[External Forcing]\n"
        "extForceFileNew = bnd.ext\n"
        "evaporation = 1\n"
        "rainfall = 1\n"
        "\n"
        "[Output]\n"
        "outputDir = output\n"
        "mapFormat = 1\n"
        "mapInterval = 300.0 0.0 10800.0\n"
        "hisInterval = 300.0 0.0 10800.0\n"
        "rstInterval = 3600.0\n"
        "classMapInterval = 600.0\n"
        "wrimap_every_dt = 1\n"
        "wrimap_waterdepth = 0\n"
        "Wrimap_waterdepth = 1\n"
        "wrimap_waterLevel_s0 = 1\n"
        "wrimap_waterLevel_s1 = 1\n"
        "wrimap_velocity_vector = 1\n"
        "wrimap_flow_flux_q1 = 1\n"
        "wrimap_tauCurrent = 1\n"
        "wrimap_chezy = 1\n"
        "wrimap_horizontal_viscosity_viu = 1\n"
        "wrimap_horizontal_diffusivity_diu = 1\n"
        "wrimap_rain = 1\n"
        "wrimap_flow_analysis = 1\n"
        "wrimap_numLimdt = 1\n"
        "wrimap_ancillary_variables = 1\n"
        "wrimap_wet_waterDepth_threshold = 2e-05\n"
        "writepart_domain = 1\n"
    )


def _write_dimr_xml(path, *, parallel=False, ranks=20):
    procs = " ".join(str(i) for i in range(ranks))
    extra = f"    <process>{procs}</process>\n    <mpiCommunicator>DFM_COMM_DFMWORLD</mpiCommunicator>\n" if parallel else ""
    Path(path).write_text(
        '<?xml version="1.0" ?>\n'
        '<dimrConfig xmlns="http://schemas.deltares.nl/dimr">\n'
        '  <control><start name="DFM"/></control>\n'
        '  <component name="DFM">\n'
        '    <library>dflowfm</library>\n'
        '    <workingDir>dflowfm</workingDir>\n'
        '    <inputFile>DFM.mdu</inputFile>\n'
        f"{extra}"
        "  </component>\n"
        "</dimrConfig>\n",
        encoding="utf-8",
    )


def _build_mini_template(root, *, ranks=20, faces=4, configure=True, attach=True, partition=True):
    root = Path(root)
    fm = root / "dflowfm"
    fm.mkdir(parents=True, exist_ok=True)
    _write_dimr_xml(root / "dimr_config.xml", parallel=False)
    _write_mini_net(fm / "DFM_net.nc", faces=faces)
    (fm / "DFM.mdu").write_text(_mini_mdu_text(), encoding="utf-8")
    (fm / "fieldFile.ini").write_text(
        "[General]\nfileVersion = 2.00\nfileType = iniField\n\n"
        "[Initial]\nquantity = waterdepth\ndataFile = initialwaterdepth.ini\ndataFileType = 1dField\noperand = O\nlocationType = all\n\n"
        "[Initial]\nquantity = waterdepth\ndataFile = 2D_extent.pol\ndataFileType = polygon\ninterpolationMethod = constant\noperand = O\nlocationType = 2d\nvalue = 0.0\n",
        encoding="utf-8",
    )
    (fm / "initialwaterdepth.ini").write_text(
        "[General]\nfileVersion = 2.00\nfileType = 1dField\n\n"
        "[Global]\nquantity = waterdepth\nvalue = 0.0\n\n"
        "[Branch]\nbranchId = R_1\nnumLocations = 1\nchainage = 5.0\nvalues = 0.0\n",
        encoding="utf-8",
    )
    (fm / "2D_extent.pol").write_text("region_0\n4 2\n0 0\n1 0\n1 1\n0 1\n", encoding="utf-8")
    (fm / "bnd.ext").write_text(
        "[General]\nfileVersion = 2.01\nfileType = extForce\n\n"
        "[Boundary]\nquantity = dischargebnd\nnodeId = 930005.0_4225005.0\nforcingFile = boundaryconditions.bc\n\n"
        "[Meteo]\nquantity = rainfall\nforcingFile = rainfall.bc\nforcingFileType = bcAscii\noperand = O\n",
        encoding="utf-8",
    )
    (fm / "boundaryconditions.bc").write_text("[General]\nfileVersion = 1.01\nfileType = boundConds\n", encoding="utf-8")
    (fm / "rainfall.bc").write_text("[General]\nfileVersion = 1.01\nfileType = boundConds\n", encoding="utf-8")
    (fm / "structures.ini").write_text("[General]\nfileVersion = 2.00\n", encoding="utf-8")
    (fm / "crsloc.ini").write_text("[CrossSection]\nid = R_1_0\nbranchId = R_1\nchainage = 0.0\nshift = 20.0\ndefinitionId = def1\n", encoding="utf-8")
    (fm / "crsdef.ini").write_text("[Definition]\nid = def1\ntype = circle\ndiameter = 1.0\n", encoding="utf-8")
    (fm / "roughness_0.ini").write_text("[Global]\nfrictionType = Manning\nfrictionValue = 0.023\n", encoding="utf-8")
    (fm / "nodeFile.ini").write_text(
        "[StorageNode]\nid = J_1\nuseTable = false\nbedLevel = 20.0\nstreetLevel = 25.0\narea = 1.0\n",
        encoding="utf-8",
    )

    xy = lf.read_faces(fm / "DFM_net.nc")
    fields_tmp = root.parent / f"{root.name}_fields_src"
    fields_tmp.mkdir(parents=True, exist_ok=True)
    lf._xyz(fields_tmp / "manning.xyz", xy, np.full(faces, 0.05))
    lf._xyz(fields_tmp / "infiltration.xyz", xy, np.array([0.0, 24.0, 9.0, 54.0][:faces]))
    if attach:
        lf.attach_fields(fm, fields_tmp)
    if configure:
        st.configure_depth_output(fm / "DFM.mdu")
    if partition:
        _write_dimr_xml(root / "dimr_config_parallel.xml", parallel=True, ranks=ranks)
        base_text = (fm / "DFM.mdu").read_text(encoding="utf-8")
        for r in range(ranks):
            _write_mini_net(fm / f"DFM_{r:04d}_net.nc", faces=faces, domain_rank=r)
            txt = base_text.replace("netFile = DFM_net.nc", f"netFile = DFM_{r:04d}_net.nc")
            txt = txt.replace("icgSolver = 4", "icgSolver = 6")
            (fm / f"DFM_{r:04d}.mdu").write_text(txt, encoding="utf-8")
    return root


def _parse_section_keys(path):
    sections = {}
    cur = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and "]" in s:
            cur = s[1 : s.index("]")].strip().lower()
            sections.setdefault(cur, [])
        elif "=" in s and cur is not None:
            k, v = s.split("=", 1)
            sections[cur].append((k.strip().lower(), v.split("#", 1)[0].strip()))
    return sections


def test_configure_depth_output_sets_keys_deduplicates_and_preserves_thresholds_and_rain(tmp_path):
    mdu = tmp_path / "DFM.mdu"
    mdu.write_text(_mini_mdu_text(), encoding="utf-8")

    st.configure_depth_output(mdu)
    first = mdu.read_text(encoding="utf-8")
    st.configure_depth_output(mdu)
    assert mdu.read_text(encoding="utf-8") == first

    sections = _parse_section_keys(mdu)
    for sec, pairs in sections.items():
        keys = [k for k, _ in pairs]
        assert len(keys) == len(set(keys)), f"duplicate keys in [{sec}]: {keys}"

    by_sec = {sec: dict(pairs) for sec, pairs in sections.items()}
    assert by_sec["time"]["autotimestep"] == "1"
    assert by_sec["time"]["dtinit"] == "1"
    assert by_sec["time"]["dtuser"] == "900"
    assert by_sec["time"]["dtmax"] == "900"
    assert by_sec["time"]["tunit"] == "S"
    assert by_sec["numerics"]["cflmax"] == "0.7"
    assert by_sec["numerics"]["epshu"] == "0.0001"
    assert by_sec["geometry"]["slotw1d"] == "0.01"
    assert by_sec["external forcing"]["rainfall"] == "1"
    assert by_sec["external forcing"]["extforcefilenew"] == "bnd.ext"

    out = by_sec["output"]
    assert out["mapformat"] == "4"
    assert out["mapinterval"] == "900"
    assert out["hisinterval"] == "0"
    assert out["rstinterval"] == "0"
    assert out["classmapinterval"] == "0"
    assert out["wrimap_every_dt"] == "0"
    assert out["wrimap_waterdepth"] == "1"
    assert out["writepart_domain"] == "1"
    assert out["wrimap_wet_waterdepth_threshold"] == "2e-05"
    for key in st.DISABLED_MAP_KEYS:
        assert out[key.lower()] == "0", f"{key} must be 0"
    assert "wrimap_wet_waterdepth_threshold" not in {k.lower() for k in st.DISABLED_MAP_KEYS}


def test_validate_map_variables_accepts_depth_only_and_rejects_extra_2d_series(tmp_path):
    good = tmp_path / "good_map.nc"
    _write_mini_map_nc(good)
    assert st.validate_map_variables(good, require_domain=True)["ok"] is True

    extra = tmp_path / "extra_map.nc"
    _write_mini_map_nc(extra, extra_2d_var="mesh2d_s1")
    res = st.validate_map_variables(extra, require_domain=True)
    assert res["ok"] is False
    assert "mesh2d_s1" in res["unexpected_2d_vars"]

    no_depth = tmp_path / "nodepth_map.nc"
    _write_mini_map_nc(no_depth, include_depth=False)
    assert st.validate_map_variables(no_depth, require_domain=True)["ok"] is False

    no_dom = tmp_path / "nodom_map.nc"
    _write_mini_map_nc(no_dom, include_domain=False)
    assert st.validate_map_variables(no_dom, require_domain=True)["ok"] is False
    assert st.validate_map_variables(no_dom, require_domain=False)["ok"] is True


def test_pulse_check_accepts_exact_and_rejects_24x_and_water_limitation():
    area = np.array([100.0, 200.0, 150.0, 250.0])
    cap = np.array([0.0, 1.0, 0.375, 2.25])  # mm/h: road, residential, commercial, open
    d0 = np.full(4, 0.05)
    rain_mm = 1.0
    seconds = 900.0
    d_ctrl = d0 + rain_mm / 1000.0
    loss_m = cap * (seconds / 3600.0) / 1000.0

    ok = st.pulse_check(area, cap, d0, d_ctrl - loss_m, rain_mm, seconds)
    assert ok["ok"] is True
    assert ok["rel_error"] == pytest.approx(0.0, abs=1e-12)

    ok_paired = st.pulse_check(area, cap, d0, d_ctrl - loss_m * 1.04, rain_mm, seconds, depth_end_control=d_ctrl)
    assert ok_paired["ok"] is True

    bad_6pct = st.pulse_check(area, cap, d0, d_ctrl - loss_m * 1.06, rain_mm, seconds, depth_end_control=d_ctrl)
    assert bad_6pct["ok"] is False
    assert bad_6pct["gates"]["within_tolerance"] is False

    bad_24x_high = st.pulse_check(area, cap, d0, d_ctrl - loss_m * 24.0, rain_mm, seconds, depth_end_control=d_ctrl)
    assert bad_24x_high["ok"] is False
    assert bad_24x_high["ratio"] == pytest.approx(24.0, rel=1e-6)

    bad_24x_low = st.pulse_check(area, cap, d0, d_ctrl - loss_m / 24.0, rain_mm, seconds, depth_end_control=d_ctrl)
    assert bad_24x_low["ok"] is False
    assert bad_24x_low["ratio"] == pytest.approx(1.0 / 24.0, rel=1e-6)

    bad_rain = st.pulse_check(area, cap, d0, d0 - loss_m, rain_mm, seconds, depth_end_control=d0)
    assert bad_rain["ok"] is False
    assert bad_rain["gates"]["rain_confirmed"] is False

    bad_zero_cap = st.pulse_check(area, np.zeros(4), d0, d_ctrl, rain_mm, seconds, depth_end_control=d_ctrl)
    assert bad_zero_cap["ok"] is False
    assert bad_zero_cap["gates"]["positive_expected_loss"] is False

    bad_dry = st.pulse_check(area, np.array([0.0, 4.0, 4.0, 4.0]), np.zeros(4), np.zeros(4), 0.2, seconds)
    assert bad_dry["ok"] is False
    assert bad_dry["gates"]["no_water_limitation"] is False


def test_pulse_check_requires_control_to_start_from_same_storage():
    area = np.full(4, 100.0)
    cap = np.full(4, 1.0)
    d0 = np.full(4, 0.05)
    d_ctrl = d0 + 0.001
    d_act = d_ctrl - 0.00025
    ok = st.pulse_check(area, cap, d0, d_act, 1.0, 900.0, depth_end_control=d_ctrl, depth_start_control=d0)
    assert ok["ok"] is True and ok["initial_storage_diff_m"] == 0.0

    deeper = st.pulse_check(area, cap, d0, d_act, 1.0, 900.0, depth_end_control=d_ctrl, depth_start_control=d0 + 0.0005)
    assert deeper["ok"] is False
    assert "same_initial_storage" in deeper["failed_gates"]
    assert deeper["initial_storage_diff_m"] == pytest.approx(0.0005)

    only_inactive_differs = st.pulse_check(
        area, np.array([0.0, 1.0, 1.0, 1.0]), d0, d_act, 1.0, 900.0,
        depth_end_control=d_ctrl, depth_start_control=d0 + np.array([0.01, 0, 0, 0]),
    )
    assert "same_initial_storage" not in only_inactive_differs["failed_gates"]


def test_check_pulse_clocks_requires_identical_timestamps_ending_at_plan():
    assert st.check_pulse_clocks([0, 900], [0, 900], 900) == []
    assert st.check_pulse_clocks([0, 450], [0, 900], 900)
    assert st.check_pulse_clocks([0, 450, 900], [0, 900], 900)
    assert st.check_pulse_clocks([0, 450], [0, 450], 900)
    assert st.check_pulse_clocks([0], [0], 900)
    assert st.check_pulse_clocks([300, 900], [300, 900], 900)


def test_map_times_are_decoded_against_their_reference_date(tmp_path):
    def times(units):
        path = tmp_path / "t.nc"
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("time", 2)
            t = ds.createVariable("time", "f8", ("time",))
            t.units = units
            t[:] = [0.0, 900.0]
        with netCDF4.Dataset(path) as ds:
            return st._time_seconds(ds["time"], path)

    assert times("seconds since 2026-01-01 00:00:00").tolist() == [0.0, 900.0]
    assert times("minutes since 2026-01-01 00:00:00").tolist() == [0.0, 54000.0]
    assert times("seconds since 2026-01-02 00:00:00").tolist() == [86400.0, 87300.0]
    assert st.check_pulse_clocks(times("seconds since 2026-01-01"), times("seconds since 2026-01-02"), 900)
    assert st.check_pulse_clocks(times("seconds since 2026-01-02"), times("seconds since 2026-01-02"), 900)


def test_verify_template_20_partitions_and_rejects_defects(tmp_path):
    tpl = _build_mini_template(tmp_path / "tpl", ranks=20)
    st.write_manifest(tpl, mesh="coarse", ranks=20, seed=42, dt_s=900)
    rep = st.verify_template(tpl, ranks=20, dt_s=900)
    assert rep["ok"] is True, rep["errors"]

    # Mismatched XYZ coordinates
    bad_xyz = _build_mini_template(tmp_path / "bad_xyz", ranks=20)
    (bad_xyz / "dflowfm" / "manning.xyz").write_text("0.0 0.0 0.05\n", encoding="utf-8")
    st.write_manifest(bad_xyz, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_xyz, ranks=20)["ok"] is False

    # Missing rank 19
    bad_rank = _build_mini_template(tmp_path / "bad_rank", ranks=20)
    (bad_rank / "dflowfm" / "DFM_0019.mdu").unlink()
    st.write_manifest(bad_rank, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_rank, ranks=20)["ok"] is False

    # Non-dry initialization
    bad_dry = _build_mini_template(tmp_path / "bad_dry", ranks=20)
    ff = bad_dry / "dflowfm" / "fieldFile.ini"
    ff.write_text(ff.read_text(encoding="utf-8").replace("value = 0.0", "value = 0.5"), encoding="utf-8")
    st.write_manifest(bad_dry, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_dry, ranks=20)["ok"] is False

    # Placeholder bed level
    bad_bed = _build_mini_template(tmp_path / "bad_bed", ranks=20)
    _write_mini_net(bad_bed / "dflowfm" / "DFM_net.nc", faces=4, z_vals=[-999.0, 25.0, 25.0, 25.0])
    st.write_manifest(bad_bed, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_bed, ranks=20)["ok"] is False

    # Invalid storage node level
    bad_stor = _build_mini_template(tmp_path / "bad_stor", ranks=20)
    (bad_stor / "dflowfm" / "nodeFile.ini").write_text(
        "[StorageNode]\nid = J_1\nuseTable = false\nbedLevel = -9668.0\nstreetLevel = 25.0\n",
        encoding="utf-8",
    )
    st.write_manifest(bad_stor, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_stor, ranks=20)["ok"] is False

    # Stale absolute path
    bad_path = _build_mini_template(tmp_path / "bad_path", ranks=20)
    ff = bad_path / "dflowfm" / "fieldFile.ini"
    ff.write_text(ff.read_text(encoding="utf-8").replace("dataFile = 2D_extent.pol", "dataFile = G:\\abs\\2D_extent.pol"), encoding="utf-8")
    st.write_manifest(bad_path, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_path, ranks=20)["ok"] is False

    # Tampered manifest hash
    tampered = _build_mini_template(tmp_path / "tampered", ranks=20)
    st.write_manifest(tampered, mesh="coarse", ranks=20, seed=42, dt_s=900)
    (tampered / "dflowfm" / "rainfall.bc").write_text("[General]\nchanged = 1\n", encoding="utf-8")
    assert st.verify_template(tampered, ranks=20)["ok"] is False

    # Mutable symlink inside template
    bad_link = _build_mini_template(tmp_path / "bad_link", ranks=20)
    ext_file = tmp_path / "external_mutable.txt"
    ext_file.write_text("mutable", encoding="utf-8")
    link_target = bad_link / "dflowfm" / "linked_file.txt"
    try:
        os.symlink(ext_file, link_target)
    except OSError:
        pytest.skip("symlinks require privileges on this Windows host")
    st.write_manifest(bad_link, mesh="coarse", ranks=20, seed=42, dt_s=900)
    assert st.verify_template(bad_link, ranks=20)["ok"] is False


def _setup_dataset_for_cli(dataset, make_config, *, faces=4):
    delft = dataset.parent / "Delft3D"
    eng_bin = delft / "install" / "bin"
    eng_bin.mkdir(parents=True)
    dem_dir = dataset / "output" / "rasters"
    dem_dir.mkdir(parents=True)
    (dem_dir / "dem_32140.tif").write_bytes(b"fake-dem")

    sub1 = dataset / "submodels" / "sub1"
    sub1.mkdir(parents=True)
    (sub1 / "template.gpkg").write_bytes(b"gpkg")
    (sub1 / "source.yaml").write_text("hydroobject: {source: template.gpkg}\n", encoding="utf-8")
    (sub1 / "build.json").write_text('{"twod": true}\n', encoding="utf-8")

    mesh_dir = dataset / "sr" / "mesh" / "coarse"
    mesh_dir.mkdir(parents=True)
    _write_mini_net(mesh_dir / "mesh2d_net.nc", faces=faces, with_1d=False, with_links=False)

    # Land-use sources & params for regeneration test
    parcels = gpd.GeoDataFrame(
        {"HCAD_NUM": ["P1"], "group_dscr": ["Single-Family Residential"]},
        geometry=[box(929990, 4224990, 930200, 4225050)],
        crs="EPSG:32140",
    )
    parcels.to_file(dataset / "LandbaseAndRoads.gpkg", layer="parcels_landuse", driver="GPKG")
    roads = gpd.GeoDataFrame(
        {"highway": ["residential"]},
        geometry=[LineString([(929990, 4224900), (930200, 4224900)])],
        crs="EPSG:32140",
    )
    roads.to_file(dataset / "OSM_Roads.gpkg", layer="roads", driver="GPKG")

    params_src = Path(__file__).resolve().parents[2] / "houston" / "landuse_params.yaml"
    params_dst = dataset / "sr" / "landuse_params.yaml"
    params_dst.write_text(params_src.read_text(encoding="utf-8"), encoding="utf-8")

    cfg_path = make_config(
        "dataset: ..\n"
        f"delft_root: {delft.as_posix()}\n"
        f"engine_bin: {eng_bin.as_posix()}\n"
        "image: test-image:latest\n"
        "ranks: 20\n"
        "seed: 42\n"
        "dt_s: 900\n"
        "params: landuse_params.yaml\n"
    )
    assert lf.main(["--config", str(cfg_path), "generate", "--mesh", "coarse"]) == 0
    return cfg_path


@pytest.mark.parametrize("partition_line", [CROSSDEF_PARTITION, CROSSDEF_PARTITION.replace("crsdef.ini", "CrsDef.ini")])
def test_cli_build_normalizes_rank_mdus_and_regenerates_mismatched_fields(
    dataset, make_config, monkeypatch, partition_line, capsys,
):
    cfg_path = _setup_dataset_for_cli(dataset, make_config, faces=4)
    seen_cmds = []
    partitioned_mdus = {}
    base_bytes = None

    def fake_run(cmd, **kwargs):
        nonlocal base_bytes
        seen_cmds.append(list(cmd))
        script = Path(cmd[1]).name
        if script == "build_wob_submodel_model.py":
            work = Path(cmd[2])
            # Simulate DEM filtering removing 1 face (4 -> 3 faces)
            _build_mini_template(work / "delft3d_model", ranks=20, faces=3, configure=False, attach=False, partition=False)
            return SimpleNamespace(returncode=0)
        if script == "partition_wob_submodel.py":
            model_dir = Path(cmd[2])
            fm = model_dir / "dflowfm"
            _write_dimr_xml(model_dir / "dimr_config_parallel.xml", parallel=True, ranks=20)
            base_bytes = (fm / "DFM.mdu").read_bytes()
            base_text = base_bytes.decode("utf-8")
            for r in range(20):
                _write_mini_net(fm / f"DFM_{r:04d}_net.nc", faces=3, domain_rank=r)
                txt = base_text.replace("netFile = DFM_net.nc", f"netFile = DFM_{r:04d}_net.nc")
                txt = txt.replace("icgSolver = 4", "icgSolver = 6")
                txt = txt.replace("crossDefFile = crsdef.ini", CROSSDEF_BASE)
                txt = txt.replace("[Numerics]", f"{partition_line}\n[Numerics]")
                name = f"DFM_{r:04d}.mdu"
                partitioned_mdus[name] = txt.replace("\n", "\r\n").encode("utf-8")
                (fm / name).write_bytes(partitioned_mdus[name])
            return SimpleNamespace(returncode=0)
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(st.subprocess, "run", fake_run)

    tpl = dataset / "sr" / "template" / "coarse"
    if partition_line != CROSSDEF_PARTITION:
        assert st.main(["--config", str(cfg_path), "build", "--mesh", "coarse"]) == 1
        assert "DFM_0000.mdu: duplicate key(s) in [geometry]: ['crossdeffile']" in capsys.readouterr().err
        assert not (tpl / sc.SUCCESS).exists()
        return

    assert st.main(["--config", str(cfg_path), "build", "--mesh", "coarse"]) == 0
    assert len(seen_cmds) == 2
    assert "--slotw1d" in seen_cmds[0] and "0.01" in seen_cmds[0]
    assert "--duration-h" in seen_cmds[0] and "3" in seen_cmds[0]
    assert "--dt-min" in seen_cmds[0] and "15" in seen_cmds[0]
    assert "--rain-mm-h" in seen_cmds[0] and "50" in seen_cmds[0]
    assert "--docker-config" in seen_cmds[1] and "--icgsolver" in seen_cmds[1]

    manifest = json.loads((tpl / "manifest.json").read_text(encoding="utf-8"))
    assert (tpl / "dflowfm" / "DFM.mdu").read_bytes() == base_bytes
    assert set(manifest["rank_mdu_duplicates_removed"]) == {f"dflowfm/{name}" for name in partitioned_mdus}
    for name, raw in partitioned_mdus.items():
        dropped = (CROSSDEF_PARTITION + "\r\n").encode("utf-8")
        assert (tpl / "dflowfm" / name).read_bytes() == raw.replace(dropped, b"")
        assert manifest["rank_mdu_duplicates_removed"][f"dflowfm/{name}"] == [{
            "line": raw.splitlines().index(CROSSDEF_PARTITION.encode("utf-8")) + 1,
            "section": "geometry",
            "key": "crossdeffile",
            "value": "crsdef.ini",
        }]
    assert (tpl / sc.SUCCESS).is_file()
    assert st.main(["--config", str(cfg_path), "verify", "--mesh", "coarse"]) == 0

    # Second build is a no-op
    mtime_before = (tpl / "manifest.json").stat().st_mtime_ns
    assert st.main(["--config", str(cfg_path), "build", "--mesh", "coarse"]) == 0
    assert len(seen_cmds) == 2
    assert (tpl / "manifest.json").stat().st_mtime_ns == mtime_before


def test_cli_pulse_stages_isolated_cases_and_detects_24x_bug(dataset, make_config, monkeypatch):
    cfg_path = _setup_dataset_for_cli(dataset, make_config, faces=4)
    scale_factor = {"mult": 1.0}

    def fake_run_container(argv, *, name, log_path=None, evidence_path=None, runner=None):
        # Extract mounted model dir from -v <host>:/model:rw
        model_dir = None
        for i, tok in enumerate(argv):
            if tok == "-v" and i + 1 < len(argv) and argv[i + 1].endswith(":/model:rw"):
                model_dir = Path(argv[i + 1][: -len(":/model:rw")])
                break
        assert model_dir is not None
        fm = model_dir / "dflowfm"
        assert "control" in name or "active" in name
        # Verify isolated pulse model properties
        ext_txt = (fm / "bnd.ext").read_text(encoding="utf-8")
        assert "[Boundary]" not in ext_txt
        mdu_txt = (fm / "DFM.mdu").read_text(encoding="utf-8")
        assert "evaporation = 0" in mdu_txt.lower()

        d0 = np.full(4, 0.05)
        d1 = d0 + 0.001
        if "active" in name:
            cap_mm_day = np.loadtxt(fm / "infiltration.xyz", usecols=(2,))
            loss_m = (cap_mm_day / 24.0) * 0.25 / 1000.0 * scale_factor["mult"]
            d1 = d1 - loss_m
        _write_mini_map_nc(fm / "output" / "DFM_map.nc", faces=4, depths_t0=d0, depths_t1=d1, include_domain=False)
        return {"returncode": 0, "name": name}

    monkeypatch.setattr(st.sr_engine, "run_container", fake_run_container)

    assert st.main(["--config", str(cfg_path), "pulse"]) == 0
    result_path = dataset / "sr" / "checks" / "pulse" / "result.json"
    assert result_path.is_file()
    res = json.loads(result_path.read_text(encoding="utf-8"))
    assert res["ok"] is True
    assert not (dataset / "sr" / "template").exists()

    # Now simulate a 24x capacity bug
    scale_factor["mult"] = 24.0
    assert st.main(["--config", str(cfg_path), "pulse"]) == 1
    res_bad = json.loads(result_path.read_text(encoding="utf-8"))
    assert res_bad["ok"] is False


@pytest.mark.parametrize("defect", ["control_deeper_start", "control_stops_early", "both_stop_early"])
def test_cli_pulse_rejects_unpaired_control_with_reason(dataset, make_config, monkeypatch, defect):
    cfg_path = _setup_dataset_for_cli(dataset, make_config, faces=4)

    def fake_run_container(argv, *, name, log_path=None, evidence_path=None, runner=None):
        model_dir = next(Path(a[: -len(":/model:rw")]) for a in argv if a.endswith(":/model:rw"))
        control = name.endswith("control")
        d0 = np.full(4, 0.0505 if control and defect == "control_deeper_start" else 0.05)
        d1 = np.full(4, 0.051)
        if not control:
            d1 = d1 - 0.00025
        times = (0.0, 450.0) if defect == "both_stop_early" or (control and defect == "control_stops_early") else (0.0, 900.0)
        _write_mini_map_nc(model_dir / "dflowfm" / "output" / "DFM_map.nc", faces=4, depths_t0=d0, depths_t1=d1,
                           include_domain=False, times=times)
        return {"returncode": 0, "name": name}

    monkeypatch.setattr(st.sr_engine, "run_container", fake_run_container)
    assert st.main(["--config", str(cfg_path), "pulse"]) == 1
    res = json.loads((dataset / "sr" / "checks" / "pulse" / "result.json").read_text(encoding="utf-8"))
    assert res["ok"] is False and res["error"]
    expected = "same_initial_storage" if defect == "control_deeper_start" else "timestamps" if defect == "control_stops_early" else "planned"
    assert expected in res["error"]


def _write_polygon_map(path, polygons, node_order=None, face_xy_offset=17.0):
    """Map-like file: given polygons, shuffled node numbering, FM-style fill and face_x/y away from the centroids."""
    verts = [v for poly in polygons for v in poly]
    node_of = {}
    for v in verts:
        node_of.setdefault(tuple(v), len(node_of))
    nodes = np.array(list(node_of), dtype=float)
    perm = np.arange(len(nodes)) if node_order is None else np.asarray(node_order)
    nodes_out = np.empty_like(nodes)
    nodes_out[perm] = nodes
    width = max(len(p) for p in polygons)
    fn = np.full((len(polygons), width), -999, dtype=np.int32)
    for i, poly in enumerate(polygons):
        for j, v in enumerate(poly):
            fn[i, j] = perm[node_of[tuple(v)]] + 1
    cent = np.array([np.mean(p, axis=0) for p in polygons])
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("mesh2d_nNodes", len(nodes))
        ds.createDimension("mesh2d_nFaces", len(polygons))
        ds.createDimension("mesh2d_nMax_face_nodes", width)
        for name, vals, dim in (("mesh2d_node_x", nodes_out[:, 0], "mesh2d_nNodes"), ("mesh2d_node_y", nodes_out[:, 1], "mesh2d_nNodes"),
                                ("mesh2d_face_x", cent[:, 0] + face_xy_offset, "mesh2d_nFaces"), ("mesh2d_face_y", cent[:, 1] - face_xy_offset, "mesh2d_nFaces")):
            ds.createVariable(name, "f8", (dim,))[:] = vals
        var = ds.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=-999)
        var.start_index = 1
        var[:] = np.ma.masked_equal(fn, -999)
    return cent


def _triangles(n):
    """Strip of n right triangles with 30 m legs; their circumcentres sit on the hypotenuse, centroids inside."""
    tris = []
    for i in range(n):
        x0 = 930000.0 + 40.0 * i
        tris.append([(x0, 4225000.0), (x0 + 30.0, 4225000.0), (x0, 4225030.0)])
    return tris


def test_match_samples_finds_faces_by_containment_not_by_face_xy(tmp_path):
    polys = [*_triangles(5), [(930300.0, 4225000.0), (930310.0, 4225000.0), (930310.0, 4225010.0), (930300.0, 4225010.0)]]
    path = tmp_path / "map.nc"
    cent = _write_polygon_map(path, polys, node_order=np.random.default_rng(1).permutation(len({v for p in polys for v in p})))
    order = np.random.default_rng(2).permutation(len(polys))
    matched = st.match_samples_to_faces(path, cent[order])
    assert order[matched].tolist() == list(range(len(polys)))


@pytest.mark.parametrize("defect", ["sample_outside", "two_in_one_face", "missing_face_sample", "extra_sample"])
def test_match_samples_fails_when_meshes_differ(tmp_path, defect):
    polys = _triangles(4)
    path = tmp_path / "map.nc"
    cent = _write_polygon_map(path, polys)
    samples = cent.copy()
    if defect == "sample_outside":
        samples[2] += 200.0
    elif defect == "two_in_one_face":
        samples[3] = cent[1]
    elif defect == "missing_face_sample":
        samples = samples[:3]
    else:
        samples = np.vstack([samples, cent[0] + 1.0])
    with pytest.raises(sc.StageError, match="do not match"):
        st.match_samples_to_faces(path, samples)


def test_cli_pulse_accepts_map_face_xy_that_are_not_sample_positions(dataset, make_config, monkeypatch):
    cfg_path = _setup_dataset_for_cli(dataset, make_config, faces=4)

    def fake_run_container(argv, *, name, log_path=None, evidence_path=None, runner=None):
        model_dir = next(Path(a[: -len(":/model:rw")]) for a in argv if a.endswith(":/model:rw"))
        d1 = np.full(4, 0.051) - (0.00025 if name.endswith("active") else 0.0)
        _write_mini_map_nc(model_dir / "dflowfm" / "output" / "DFM_map.nc", faces=4, depths_t1=d1,
                           include_domain=False, face_xy_offset=2.5)
        return {"returncode": 0, "name": name}

    monkeypatch.setattr(st.sr_engine, "run_container", fake_run_container)
    assert st.main(["--config", str(cfg_path), "pulse"]) == 0
    res = json.loads((dataset / "sr" / "checks" / "pulse" / "result.json").read_text(encoding="utf-8"))
    assert res["ok"] is True and res["rel_error"] < 1e-9


def _mesh_pair(tmp_path, *, rotate=False, shuffle=False):
    """Published net and a map of the same polygons with renumbered nodes, optionally rotated/shuffled faces."""
    polys = [*_triangles(5), [(930300.0, 4225000.0), (930310.0, 4225000.0), (930310.0, 4225010.0), (930300.0, 4225010.0)]]
    net = tmp_path / "net.nc"
    _write_polygon_map(net, polys)
    mapped = [list(p) for p in polys]
    if rotate:
        mapped = [p[1:] + p[:1] for p in mapped]
    order = np.random.default_rng(5).permutation(len(polys)) if shuffle else np.arange(len(polys))
    mapped = [mapped[i] for i in order]
    mp = tmp_path / "map.nc"
    n_nodes = len({v for p in polys for v in p})
    _write_polygon_map(mp, mapped, node_order=np.random.default_rng(6).permutation(n_nodes))
    return net, mp, order, polys


@pytest.mark.parametrize("rotate,shuffle", [(False, False), (True, False), (False, True), (True, True)])
def test_map_faces_must_equal_published_mesh_faces(tmp_path, rotate, shuffle):
    net, mp, order, polys = _mesh_pair(tmp_path, rotate=rotate, shuffle=shuffle)
    to_net = st.match_map_faces_to_mesh(mp, net)
    assert to_net.tolist() == order.tolist()
    area = st.polygon_areas(st._face_polygons(net)[0], st._face_polygons(net)[1])
    assert area[:5].tolist() == [450.0] * 5 and area[5] == 100.0


def test_map_face_with_same_vertices_but_other_edges_is_rejected(tmp_path):
    # concave quadrilateral: 0-1-2-3 encloses 40 m2, 0-1-3-2 over the same four points encloses 20 m2
    v = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (2.0, 2.0)]
    net, mp = tmp_path / "net.nc", tmp_path / "map.nc"
    _write_polygon_map(net, [v])
    _write_polygon_map(mp, [[v[0], v[1], v[3], v[2]]])
    with pytest.raises(sc.StageError, match="published mesh"):
        st.match_map_faces_to_mesh(mp, net)
    _write_polygon_map(mp, [[v[2], v[1], v[0], v[3]]])  # reversed and rotated windings are the same polygon
    assert st.match_map_faces_to_mesh(mp, net).tolist() == [0]


@pytest.mark.parametrize("defect", ["shrunk", "one_vertex_moved", "face_dropped", "face_swapped_for_other"])
def test_map_faces_differing_from_published_mesh_are_rejected(tmp_path, defect):
    net, _, _, polys = _mesh_pair(tmp_path)
    mapped = [list(p) for p in polys]
    if defect == "shrunk":
        c = np.mean([v for p in mapped for v in p], axis=0)
        mapped = [[tuple(c + 0.9 * (np.array(v) - c)) for v in p] for p in mapped]
    elif defect == "one_vertex_moved":
        mapped[1][2] = (mapped[1][2][0], mapped[1][2][1] + 1.0)
    elif defect == "face_dropped":
        mapped = mapped[:-1]
    else:
        mapped[2] = [(x + 5.0, y) for x, y in mapped[2]]
    mp = tmp_path / "bad_map.nc"
    _write_polygon_map(mp, mapped)
    with pytest.raises(sc.StageError, match="published mesh"):
        st.match_map_faces_to_mesh(mp, net)


@pytest.mark.parametrize("published_vertices", [3, 4])
def test_map_face_vertex_count_mismatch_is_a_stage_error(tmp_path, published_vertices):
    tri = [(0.0, 0.0), (9.0, 0.0), (0.0, 9.0)]
    quad = [(0.0, 0.0), (9.0, 0.0), (9.0, 9.0), (0.0, 9.0)]
    net, mp = tmp_path / "net.nc", tmp_path / "map.nc"
    _write_polygon_map(net, [tri if published_vertices == 3 else quad])
    _write_polygon_map(mp, [quad if published_vertices == 3 else tri])
    with pytest.raises(sc.StageError, match="published mesh"):
        st.match_map_faces_to_mesh(mp, net)
