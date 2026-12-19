"""Template assembly, depth-only map configuration, verification and isolated pulse test.

    python -m tool.scripts.sr_template --config <yaml> pulse
    python -m tool.scripts.sr_template --config <yaml> build --mesh coarse|fine
    python -m tool.scripts.sr_template --config <yaml> verify --mesh coarse|fine
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import netCDF4
import numpy as np
from scipy.spatial import KDTree

from tool.scripts import landuse_fields as lf
from tool.scripts import sr_common as sc
from tool.scripts import sr_engine

VERSION = 1
MESHES = ("coarse", "fine")
MANIFEST = "manifest.json"
DEFAULT_DURATION_H = 3
DEFAULT_RAIN_MM_H = 50
DEFAULT_SLOTW1D = 0.01
PULSE_RAIN_MM = 1.0
PULSE_SECONDS = 900.0
PULSE_PREWET_M = 0.05
PULSE_TOL = 0.05
PULSE_GEOMETRY_TOL_M = 1e-3  # map face vertices must equal the published mesh to a millimetre
PULSE_DEPTH_TOL_M = 1e-6  # control and active start from the same stored depth to this absolute tolerance
PULSE_CLOCK_TOL_S = 1e-6
PULSE_REF_DATE = "2026-01-01 00:00:00"  # MDU refDate 20260101; map times are decoded against it
MIN_VALID_BED_M = -50.0
MIN_WET_DEPTH_M = 1e-6

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILDER_SCRIPT = REPO_ROOT / "tool" / "scripts" / "build_wob_submodel_model.py"
PARTITION_SCRIPT = REPO_ROOT / "tool" / "scripts" / "partition_wob_submodel.py"

# Non-depth Wrimap_* toggles from kernel unstruc_model.f90:2025-2094; thresholds and Writepart_domain stay intact.
DISABLED_MAP_KEYS = (
    "Wrimap_waterlevel_s0",
    "Wrimap_waterlevel_s1",
    "Wrimap_evaporation",
    "Wrimap_volume1",
    "Wrimap_waterdepth_hu",
    "Wrimap_ancillary_variables",
    "Wrimap_flow_analysis",
    "Wrimap_flowarea_au",
    "Wrimap_velocity_component_u1",
    "Wrimap_velocity_component_u0",
    "Wrimap_velocity_vector",
    "Wrimap_velocity_magnitude",
    "Wrimap_velocity_vectorq",
    "Wrimap_upward_velocity_component",
    "Wrimap_density_rho",
    "Wrimap_horizontal_viscosity_viu",
    "Wrimap_horizontal_diffusivity_diu",
    "Wrimap_flow_flux_q1",
    "Wrimap_flow_flux_q1_main",
    "Wrimap_fixed_weir_energy_loss",
    "Wrimap_spiral_flow",
    "Wrimap_numlimdt",
    "Wrimap_taucurrent",
    "Wrimap_z0",
    "Wrimap_salinity",
    "Wrimap_chezy",
    "Wrimap_chezy_on_flow_links",
    "Wrimap_input_roughness",
    "Wrimap_temperature",
    "Wrimap_constituents",
    "Wrimap_sediment",
    "Wrimap_turbulence",
    "Wrimap_trachytopes",
    "Wrimap_calibration",
    "Wrimap_rain",
    "Wrimap_interception",
    "Wrimap_wind",
    "Wrimap_windstress",
    "Wrimap_airdensity",
    "Wrimap_heat_fluxes",
    "Wrimap_tidal_potential",
    "Wrimap_sal_potential",
    "Wrimap_internal_tides_dissipation",
    "Wrimap_nudging",
    "Wrimap_pure1d_debug",
    "Wrimap_waves",
    "Wrimap_DTcell",
    "Wrimap_time_water_on_ground",
    "Wrimap_freeboard",
    "Wrimap_waterdepth_on_ground",
    "Wrimap_volume_on_ground",
    "Wrimap_total_net_inflow_1d2d",
    "Wrimap_total_net_inflow_lateral",
    "Wrimap_water_level_gradient",
    "Wrimap_bnd",
    "Wrimap_Qin",
    "Wrimap_every_dt",
    "Wrimap_NearField",
    "wrimap_wqbot3d",
)

_DISABLED_AUX_OUTPUT_KEYS = ("Wrixyz_numlimdt", "Writek_CdWind", "Wrirst_bnd")
_ABS_WIN_PATH = re.compile(r"(?:^|[\s=;])[A-Za-z]:[\\/]")
_ABS_POSIX_PATH = re.compile(r"(?:^|[\s=;])/[A-Za-z0-9_.-]+/")


# ---- MDU configuration and validation ------------------------------------


def _expected_mdu_settings(dt_s=900):
    dt_str = str(int(dt_s))
    settings = [
        ("time", "AutoTimestep", "1"),
        ("time", "dtInit", "1"),
        ("time", "dtUser", dt_str),
        ("time", "dtMax", dt_str),
        ("time", "TUnit", "S"),
        ("numerics", "CFLMax", "0.7"),
        ("output", "MapFormat", "4"),
        ("output", "MapInterval", dt_str),
        ("output", "HisInterval", "0"),
        ("output", "RstInterval", "0"),
        ("output", "ClassMapInterval", "0"),
        ("output", "Wrimap_waterdepth", "1"),
        ("output", "Writepart_domain", "1"),
    ]
    for key in (*DISABLED_MAP_KEYS, *_DISABLED_AUX_OUTPUT_KEYS):
        settings.append(("output", key, "0"))
    return settings


def configure_depth_output(mdu, *, dt_s=900):
    """Configure an MDU for depth-only UGRID map output, preserving rain physics and numeric thresholds."""
    mdu = Path(mdu)
    if not mdu.is_file():
        raise sc.StageError(f"missing MDU: {mdu}")
    text = lf._read_text(mdu)
    for section, key, value in _expected_mdu_settings(dt_s):
        text = lf._set_key(text, section, key, value)
    lf._publish(mdu, text.encode("utf-8"))


def _ini_entries(lines):
    cur = None
    for index, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith(("#", ";")):
            continue
        if s.startswith("[") and "]" in s:
            cur = s[1 : s.index("]")].strip().lower()
        elif "=" in s and cur is not None:
            k, v = s.split("=", 1)
            yield index, cur, k.strip().lower(), v.split("#", 1)[0].strip()


def _parse_ini_sections(path):
    sections = {}
    for _, section, key, value in _ini_entries(lf._read_text(path).splitlines()):
        sections.setdefault(section, []).append((key, value))
    return sections


def normalize_rank_mdus(template_dir, *, ranks):
    """Drop repeated assignments from staged rank MDUs and report their original line numbers."""
    template_dir = Path(template_dir)
    removed = {}
    for rank in range(int(ranks)):
        mdu = template_dir / "dflowfm" / f"DFM_{rank:04d}.mdu"
        if not mdu.is_file():
            continue
        lines = lf._read_text(mdu).splitlines(keepends=True)
        seen = set()
        duplicates = []
        for index, section, key, value in _ini_entries(lines):
            entry = (section, key, value)
            if entry in seen:
                duplicates.append({"line": index + 1, "section": section, "key": key, "value": value})
                lines[index] = ""
            seen.add(entry)
        if duplicates:
            mdu.write_bytes("".join(lines).encode("utf-8"))
            removed[mdu.relative_to(template_dir).as_posix()] = duplicates
    return removed


def _parse_ini_blocks(path):
    blocks = []
    cur_name, cur_items = None, None
    for line in lf._read_text(path).splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and "]" in s:
            cur_name = s[1 : s.index("]")].strip().lower()
            cur_items = {}
            blocks.append((cur_name, cur_items))
        elif "=" in s and cur_items is not None:
            k, v = s.split("=", 1)
            cur_items[k.strip().lower()] = v.split("#", 1)[0].strip()
    return blocks


def _numeric_equal(raw, target, tol=1e-9):
    try:
        return abs(float(raw) - float(target)) <= tol
    except (TypeError, ValueError):
        return False


def verify_mdu_output_config(mdu, *, dt_s=900, require_fields_keys=True):
    """Verify MDU output switches, time controls, single key copies, rain physics and grw/physics keys."""
    mdu = Path(mdu)
    errors = []
    if not mdu.is_file():
        return {"ok": False, "errors": [f"missing MDU: {mdu}"]}
    sections = _parse_ini_sections(mdu)
    for sec, pairs in sections.items():
        seen = {}
        for k, _ in pairs:
            seen[k] = seen.get(k, 0) + 1
        dups = sorted(k for k, count in seen.items() if count > 1)
        if dups:
            errors.append(f"{mdu.name}: duplicate key(s) in [{sec}]: {dups}")

    by_sec = {sec: dict(pairs) for sec, pairs in sections.items()}
    for sec, key, expected in _expected_mdu_settings(dt_s):
        actual = by_sec.get(sec, {}).get(key.lower())
        if actual is None:
            errors.append(f"{mdu.name}: missing [{sec}] {key}")
        elif key.lower() in ("dtinit", "dtuser", "dtmax", "cflmax", "mapinterval", "hisinterval", "rstinterval", "classmapinterval"):
            first_tok = actual.split()[0] if actual.split() else ""
            if not _numeric_equal(first_tok, expected):
                errors.append(f"{mdu.name}: [{sec}] {key}={actual!r}, expected {expected!r}")
        elif actual.upper() != expected.upper():
            errors.append(f"{mdu.name}: [{sec}] {key}={actual!r}, expected {expected!r}")

    rain = by_sec.get("external forcing", {}).get("rainfall")
    if rain != "1":
        errors.append(f"{mdu.name}: [external forcing] rainfall={rain!r}, expected '1'")

    if require_fields_keys:
        for sec, key, expected in (
            ("physics", "uniffricttype", "1"),
            ("grw", "groundwater", "0"),
            ("grw", "infiltrationmodel", "2"),
            ("grw", "unifinfiltrationcapacity", "0"),
        ):
            actual = by_sec.get(sec, {}).get(key)
            if actual is None or not _numeric_equal(actual, expected):
                errors.append(f"{mdu.name}: [{sec}] {key}={actual!r}, expected {expected!r}")

    return {"ok": not errors, "errors": errors}


def validate_map_variables(nc_path, *, require_domain=True):
    """Validate that a D-Flow FM map NetCDF has UGRID topology, time, depth and no extra 2D time series."""
    nc_path = Path(nc_path)
    errors = []
    unexpected = []
    variables = []
    if not nc_path.is_file():
        return {"ok": False, "errors": [f"missing map file: {nc_path}"], "unexpected_2d_vars": [], "variables": []}
    with netCDF4.Dataset(nc_path) as ds:
        variables = sorted(ds.variables)
        for req in ("time", "mesh2d_node_x", "mesh2d_node_y", "mesh2d_face_nodes", "mesh2d_face_x", "mesh2d_face_y"):
            if req not in ds.variables:
                errors.append(f"{nc_path.name}: missing UGRID variable {req}")
        if require_domain and "mesh2d_flowelem_domain" not in ds.variables:
            errors.append(f"{nc_path.name}: missing domain ownership variable mesh2d_flowelem_domain")
        if "mesh2d_waterdepth" not in ds.variables:
            errors.append(f"{nc_path.name}: missing mesh2d_waterdepth")
        else:
            dims = ds.variables["mesh2d_waterdepth"].dimensions
            if "time" not in dims or "mesh2d_nFaces" not in dims:
                errors.append(f"{nc_path.name}: mesh2d_waterdepth dims {dims} must include time and mesh2d_nFaces")
        for name, var in ds.variables.items():
            dims = set(var.dimensions)
            if "time" in dims and any(d.startswith("mesh2d_") for d in dims) and name != "mesh2d_waterdepth":
                unexpected.append(name)
        if unexpected:
            errors.append(f"{nc_path.name}: unexpected 2D time-series variables: {sorted(unexpected)}")
    return {"ok": not errors, "errors": errors, "unexpected_2d_vars": sorted(unexpected), "variables": variables}


# ---- Isolated pulse water-balance check ----------------------------------


def _as_1d(value, name, n=None):
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        if n is None:
            raise ValueError(f"{name} cannot be scalar when length is unknown")
        arr = np.full(n, float(arr), dtype=float)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if n is not None and len(arr) != n:
        raise ValueError(f"{name} length {len(arr)} != {n}")
    if len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be non-empty and finite")
    return arr


def pulse_check(
    area_m2, capacity_mm_h, depth_start, depth_end, rain_mm, seconds, *,
    depth_end_control=None, depth_start_control=None, tol=PULSE_TOL, depth_tol_m=PULSE_DEPTH_TOL_M,
):
    """Compare measured infiltration volume against capacity_mm_h * (seconds/3600) / 1000 over active faces.

    With depth_start_control the control run must start from the same depths as the active run on the
    infiltrating faces, otherwise the paired volume difference compares different storage.
    """
    seconds = float(seconds)
    rain_mm = float(rain_mm)
    tol = float(tol)
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"seconds must be finite and > 0 (got {seconds!r})")
    if not (math.isfinite(rain_mm) and rain_mm >= 0):
        raise ValueError(f"rain_mm must be finite and >= 0 (got {rain_mm!r})")
    if not (math.isfinite(tol) and tol > 0):
        raise ValueError(f"tol must be finite and > 0 (got {tol!r})")

    area = _as_1d(area_m2, "area_m2")
    n = len(area)
    cap = _as_1d(capacity_mm_h, "capacity_mm_h", n)
    d0 = _as_1d(depth_start, "depth_start", n)
    d_act = _as_1d(depth_end, "depth_end", n)
    if (area <= 0).any():
        raise ValueError("area_m2 must be strictly positive")
    if (cap < 0).any() or (d0 < 0).any() or (d_act < 0).any():
        raise ValueError("capacity_mm_h and depths must be non-negative")

    if depth_start_control is None:
        d0_ctrl = d0
    else:
        d0_ctrl = _as_1d(depth_start_control, "depth_start_control", n)
        if (d0_ctrl < 0).any():
            raise ValueError("depth_start_control must be non-negative")

    rain_m = rain_mm / 1000.0
    if depth_end_control is None:
        d_ctrl = d0 + rain_m
    else:
        d_ctrl = _as_1d(depth_end_control, "depth_end_control", n)
        if (d_ctrl < 0).any():
            raise ValueError("depth_end_control must be non-negative")

    hours = seconds / 3600.0
    expected_loss_m = cap * hours / 1000.0
    expected_m3 = float(np.sum(area * expected_loss_m))
    measured_m3 = float(np.sum(area * (d_ctrl - d_act)))

    expected_rain_m3 = float(np.sum(area) * rain_m)
    control_gain_m3 = float(np.sum(area * (d_ctrl - d0_ctrl)))
    if expected_rain_m3 > 0:
        rain_rel_error = abs(control_gain_m3 - expected_rain_m3) / expected_rain_m3
        rain_confirmed = bool(rain_rel_error <= tol)
    else:
        rain_rel_error = 0.0 if abs(control_gain_m3) <= 1e-9 else float("inf")
        rain_confirmed = bool(abs(control_gain_m3) <= 1e-9)

    positive_expected_loss = bool(expected_m3 > 0.0)
    inf_mask = cap > 0
    compared = inf_mask if np.any(inf_mask) else np.ones(n, dtype=bool)
    initial_storage_diff_m = float(np.max(np.abs(d0_ctrl[compared] - d0[compared])))
    if np.any(inf_mask):
        available_m = d0[inf_mask] + rain_m
        no_water_limitation = bool(
            np.all(available_m > expected_loss_m[inf_mask]) and np.all(d_act[inf_mask] > MIN_WET_DEPTH_M)
        )
        min_active_depth = float(np.min(d_act[inf_mask]))
    else:
        no_water_limitation = False
        min_active_depth = float(np.min(d_act))

    if positive_expected_loss:
        ratio = measured_m3 / expected_m3
        rel_error = abs(measured_m3 - expected_m3) / expected_m3
        within_tolerance = bool(rel_error <= tol)
    else:
        ratio = None
        rel_error = None
        within_tolerance = False

    gates = {
        "same_initial_storage": bool(initial_storage_diff_m <= depth_tol_m),
        "positive_expected_loss": positive_expected_loss,
        "no_water_limitation": no_water_limitation,
        "rain_confirmed": rain_confirmed,
        "within_tolerance": within_tolerance,
    }
    return {
        "ok": all(gates.values()),
        "failed_gates": [k for k, v in gates.items() if not v],
        "faces": n,
        "active_infiltrating_faces": int(np.sum(inf_mask)),
        "seconds": seconds,
        "rain_mm": rain_mm,
        "expected_rain_m3": expected_rain_m3,
        "control_gain_m3": control_gain_m3,
        "initial_storage_diff_m": initial_storage_diff_m,
        "rain_rel_error": rain_rel_error,
        "expected_m3": expected_m3,
        "measured_m3": measured_m3,
        "ratio": ratio,
        "rel_error": rel_error,
        "tolerance": tol,
        "min_active_depth_end_m": min_active_depth,
        "gates": gates,
    }


def _copy_flat_2d_net(src_net, dst_net):
    """Copy a 2D mesh netCDF with flat bed (z=0) and no 1D components for the isolated pulse test."""
    dst_net = Path(dst_net)
    dst_net.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(src_net) as src, netCDF4.Dataset(dst_net, "w") as dst:
        for attr in src.ncattrs():
            dst.setncattr(attr, src.getncattr(attr))
        for dname, dim in src.dimensions.items():
            if dname.startswith("mesh1d") or "1d2d" in dname.lower():
                continue
            dst.createDimension(dname, None if dim.isunlimited() else len(dim))
        for vname, var in src.variables.items():
            if vname.startswith("mesh1d") or "1d2d" in vname.lower():
                continue
            if any(d not in dst.dimensions for d in var.dimensions):
                continue
            fill = getattr(var, "_FillValue", None)
            out = dst.createVariable(vname, var.datatype, var.dimensions, fill_value=fill)
            for attr in var.ncattrs():
                if attr != "_FillValue":
                    out.setncattr(attr, var.getncattr(attr))
            if vname in ("mesh2d_face_z", "mesh2d_node_z"):
                out[:] = np.zeros(var.shape, dtype=var.datatype)
            else:
                out[:] = var[:]
        if "mesh2d_face_z" not in dst.variables and "mesh2d_nFaces" in dst.dimensions:
            fz = dst.createVariable("mesh2d_face_z", "f8", ("mesh2d_nFaces",))
            fz[:] = np.zeros(len(dst.dimensions["mesh2d_nFaces"]), dtype=float)


def _write_pulse_case(case_dir, net_src, manning_src, infilt_src, *, active, rain_mm, seconds, prewet_m):
    case_dir = Path(case_dir)
    if case_dir.exists():
        shutil.rmtree(case_dir)
    fm = case_dir / "dflowfm"
    fm.mkdir(parents=True)

    _copy_flat_2d_net(net_src, fm / "DFM_net.nc")
    shutil.copy2(manning_src, fm / "manning.xyz")
    if active:
        shutil.copy2(infilt_src, fm / "infiltration.xyz")
    else:
        xy = lf._sample_xy(infilt_src)
        lf._xyz(fm / "infiltration.xyz", xy, np.zeros(len(xy), dtype=float))

    rain_mm_day = (rain_mm / (seconds / 3600.0)) * lf.MM_H_TO_MM_DAY
    (fm / "rainfall.bc").write_text(
        "[General]\nfileVersion = 1.01\nfileType = boundConds\n\n"
        "[Forcing]\nname = global\nfunction = timeseries\ntimeInterpolation = block-To\n"
        f"quantity = time\nunit = seconds since {PULSE_REF_DATE}\n"
        "quantity = rainfall\nunit = mm day-1\n"
        f"0.0 {rain_mm_day:.10g}\n"
        f"{seconds:.10g} {rain_mm_day:.10g}\n",
        encoding="utf-8",
        newline="\n",
    )
    (fm / "bnd.ext").write_text(
        "[General]\nfileVersion = 2.01\nfileType = extForce\n\n"
        "[Meteo]\nquantity = rainfall\nforcingFile = rainfall.bc\nforcingFileType = bcAscii\noperand = O\n",
        encoding="utf-8",
        newline="\n",
    )
    (fm / "fieldFile.ini").write_text(
        "[General]\nfileVersion = 2.00\nfileType = iniField\n",
        encoding="utf-8",
        newline="\n",
    )
    (fm / "DFM.mdu").write_text(
        "[General]\nfileVersion = 1.09\nfileType = modelDef\nprogram = D-Flow FM\n\n"
        "[Geometry]\nnetFile = DFM_net.nc\niniFieldFile = fieldFile.ini\n"
        f"waterLevIni = {prewet_m:.6g}\nbedLevUni = 0.0\nbedLevType = 1\nconveyance2D = -1\nrenumberFlowNodes = 0\n\n"
        "[Numerics]\nCFLMax = 0.7\nicgSolver = 4\nepsHu = 0.0001\n\n"
        "[Physics]\nunifFrictType = 1\nunifFrictCoef = 0.05\n\n"
        "[Grw]\nGroundWater = 0\nInfiltrationModel = 2\nUnifInfiltrationCapacity = 0\n\n"
        "[Time]\nrefDate = 20260101\ntUnit = S\nautoTimestep = 1\ndtInit = 1\n"
        f"dtUser = {int(seconds)}\ndtMax = {int(seconds)}\ntStart = 0\ntStop = {int(seconds)}\n\n"
        "[External Forcing]\nextForceFileNew = bnd.ext\nevaporation = 0\nrainfall = 1\n\n"
        "[Output]\noutputDir = output\nmapFormat = 4\nncFormat = 4\nncNoUnlimited = 1\nncMapDataPrecision = double\n"
        f"mapInterval = {int(seconds)} 0 {int(seconds)}\nhisInterval = 0\nrstInterval = 0\n"
        "classMapInterval = 0\nstatsInterval = 1.0\nwritepart_domain = 0\n",
        encoding="utf-8",
        newline="\n",
    )
    lf.attach_fields(fm, fm)
    configure_depth_output(fm / "DFM.mdu", dt_s=int(seconds))
    (case_dir / "dimr_config.xml").write_text(
        '<?xml version="1.0" ?>\n'
        '<dimrConfig xmlns="http://schemas.deltares.nl/dimr" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://schemas.deltares.nl/dimr http://content.oss.deltares.nl/schemas/dimr-1.3.xsd">\n'
        "  <documentation>\n"
        "    <fileVersion>1.3</fileVersion>\n"
        "    <createdBy>sr_template</createdBy>\n"
        "  </documentation>\n"
        '  <control><start name="DFM"/></control>\n'
        '  <component name="DFM">\n'
        "    <library>dflowfm</library>\n"
        "    <workingDir>dflowfm</workingDir>\n"
        "    <inputFile>DFM.mdu</inputFile>\n"
        "  </component>\n"
        "</dimrConfig>\n",
        encoding="utf-8",
        newline="\n",
    )
    return case_dir


def _time_seconds(var, map_path):
    """Decode a map time variable to seconds after the pulse reference date, applying its units and reference."""
    units = getattr(var, "units", None)
    calendar = getattr(var, "calendar", "standard")
    epoch = "seconds since 1970-01-01 00:00:00"
    try:
        dates = netCDF4.num2date(np.asarray(var[:], dtype=float), units, calendar)
        absolute = np.asarray(netCDF4.date2num(dates, epoch, calendar), dtype=float)
        ref = float(netCDF4.date2num(netCDF4.num2date(0, f"seconds since {PULSE_REF_DATE}", calendar), epoch, calendar))
    except (TypeError, ValueError, AttributeError) as exc:
        raise sc.StageError(f"{map_path}: cannot decode time units {units!r}: {exc}") from exc
    return absolute - ref


def check_pulse_clocks(times_control, times_active, seconds, tol=PULSE_CLOCK_TOL_S):
    """Return reasons the two maps do not hold the same timestamps ending at the planned stop time."""
    tc = np.asarray(times_control, dtype=float)
    ta = np.asarray(times_active, dtype=float)
    if tc.shape != ta.shape or not np.allclose(tc, ta, rtol=0, atol=tol):
        return [f"control and active maps hold different timestamps (control {tc.tolist()}, active {ta.tolist()})"]
    if len(ta) < 2:
        return [f"maps hold {len(ta)} timestamp(s), need the initial state and the end state"]
    errors = []
    if abs(ta[0]) > tol:
        errors.append(f"maps start at {ta[0]:g} s, expected 0 s")
    if abs(ta[-1] - float(seconds)) > tol:
        errors.append(f"maps end at {ta[-1]:g} s, expected the planned {float(seconds):g} s")
    return errors


def _face_polygons(map_path):
    """Return ((faces, max_nodes, 2) vertices, (faces, max_nodes) valid mask); short faces repeat their first vertex."""
    with netCDF4.Dataset(map_path) as ds:
        try:
            nx, ny = (np.asarray(ds[v][:], dtype=float) for v in ("mesh2d_node_x", "mesh2d_node_y"))
            var = ds["mesh2d_face_nodes"]
            start = int(getattr(var, "start_index", 0))
            idx = np.ma.filled(np.ma.asarray(var[:]).astype("int64"), -1)
        except IndexError as exc:
            raise sc.StageError(f"{map_path} lacks mesh2d_node_x/y or mesh2d_face_nodes") from exc
    idx = np.where(idx >= 0, idx - start, -1)
    if idx.ndim != 2 or (idx >= len(nx)).any() or (idx[:, 0] < 0).any():
        raise sc.StageError(f"{map_path}: mesh2d_face_nodes does not match the nodes")
    valid = idx >= 0
    idx = np.where(valid, idx, idx[:, :1])
    return np.stack([nx[idx], ny[idx]], axis=-1), valid


def _inside(poly, pts):
    """Even-odd test of pts (n,2) against poly (n,m,2); the repeated closing vertices add no crossings."""
    x, y = poly[..., 0], poly[..., 1]
    x2, y2 = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    px, py = pts[:, :1], pts[:, 1:]
    straddle = (y > py) != (y2 > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross_x = x + (py - y) * (x2 - x) / (y2 - y)
    return (np.sum(straddle & (px < cross_x), axis=1) % 2) == 1


def match_samples_to_faces(map_path, sample_xy, *, neighbours=16):
    """Index of the sample lying inside each map face polygon.

    D-Flow FM writes mesh2d_face_x/y at flow-node positions (circumcentres for triangles), which are not where
    the field samples sit, so samples are placed by containment in the face polygons. The match must be one to
    one, otherwise the sample file and the map describe different meshes.
    """
    sample_xy = np.asarray(sample_xy, dtype=float)
    poly, _ = _face_polygons(map_path)
    n_faces, n_samples = len(poly), len(sample_xy)
    if n_faces != n_samples:
        raise sc.StageError(f"{map_path}: {n_faces} faces and {n_samples} samples do not match")
    near = KDTree(poly.mean(axis=1)).query(sample_xy, k=min(neighbours, n_faces))[1].reshape(n_samples, -1)
    candidates = np.column_stack([np.arange(n_samples), near])  # same-position face first, then spatial neighbours
    face_of = np.full(n_samples, -1, dtype=np.int64)
    for col in range(candidates.shape[1]):
        todo = np.flatnonzero(face_of < 0)
        if not len(todo):
            break
        cand = candidates[todo, col]
        hit = _inside(poly[cand], sample_xy[todo])
        face_of[todo[hit]] = cand[hit]
    outside = int(np.sum(face_of < 0))
    taken = np.bincount(face_of[face_of >= 0], minlength=n_faces)
    not_one = int(np.sum(taken != 1))
    if outside or not_one:
        raise sc.StageError(
            f"{map_path}: samples and faces do not match ({outside} sample(s) inside no face, "
            f"{not_one} face(s) holding no sample or several)"
        )
    sample_of = np.empty(n_faces, dtype=np.int64)
    sample_of[face_of] = np.arange(n_samples)
    return sample_of


def polygon_areas(poly, valid):
    """Shoelace area (m2) of each polygon from _face_polygons."""
    x, y = poly[..., 0], poly[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1))


def _vertex_mean(poly, valid):
    w = valid[..., None]
    return (poly * w).sum(axis=1) / valid.sum(axis=1)[:, None]


def _pad_width(poly, valid, width):
    extra = width - poly.shape[1]
    if extra <= 0:
        return poly, valid
    return (np.concatenate([poly, np.repeat(poly[:, :1], extra, axis=1)], axis=1),
            np.concatenate([valid, np.zeros((len(valid), extra), dtype=bool)], axis=1))


def _faces_differ(poly_a, valid_a, poly_b, valid_b, tol, chunk=50_000):
    """Count faces whose vertex cycles differ by more than tol; start vertex and winding direction are irrelevant."""
    if not (np.all(valid_a[:, 1:] <= valid_a[:, :-1]) and np.all(valid_b[:, 1:] <= valid_b[:, :-1])):
        raise sc.StageError("face_nodes hold fill values before real nodes")
    width = max(poly_a.shape[1], poly_b.shape[1])
    poly_a, valid_a = _pad_width(poly_a, valid_a, width)
    poly_b, valid_b = _pad_width(poly_b, valid_b, width)
    bad = 0
    for lo in range(0, len(poly_a), chunk):
        a, va = poly_a[lo : lo + chunk], valid_a[lo : lo + chunk]
        b, vb = poly_b[lo : lo + chunk], valid_b[lo : lo + chunk]
        k = va.sum(axis=1)
        same = k == vb.sum(axis=1)
        pos = np.arange(a.shape[1])[None, :]
        match = np.zeros(len(a), dtype=bool)
        for step in (1, -1):
            for shift in range(b.shape[1]):
                j = (shift + step * pos) % k[:, None]
                dist = np.linalg.norm(a - np.take_along_axis(b, j[..., None], axis=1), axis=-1)
                match |= (shift < k) & np.all(np.where(va, dist <= tol, True), axis=1)
        bad += int(np.sum(~(same & match)))
    return bad


def match_map_faces_to_mesh(map_path, net_path, *, tol=PULSE_GEOMETRY_TOL_M):
    """Index of the published-mesh face for each map face, requiring identical face polygons.

    Map nodes are renumbered by the engine, so faces are compared by their vertex coordinates. A map whose faces
    differ in count, position or shape from the published mesh the samples were written for is rejected.
    """
    poly_m, valid_m = _face_polygons(map_path)
    poly_n, valid_n = _face_polygons(net_path)
    if len(poly_m) != len(poly_n):
        raise sc.StageError(f"{map_path}: {len(poly_m)} faces differ from the {len(poly_n)} of the published mesh {net_path}")
    to_net = KDTree(_vertex_mean(poly_n, valid_n)).query(_vertex_mean(poly_m, valid_m))[1]
    if not np.all(np.bincount(to_net, minlength=len(poly_n)) == 1):
        raise sc.StageError(f"{map_path}: faces do not map one to one onto the published mesh {net_path}")
    bad = _faces_differ(poly_m, valid_m, poly_n[to_net], valid_n[to_net], tol)
    if bad:
        raise sc.StageError(f"{map_path}: {bad} face polygon(s) differ from the published mesh {net_path} by more than {tol:g} m")
    return to_net


def _read_pulse_map(map_path, net_path, infilt_xyz):
    """Read a pulse map in published-mesh face order, with areas and capacities from the verified mesh."""
    to_net = match_map_faces_to_mesh(map_path, net_path)
    with netCDF4.Dataset(map_path) as ds:
        times = _time_seconds(ds["time"], map_path)
        wd = np.ma.filled(np.ma.asarray(ds["mesh2d_waterdepth"][:]), np.nan).astype(float)
    if wd.ndim != 2 or wd.shape[0] != len(times):
        raise sc.StageError(f"{map_path}: mesh2d_waterdepth shape {wd.shape} does not match {len(times)} time steps")
    in_net_order = np.empty_like(wd)
    in_net_order[:, to_net] = wd
    poly, valid = _face_polygons(net_path)
    sample = np.loadtxt(infilt_xyz, ndmin=2)
    cap_mm_h = sample[match_samples_to_faces(net_path, sample[:, :2]), 2] / lf.MM_H_TO_MM_DAY
    return {
        "area": polygon_areas(poly, valid), "cap_mm_h": cap_mm_h, "times": times,
        "first": in_net_order[0], "last": in_net_order[-1],
    }


def run_pulse(cfg, *, rain_mm=PULSE_RAIN_MM, seconds=PULSE_SECONDS, prewet_m=PULSE_PREWET_M, tol=PULSE_TOL):
    """Run the isolated coarse 2D pulse diagnostic (control + active) and write R/checks/pulse/result.json."""
    sr_root = cfg["sr_root"]
    net_src = sc.safe_join(sr_root, "mesh/coarse/mesh2d_net.nc")
    fields_dir = sc.safe_join(sr_root, "fields/coarse")
    manning_src = fields_dir / "manning.xyz"
    infilt_src = fields_dir / "infiltration.xyz"
    for p in (net_src, manning_src, infilt_src):
        if not p.is_file():
            raise sc.StageError(f"missing Stage 4 pulse prerequisite: {p}")

    pulse_root = sc.safe_join(sr_root, "checks/pulse")
    pulse_root.mkdir(parents=True, exist_ok=True)
    with sc.stage_lock(pulse_root / ".pulse.lock"):
        ctrl_dir = _write_pulse_case(
            pulse_root / "control", net_src, manning_src, infilt_src, active=False, rain_mm=rain_mm, seconds=seconds, prewet_m=prewet_m
        )
        act_dir = _write_pulse_case(
            pulse_root / "active", net_src, manning_src, infilt_src, active=True, rain_mm=rain_mm, seconds=seconds, prewet_m=prewet_m
        )
        runs = {}
        for label, cdir in (("control", ctrl_dir), ("active", act_dir)):
            cname = f"sr-pulse-{label}"
            argv = sr_engine.docker_argv(cfg, cdir, "run", cname, cpus=None, dimr_xml="dimr_config.xml", ranks=1)
            ev = sr_engine.run_container(
                argv,
                name=cname,
                log_path=cdir / "pulse.log",
                evidence_path=cdir / "container.json",
            )
            runs[label] = {"returncode": ev["returncode"], "name": cname}
            if ev["returncode"] != 0:
                result = {"ok": False, "error": f"{label} container exited with {ev['returncode']}", "runs": runs}
                sc.atomic_json(pulse_root / "result.json", result)
                return result

        ctrl_map = ctrl_dir / "dflowfm" / "output" / "DFM_map.nc"
        act_map = act_dir / "dflowfm" / "output" / "DFM_map.nc"
        for label, mp in (("control", ctrl_map), ("active", act_map)):
            if not mp.is_file():
                result = {"ok": False, "error": f"{label} run produced no map output: {mp}", "runs": runs}
                sc.atomic_json(pulse_root / "result.json", result)
                return result
        ctrl_vars = validate_map_variables(ctrl_map, require_domain=False)
        act_vars = validate_map_variables(act_map, require_domain=False)
        ctrl = _read_pulse_map(ctrl_map, net_src, act_dir / "dflowfm" / "infiltration.xyz")
        act = _read_pulse_map(act_map, net_src, act_dir / "dflowfm" / "infiltration.xyz")

        clock_errors = check_pulse_clocks(ctrl["times"], act["times"], seconds)
        if clock_errors:
            result = {"ok": False, "error": "; ".join(clock_errors), "runs": runs}
            sc.atomic_json(pulse_root / "result.json", result)
            return result

        summary = pulse_check(
            act["area"], act["cap_mm_h"], act["first"], act["last"], rain_mm, seconds,
            depth_end_control=ctrl["last"], depth_start_control=ctrl["first"], tol=tol,
        )
        summary["runs"] = runs
        summary["map_validation"] = {"control": ctrl_vars["ok"], "active": act_vars["ok"]}
        if not (ctrl_vars["ok"] and act_vars["ok"]):
            summary["ok"] = False
            summary["map_errors"] = ctrl_vars["errors"] + act_vars["errors"]
        if not summary["ok"]:
            reasons = [f"failed gate(s): {summary['failed_gates']}"] if summary["failed_gates"] else []
            summary["error"] = "; ".join(reasons + summary.get("map_errors", []))
        sc.atomic_json(pulse_root / "result.json", summary)
        return summary


# ---- Template verification and manifest ----------------------------------


def _has_abs_path(text):
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if "=" not in s:
            continue
        val = s.split("=", 1)[1].strip()
        if _ABS_WIN_PATH.search(val) or _ABS_POSIX_PATH.search(val):
            return val
    return None


def _check_symlinks(root):
    links = []
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in (*dirs, *files):
            p = Path(base, name)
            if p.is_symlink():
                links.append(p.relative_to(root).as_posix())
    return sorted(links)


def _check_storage_nodes(node_ini):
    errors = []
    if not node_ini.is_file():
        return [f"missing storage node file: {node_ini}"]
    blocks = _parse_ini_blocks(node_ini)
    nodes = [items for name, items in blocks if name == "storagenode"]
    if not nodes:
        return [f"{node_ini.name}: no [StorageNode] entries"]
    for n in nodes:
        nid = n.get("id", "?")
        use_table = n.get("usetable", "false").lower() == "true"
        if use_table:
            raw = n.get("levels", "").split()
            try:
                lvls = [float(v) for v in raw]
            except ValueError:
                errors.append(f"{node_ini.name}: storage node {nid} has non-numeric levels")
                continue
            if not lvls or min(lvls) <= 0.0:
                errors.append(f"{node_ini.name}: pond {nid} has invalid levels {lvls}")
        else:
            try:
                bed = float(n["bedlevel"])
                street = float(n["streetlevel"])
            except (KeyError, ValueError):
                errors.append(f"{node_ini.name}: storage node {nid} missing bedLevel/streetLevel")
                continue
            if bed < MIN_VALID_BED_M or street < MIN_VALID_BED_M or bed >= street:
                errors.append(f"{node_ini.name}: storage node {nid} invalid bedLevel={bed}, streetLevel={street}")
    return errors


def _check_dry_init(fm_dir):
    errors = []
    mdu = fm_dir / "DFM.mdu"
    mdu_sec = {s: dict(p) for s, p in _parse_ini_sections(mdu).items()}
    wl = mdu_sec.get("geometry", {}).get("waterlevini")
    if wl is None or not _numeric_equal(wl, 0.0):
        errors.append(f"DFM.mdu: [geometry] waterLevIni={wl!r}, expected 0.0")

    ff = fm_dir / "fieldFile.ini"
    if not ff.is_file():
        errors.append(f"missing {ff.name}")
    else:
        inits = [items for name, items in _parse_ini_blocks(ff) if name == "initial"]
        wd_2d = [b for b in inits if b.get("quantity", "").lower() == "waterdepth" and b.get("locationtype", "").lower() == "2d"]
        if not wd_2d:
            errors.append("fieldFile.ini: missing 2D waterdepth [Initial] block")
        for b in wd_2d:
            if not _numeric_equal(b.get("value"), 0.0):
                errors.append(f"fieldFile.ini: non-dry 2D initial waterdepth value={b.get('value')!r}")

    ini1d = fm_dir / "initialwaterdepth.ini"
    if not ini1d.is_file():
        errors.append(f"missing {ini1d.name}")
    else:
        for name, items in _parse_ini_blocks(ini1d):
            if name == "global" and not _numeric_equal(items.get("value"), 0.0):
                errors.append(f"initialwaterdepth.ini: non-dry global value={items.get('value')!r}")
            if name == "branch":
                vals = items.get("values", "").split()
                if not vals or not all(_numeric_equal(v, 0.0) for v in vals):
                    errors.append(f"initialwaterdepth.ini: non-dry branch {items.get('branchid')} values={items.get('values')!r}")
    return errors


def verify_pre_partition(model_dir, *, dt_s=900, check_fields=True, check_output_config=True):
    """Verify beds, 1D inverts, storage, boundaries, 1D-2D links, paths, dry init and attached fields."""
    model_dir = Path(model_dir)
    fm_dir = model_dir / "dflowfm"
    errors = []

    for req in (
        model_dir / "dimr_config.xml",
        fm_dir / "DFM.mdu",
        fm_dir / "DFM_net.nc",
        fm_dir / "fieldFile.ini",
        fm_dir / "bnd.ext",
        fm_dir / "crsloc.ini",
        fm_dir / "crsdef.ini",
        fm_dir / "nodeFile.ini",
    ):
        if not req.is_file():
            errors.append(f"missing required file: {req}")
    if errors:
        return {"ok": False, "errors": errors}

    with netCDF4.Dataset(fm_dir / "DFM_net.nc") as ds:
        if "mesh2d_face_z" not in ds.variables:
            errors.append("DFM_net.nc: missing sampled bed variable mesh2d_face_z")
        else:
            z = np.ma.filled(np.ma.asarray(ds["mesh2d_face_z"][:]), np.nan).astype(float)
            if z.size == 0 or not np.isfinite(z).all() or float(np.min(z)) <= MIN_VALID_BED_M:
                errors.append(f"DFM_net.nc: invalid or placeholder bed levels (min={np.nanmin(z) if z.size else 'empty'})")
        if "mesh1d_nNodes" not in ds.dimensions or len(ds.dimensions["mesh1d_nNodes"]) == 0:
            errors.append("DFM_net.nc: missing 1D network nodes")
        if "link1d2d" not in ds.variables or ds.variables["link1d2d"].shape[0] == 0:
            errors.append("DFM_net.nc: missing 1D-2D links")

    if not [b for name, b in _parse_ini_blocks(fm_dir / "crsloc.ini") if name == "crosssection"]:
        errors.append("crsloc.ini: no [CrossSection] entries")
    if not [b for name, b in _parse_ini_blocks(fm_dir / "crsdef.ini") if name == "definition"]:
        errors.append("crsdef.ini: no [Definition] entries")
    errors.extend(_check_storage_nodes(fm_dir / "nodeFile.ini"))

    ext_blocks = _parse_ini_blocks(fm_dir / "bnd.ext")
    bnds = [b for name, b in ext_blocks if name == "boundary"]
    meteos = [b for name, b in ext_blocks if name == "meteo" and b.get("quantity", "").lower() == "rainfall"]
    if not bnds:
        errors.append("bnd.ext: no [Boundary] entries")
    for b in bnds:
        fref = b.get("forcingfile", "")
        if not fref or not (fm_dir / fref).is_file():
            errors.append(f"bnd.ext: missing boundary forcing file {fref!r}")
    if not meteos:
        errors.append("bnd.ext: missing rainfall [Meteo] block")
    for m in meteos:
        fref = m.get("forcingfile", "")
        if not fref or not (fm_dir / fref).is_file():
            errors.append(f"bnd.ext: missing rainfall forcing file {fref!r}")

    if (fm_dir / "network.nc").exists():
        errors.append("stale network.nc present alongside DFM_net.nc")
    for cfg_file in (fm_dir / "DFM.mdu", fm_dir / "fieldFile.ini", fm_dir / "bnd.ext", fm_dir / "initialwaterdepth.ini"):
        if cfg_file.is_file():
            bad_path = _has_abs_path(lf._read_text(cfg_file))
            if bad_path is not None:
                errors.append(f"{cfg_file.name}: absolute/stale path found: {bad_path!r}")

    errors.extend(_check_dry_init(fm_dir))

    if check_fields:
        model_xy = lf._sorted(lf.read_faces(fm_dir / "DFM_net.nc"))
        ff_blocks = _parse_ini_blocks(fm_dir / "fieldFile.ini")
        params_2d = {
            b.get("quantity", "").lower(): b.get("datafile", "")
            for name, b in ff_blocks
            if name == "parameter" and b.get("locationtype", "").lower() == "2d"
        }
        for qty, fname in (("frictioncoefficient", "manning.xyz"), ("infiltrationcapacity", "infiltration.xyz")):
            if params_2d.get(qty) != fname:
                errors.append(f"fieldFile.ini: missing 2D [Parameter] {qty} -> {fname}")
            fpath = fm_dir / fname
            if not fpath.is_file():
                errors.append(f"missing field file: {fpath}")
            else:
                sample_xy = lf._sorted(lf._sample_xy(fpath))
                if sample_xy.shape != model_xy.shape or not np.allclose(sample_xy, model_xy, rtol=0, atol=lf.FACE_TOL_M):
                    errors.append(f"{fname}: coordinates do not match DFM_net.nc faces")

    if check_output_config:
        mdu_rep = verify_mdu_output_config(fm_dir / "DFM.mdu", dt_s=dt_s, require_fields_keys=check_fields)
        errors.extend(mdu_rep["errors"])

    return {"ok": not errors, "errors": errors}


def write_manifest(template_dir, *, mesh, ranks, seed, dt_s, rank_mdu_duplicates_removed=None):
    """Write manifest.json with file SHA-256 hashes and metadata before publishing a template."""
    template_dir = Path(template_dir)
    files = {}
    for base, dirs, names in os.walk(template_dir, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            p = Path(base, name)
            rel = p.relative_to(template_dir).as_posix()
            if rel in (MANIFEST, sc.SUCCESS):
                continue
            files[rel] = {"sha256": sc.file_sha256(p), "bytes": p.stat().st_size}
    manifest = {
        "version": VERSION,
        "mesh": mesh,
        "ranks": int(ranks),
        "seed": int(seed),
        "dt_s": int(dt_s),
        "rank_mdu_duplicates_removed": rank_mdu_duplicates_removed or {},
        "field_sha256": {
            n: files[f"dflowfm/{n}"]["sha256"]
            for n in lf.FIELD_FILES
            if f"dflowfm/{n}" in files
        },
        "files": files,
    }
    sc.atomic_json(template_dir / MANIFEST, manifest)
    return manifest


def verify_template(template_dir, *, ranks=20, dt_s=900, check_manifest=True):
    """Verify a published partitioned template: no symlinks, pre-partition checks, 20 partitions, MDUs, manifest."""
    template_dir = Path(template_dir)
    errors = []
    if not template_dir.is_dir():
        return {"ok": False, "template": str(template_dir), "errors": [f"missing template directory: {template_dir}"]}

    symlinks = _check_symlinks(template_dir)
    if symlinks:
        errors.append(f"template contains mutable symlink(s): {symlinks}")

    pre = verify_pre_partition(template_dir, dt_s=dt_s, check_fields=True, check_output_config=True)
    errors.extend(pre["errors"])

    part = sr_engine.verify_partition(template_dir, ranks, icgsolver=6)
    errors.extend(part["errors"])

    fm_dir = template_dir / "dflowfm"
    for r in range(int(ranks)):
        dmdu = fm_dir / f"DFM_{r:04d}.mdu"
        if dmdu.is_file():
            rep = verify_mdu_output_config(dmdu, dt_s=dt_s, require_fields_keys=True)
            errors.extend(rep["errors"])

    if check_manifest:
        mpath = template_dir / MANIFEST
        if not mpath.is_file():
            errors.append(f"missing {MANIFEST}")
        else:
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                expected_files = manifest["files"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"unreadable {MANIFEST}: {exc}")
                expected_files = None
            if isinstance(expected_files, dict):
                present = {}
                for base, dirs, names in os.walk(template_dir, followlinks=False):
                    dirs.sort()
                    for name in sorted(names):
                        p = Path(base, name)
                        rel = p.relative_to(template_dir).as_posix()
                        if rel in (MANIFEST, sc.SUCCESS):
                            continue
                        present[rel] = p
                if set(present) != set(expected_files):
                    missing = sorted(set(expected_files) - set(present))
                    extra = sorted(set(present) - set(expected_files))
                    errors.append(f"manifest file set mismatch (missing={missing}, extra={extra})")
                for rel, meta in expected_files.items():
                    p = present.get(rel)
                    if p is None or p.is_symlink():
                        continue
                    if p.stat().st_size != meta["bytes"] or sc.file_sha256(p) != meta["sha256"]:
                        errors.append(f"manifest hash mismatch: {rel}")

    return {
        "ok": not errors,
        "template": str(template_dir),
        "ranks": int(ranks),
        "symlinks": symlinks,
        "partition": part,
        "errors": errors,
    }


# ---- Template build pipeline ---------------------------------------------


def _stage_sub1_inputs(sub1_dir, mesh_net, work_dir):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    for item in sorted(sub1_dir.iterdir()):
        if item.name in ("delft3d_model", "mesh2d_net.nc"):
            continue
        dst = work_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, symlinks=False)
        else:
            shutil.copy2(item, dst)
    shutil.copy2(mesh_net, work_dir / "mesh2d_net.nc")


def _copy_regular_tree(src, dst):
    for base, dirs, names in os.walk(src, followlinks=False):
        rel_base = Path(base).relative_to(src)
        dirs[:] = [d for d in sorted(dirs) if d != "output"]
        (dst / rel_base).mkdir(parents=True, exist_ok=True)
        for name in sorted(names):
            if name.endswith(".cache") or name.startswith("DFM_interpreted_idomain_"):
                continue
            p = Path(base, name)
            shutil.copy2(p, dst / rel_base / name, follow_symlinks=True)


def _sub1_fingerprint_inputs(sub1_dir):
    return [
        p
        for p in sorted(sub1_dir.iterdir())
        if p.name not in ("delft3d_model", "mesh2d_net.nc")
    ]


def build_template(cfg, config_path, mesh):
    """Build, attach fields, configure depth-only output, partition and atomically publish R/template/<mesh>."""
    if mesh not in MESHES:
        raise sc.ConfigError(f"mesh must be one of {MESHES}, got {mesh!r}")
    dataset = cfg["dataset"]
    sr_root = cfg["sr_root"]
    sub1_dir = sc.safe_join(dataset, "submodels/sub1")
    dem_path = sc.safe_join(dataset, "output/rasters/dem_32140.tif")
    mesh_net = sc.safe_join(sr_root, f"mesh/{mesh}/mesh2d_net.nc")
    fields_dir = sc.safe_join(sr_root, f"fields/{mesh}")
    params_path = sc.need(cfg, "params")
    for p in (sub1_dir, dem_path, mesh_net, fields_dir / "manning.xyz", fields_dir / "infiltration.xyz"):
        if not p.exists():
            raise sc.StageError(f"missing template build prerequisite: {p}")

    ranks = int(cfg.get("ranks", 20))
    seed = int(cfg.get("seed", 42))
    dt_s = int(cfg.get("dt_s", 900))
    image = sr_engine.resolve_image(cfg)
    params = lf.load_params(params_path, dataset)

    inputs = [
        mesh_net,
        dem_path,
        fields_dir / "manning.xyz",
        fields_dir / "infiltration.xyz",
        params_path,
        BUILDER_SCRIPT,
        PARTITION_SCRIPT,
        Path(__file__).resolve(),
        *_sub1_fingerprint_inputs(sub1_dir),
    ]
    key = sc.fingerprint(
        inputs,
        {
            "version": VERSION,
            "mesh": mesh,
            "ranks": ranks,
            "seed": seed,
            "dt_s": dt_s,
            "duration_h": DEFAULT_DURATION_H,
            "rain_mm_h": DEFAULT_RAIN_MM_H,
            "slotw1d": DEFAULT_SLOTW1D,
            "image": image,
        },
    )

    work_dir = sc.safe_join(sr_root, f"work/model/{mesh}")
    template_root = sc.safe_join(sr_root, f"template/{mesh}")

    def build(stage):
        _stage_sub1_inputs(sub1_dir, mesh_net, work_dir)
        dt_min = dt_s / 60.0
        dt_min_str = str(int(dt_min)) if dt_min.is_integer() else str(dt_min)
        build_cmd = [
            sys.executable,
            str(BUILDER_SCRIPT),
            str(work_dir),
            "--dem",
            str(dem_path),
            "--duration-h",
            str(DEFAULT_DURATION_H),
            "--dt-min",
            dt_min_str,
            "--rain-mm-h",
            str(DEFAULT_RAIN_MM_H),
            "--slotw1d",
            str(DEFAULT_SLOTW1D),
        ]
        res = subprocess.run(build_cmd)
        if res.returncode != 0:
            raise sc.StageError(f"model builder exited with {res.returncode}")

        model_dir = work_dir / "delft3d_model"
        fm_dir = model_dir / "dflowfm"
        pre_raw = verify_pre_partition(model_dir, dt_s=dt_s, check_fields=False, check_output_config=False)
        if not pre_raw["ok"]:
            raise sc.StageError(f"pre-attach model check failed: {'; '.join(pre_raw['errors'])}")

        try:
            lf.attach_fields(fm_dir, fields_dir)
        except lf.FieldsMismatch:
            with tempfile.TemporaryDirectory() as tmp:
                lf.write_fields(fm_dir / "DFM_net.nc", params, Path(tmp))
                lf.attach_fields(fm_dir, Path(tmp))

        configure_depth_output(fm_dir / "DFM.mdu", dt_s=dt_s)
        pre_done = verify_pre_partition(model_dir, dt_s=dt_s, check_fields=True, check_output_config=True)
        if not pre_done["ok"]:
            raise sc.StageError(f"pre-partition check failed: {'; '.join(pre_done['errors'])}")

        part_cmd = [
            sys.executable,
            str(PARTITION_SCRIPT),
            str(model_dir),
            "--ndomains",
            str(ranks),
            "--icgsolver",
            "6",
            "--seed",
            str(seed),
            "--docker-config",
            str(Path(config_path).resolve()),
        ]
        pres = subprocess.run(part_cmd)
        if pres.returncode != 0:
            raise sc.StageError(f"partitioner exited with {pres.returncode}")

        _copy_regular_tree(model_dir, stage)
        removed = normalize_rank_mdus(stage, ranks=ranks)
        write_manifest(stage, mesh=mesh, ranks=ranks, seed=seed, dt_s=dt_s, rank_mdu_duplicates_removed=removed)
        rep = verify_template(stage, ranks=ranks, dt_s=dt_s, check_manifest=True)
        if not rep["ok"]:
            raise sc.StageError(f"template verification failed: {'; '.join(rep['errors'])}")
        return {
            "pre_partition_valid": True,
            "partition_valid": True,
            "no_symlinks": True,
            "manifest_valid": True,
        }

    return sc.run_stage(template_root, key, build, packages=("numpy", "netCDF4", "hydrolib-core"))


# ---- CLI -----------------------------------------------------------------


def _cmd_pulse(cfg, args):
    result = run_pulse(cfg, rain_mm=args.rain_mm, seconds=args.seconds, prewet_m=args.prewet_m, tol=args.tol)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


def _cmd_build(cfg, args):
    built = build_template(cfg, args.config, args.mesh)
    out = sc.safe_join(cfg["sr_root"], f"template/{args.mesh}")
    print(f"{args.mesh}: template {'built in' if built else 'already valid in'} {out}")
    return 0


def _cmd_verify(cfg, args):
    tpl = sc.safe_join(cfg["sr_root"], f"template/{args.mesh}")
    rep = verify_template(tpl, ranks=int(cfg.get("ranks", 20)), dt_s=int(cfg.get("dt_s", 900)), check_manifest=True)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["ok"] else 1


def main(argv=None):
    def add_mesh(p):
        p.add_argument("--mesh", required=True, choices=MESHES)

    def add_pulse(p):
        p.add_argument("--rain-mm", type=float, default=PULSE_RAIN_MM)
        p.add_argument("--seconds", type=float, default=PULSE_SECONDS)
        p.add_argument("--prewet-m", type=float, default=PULSE_PREWET_M)
        p.add_argument("--tol", type=float, default=PULSE_TOL)

    return sc.cli(
        "Template assembly, depth-only output configuration and isolated pulse test",
        {
            "pulse": (_cmd_pulse, add_pulse),
            "build": (_cmd_build, add_mesh),
            "verify": (_cmd_verify, add_mesh),
        },
        argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
