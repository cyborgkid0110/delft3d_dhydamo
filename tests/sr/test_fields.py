import copy
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import netCDF4
import numpy as np
import pytest
import yaml
from shapely.geometry import LineString, box

from tool.scripts import landuse_fields as lf
from tool.scripts import sr_common as sc

REPO = Path(__file__).resolve().parents[2]
PARAMS_YAML = REPO / "houston" / "landuse_params.yaml"
CRS = "EPSG:32140"
SFR, COM, UND = "Single-Family Residential", "Commercial", "Undeveloped"


@pytest.fixture
def params(tmp_path):
    return lf.load_params(PARAMS_YAML, tmp_path)


def parcels(*rows):
    ids, labels, geoms = zip(*rows) if rows else ((), (), ())
    return gpd.GeoDataFrame({"id": list(ids), "label": list(labels)}, geometry=list(geoms), crs=CRS)


def roads(*rows):
    hw, geoms = zip(*rows) if rows else ((), ())
    return gpd.GeoDataFrame({"highway": list(hw)}, geometry=list(geoms), crs=CRS)


def classify(xy, p, r, params):
    classes, origins = lf.classify(np.asarray(xy, float), p, r, params)
    return list(classes), list(origins)


# ---- params ---------------------------------------------------------------


def test_shipped_params_load_and_match_plan(params):
    c = params["classes"]
    assert params["calibrated"] is False
    assert [c[k]["manning_n"] for k in ("road", "residential", "commercial", "open")] == [0.016, 0.08, 0.05, 0.05]
    assert [c[k]["pervious_fraction"] for k in ("road", "residential", "commercial", "open")] == [0, 0.40, 0.15, 0.90]
    assert params["infiltration"]["pervious_rate_mm_h"] == 2.5
    assert params["infiltration"]["bounds_mm_h"] == [1, 4]


def mutate(path, value):
    def apply(p):
        node = p
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


@pytest.mark.parametrize(
    "edit",
    [
        mutate(("infiltration", "pervious_rate_mm_h"), 0.5),
        mutate(("infiltration", "pervious_rate_mm_h"), 4.5),
        mutate(("infiltration", "pervious_rate_mm_h"), -2.5),
        mutate(("infiltration", "pervious_rate_mm_h"), float("nan")),
        mutate(("infiltration", "pervious_rate_mm_h"), "2.5"),
        mutate(("infiltration", "bounds_mm_h"), [4.0, 1.0]),
        mutate(("infiltration", "bounds_mm_h"), [0.0, 4.0]),
        mutate(("classes", "open", "pervious_fraction"), 1.2),
        mutate(("classes", "open", "pervious_fraction"), -0.1),
        mutate(("classes", "open", "pervious_fraction"), float("inf")),
        mutate(("classes", "road", "manning_n"), 0.0),
        mutate(("classes", "road", "manning_n"), -0.016),
        mutate(("calibrated",), "no"),
        mutate(("classes", "residential", "groups"), ["Commercial"]),
        mutate(("road_half_width_m", "motorway"), 0),
    ],
)
def test_invalid_parameters_rejected(params, edit):
    bad = copy.deepcopy(params)
    edit(bad)
    with pytest.raises(sc.ConfigError):
        lf.validate_params(bad)


def test_missing_required_class_rejected(params):
    bad = copy.deepcopy(params)
    del bad["classes"]["open"]
    with pytest.raises(sc.ConfigError):
        lf.validate_params(bad)


def test_load_params_rejects_source_outside_dataset(tmp_path):
    doc = yaml.safe_load(PARAMS_YAML.read_text(encoding="utf-8"))
    doc["sources"]["roads"]["file"] = "../escape.gpkg"
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(sc.ConfigError):
        lf.load_params(path, tmp_path)


# ---- classify -------------------------------------------------------------


def test_points_take_the_class_of_their_parcel(params):
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, COM, box(20, 0, 30, 10)), (3, UND, box(40, 0, 50, 10)))
    classes, origins = classify([[5, 5], [25, 5], [45, 5]], p, roads(), params)
    assert classes == ["residential", "commercial", "open"]
    assert origins == ["parcel"] * 3


def test_overlap_uses_lowest_id_whatever_the_row_order(params):
    rows = [(7, COM, box(0, 0, 10, 10)), (3, SFR, box(5, 0, 15, 10)), (9, UND, box(0, 0, 20, 10))]
    xy = [[7, 5], [2, 5], [12, 5], [18, 5]]
    expected = (["residential", "commercial", "residential", "open"], ["parcel"] * 4)
    for shift in range(3):
        assert classify(xy, parcels(*rows[shift:], *rows[:shift]), roads(), params) == expected
    assert classify(xy[::-1], parcels(*rows), roads(), params) == tuple(e[::-1] for e in expected)


def test_identical_ids_are_broken_deterministically(params):
    a, b = (5, COM, box(0, 0, 10, 10)), (5, SFR, box(0, 0, 10, 10))
    assert classify([[5, 5]], parcels(a, b), roads(), params) == classify([[5, 5]], parcels(b, a), roads(), params)


@pytest.mark.parametrize("label", [None, float("nan"), "", "  "])
def test_null_label_parcel_falls_through_to_open(params, label):
    p = parcels((1, label, box(0, 0, 10, 10)))
    assert classify([[5, 5]], p, roads(), params) == (["open"], ["open"])


def test_null_label_parcel_still_lets_road_apply(params):
    p = parcels((1, None, box(0, 0, 10, 10)))
    r = roads(("secondary", LineString([(0, 5), (10, 5)])))
    assert classify([[5, 5]], p, r, params) == (["road"], ["road"])


def test_null_label_parcel_does_not_shadow_a_labelled_overlap(params):
    p = parcels((1, None, box(0, 0, 10, 10)), (2, COM, box(0, 0, 10, 10)))
    assert classify([[5, 5]], p, roads(), params) == (["commercial"], ["parcel"])


def test_road_only_points_use_the_buffer_width_per_highway(params):
    r = roads(("motorway", LineString([(0, 0), (100, 0)])), ("footway", LineString([(0, 50), (100, 50)])))
    xy = [[50, 14.9], [50, 15.1], [50, 55], [50, 50.5]]
    assert classify(xy, parcels(), r, params) == (["road", "open", "open", "open"], ["road", "open", "open", "open"])


def test_link_roads_use_the_base_width(params):
    r = roads(("primary_link", LineString([(0, 0), (100, 0)])))
    assert classify([[50, 9.5], [50, 10.5]], parcels(), r, params)[0] == ["road", "open"]


def test_parcel_wins_over_road_buffer(params):
    p = parcels((1, SFR, box(0, -5, 10, 5)))
    r = roads(("motorway", LineString([(-50, 0), (50, 0)])))
    assert classify([[5, 0], [30, 0]], p, r, params) == (["residential", "road"], ["parcel", "road"])


def test_far_points_fall_back_to_open(params):
    classes, origins = classify([[1e6, 1e6]], parcels((1, SFR, box(0, 0, 1, 1))), roads(), params)
    assert (classes, origins) == (["open"], ["open"])


def test_empty_layers_give_open_everywhere(params):
    assert classify([[0, 0], [1, 1]], parcels(), roads(), params) == (["open"] * 2, ["open"] * 2)


def test_unknown_group_is_reported_not_mapped(params):
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, "Spaceport", box(20, 0, 30, 10)), (3, "Marina", box(40, 0, 50, 10)))
    with pytest.raises(sc.ConfigError, match="Marina.*Spaceport"):
        lf.classify(np.array([[5.0, 5.0], [25.0, 5.0], [45.0, 5.0]]), p, roads(), params)


def test_unknown_group_that_covers_no_point_is_ignored(params):
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, "Spaceport", box(20, 0, 30, 10)))
    assert classify([[5, 5]], p, roads(), params)[0] == ["residential"]


def test_unknown_group_losing_an_overlap_is_ignored(params):
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, "Spaceport", box(0, 0, 10, 10)))
    assert classify([[5, 5]], p, roads(), params)[0] == ["residential"]


def test_edge_points_belong_to_the_parcel_and_shared_edges_to_the_lowest_id(params):
    p = parcels((8, COM, box(0, 0, 10, 10)), (4, SFR, box(10, 0, 20, 10)))
    xy = [[0, 5], [10, 5], [10, 0], [20, 10], [5, 10]]
    assert classify(xy, p, roads(), params)[0] == ["commercial", "residential", "residential", "residential", "commercial"]
    assert classify([[-1e-6, 5]], p, roads(), params)[0] == ["open"]


def test_classify_does_not_modify_inputs(params):
    p, r = parcels((1, SFR, box(0, 0, 10, 10))), roads(("motorway", LineString([(0, 0), (9, 0)])))
    p0, r0 = p.copy(), r.copy()
    lf.classify(np.array([[5.0, 5.0]]), p, r, params)
    assert p.equals(p0) and r.equals(r0)


# ---- write_fields ---------------------------------------------------------


def write_net(path, xy, half=1.0):
    xy = np.asarray(xy, float).reshape(-1, 2)
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    nodes = (xy[:, None, :] + corners[None]).reshape(-1, 2)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("mesh2d_nFaces", len(xy))
        nc.createDimension("mesh2d_nNodes", len(nodes))
        nc.createDimension("mesh2d_nMax_face_nodes", 4)
        for name, col in (("mesh2d_face_x", 0), ("mesh2d_face_y", 1)):
            nc.createVariable(name, "f8", ("mesh2d_nFaces",))[:] = xy[:, col]
        for name, col in (("mesh2d_node_x", 0), ("mesh2d_node_y", 1)):
            nc.createVariable(name, "f8", ("mesh2d_nNodes",))[:] = nodes[:, col]
        fn = nc.createVariable("mesh2d_face_nodes", "i4", ("mesh2d_nFaces", "mesh2d_nMax_face_nodes"), fill_value=-1)
        fn.start_index = 0
        fn[:] = np.arange(len(nodes)).reshape(-1, 4)
    return Path(path)


def write_sources(root, p, r):
    p.to_file(root / "LandbaseAndRoads.gpkg", layer="parcels_landuse", driver="GPKG")
    r.to_file(root / "OSM_Roads.gpkg", layer="roads", driver="GPKG")


@pytest.fixture
def world(tmp_path, params):
    root = tmp_path / "dataset"
    root.mkdir()
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, COM, box(20, 0, 30, 10)), (3, UND, box(40, 0, 50, 10)))
    p = p.rename(columns={"id": "HCAD_NUM", "label": "group_dscr"})
    r = roads(("motorway", LineString([(0, 30), (60, 30)])))
    write_sources(root, p, r)
    prm = lf.load_params(PARAMS_YAML, root)
    xy = [[5.0, 5.0], [25.0, 5.0], [45.0, 5.0], [30.0, 31.0], [12.5, 12.5], [1e3, 1e3]]
    return {"root": root, "params": prm, "xy": xy, "net": write_net(tmp_path / "mesh2d_net.nc", xy)}


def read_xyz(path):
    rows = [line.split(" ") for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return np.array(rows, dtype=float), rows


def test_write_fields_values_and_units(world, tmp_path):
    dest = tmp_path / "out"
    summary = lf.write_fields(world["net"], world["params"], dest)
    assert sorted(f.name for f in dest.iterdir()) == ["coverage.json", "infiltration.xyz", "manning.xyz"]
    man, _ = read_xyz(dest / "manning.xyz")
    inf, _ = read_xyz(dest / "infiltration.xyz")
    np.testing.assert_array_equal(man[:, :2], np.asarray(world["xy"]))
    np.testing.assert_array_equal(inf[:, :2], np.asarray(world["xy"]))
    assert man[:, 2].tolist() == [0.08, 0.05, 0.05, 0.016, 0.05, 0.05]
    assert inf[:, 2].tolist() == [24.0, 9.0, 54.0, 0.0, 54.0, 54.0]
    assert summary["faces"] == 6


def test_write_fields_converts_capacity_from_mm_per_hour_to_mm_per_day(world, tmp_path):
    prm = copy.deepcopy(world["params"])
    prm["infiltration"]["pervious_rate_mm_h"] = 3.0
    lf.write_fields(world["net"], prm, tmp_path / "out")
    inf, _ = read_xyz(tmp_path / "out" / "infiltration.xyz")
    assert inf[0, 2] == pytest.approx(3.0 * 0.40 * 24)
    assert inf[1, 2] == pytest.approx(3.0 * 0.15 * 24)


def test_impervious_road_has_exactly_zero_infiltration(world, tmp_path):
    prm = copy.deepcopy(world["params"])
    prm["infiltration"]["pervious_rate_mm_h"] = 4.0
    lf.write_fields(world["net"], prm, tmp_path / "out")
    _, rows = read_xyz(tmp_path / "out" / "infiltration.xyz")
    assert rows[3][2] == "0.0"


def test_xyz_is_headerless_single_space_and_full_precision(tmp_path, world):
    xy = [[930813.7016091296, 4224224.928351276], [939813.7964837594, 4231908.282596019]]
    net = write_net(tmp_path / "hp.nc", xy)
    lf.write_fields(net, world["params"], tmp_path / "out")
    text = (tmp_path / "out" / "manning.xyz").read_text(encoding="utf-8")
    first = text.splitlines()[0].split(" ")
    assert len(first) == 3 and "  " not in text and "\t" not in text and "," not in text
    got, _ = read_xyz(tmp_path / "out" / "manning.xyz")
    np.testing.assert_array_equal(got[:, :2], np.asarray(xy))


def test_coverage_reports_direct_road_and_open_separately(world, tmp_path):
    summary = lf.write_fields(world["net"], world["params"], tmp_path / "out")
    assert summary["origins"] == {"parcel": 3, "road": 1, "open": 2}
    assert summary["fractions"]["parcel"] == pytest.approx(3 / 6)
    assert summary["fractions"]["open"] == pytest.approx(2 / 6)
    assert summary["classes"] == {"road": 1, "residential": 1, "commercial": 1, "open": 3}
    on_disk = json.loads((tmp_path / "out" / "coverage.json").read_text(encoding="utf-8"))
    assert on_disk == summary


def test_coverage_reports_area_per_class_and_origin(world, tmp_path):
    summary = lf.write_fields(world["net"], world["params"], tmp_path / "out")
    a = summary["area_m2"]
    assert a["total"] == pytest.approx(24.0)
    assert a["origins"] == pytest.approx({"parcel": 12.0, "road": 4.0, "open": 8.0})
    assert a["classes"] == pytest.approx({"road": 4.0, "residential": 4.0, "commercial": 4.0, "open": 12.0})
    assert summary["area_fractions"]["open"] == pytest.approx(8 / 24)


def test_face_areas_handle_mixed_polygons_fill_values_and_start_index(tmp_path):
    path = tmp_path / "mixed.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("n", 7)
        nc.createDimension("f", 2)
        nc.createDimension("m", 4)
        for name, vals in (("mesh2d_node_x", [0, 4, 0, 10, 12, 12, 10]), ("mesh2d_node_y", [0, 0, 3, 0, 0, 2, 2])):
            nc.createVariable(name, "f8", ("n",))[:] = vals
        fn = nc.createVariable("mesh2d_face_nodes", "i4", ("f", "m"), fill_value=-999)
        fn.start_index = 1
        fn[:] = np.ma.masked_equal([[1, 2, 3, -999], [4, 5, 6, 7]], -999)
    np.testing.assert_allclose(lf.read_face_areas(path, 2), [6.0, 4.0])


def test_face_areas_reject_missing_topology(tmp_path):
    net = tmp_path / "bare.nc"
    with netCDF4.Dataset(net, "w") as nc:
        nc.createDimension("mesh2d_nFaces", 1)
        nc.createVariable("mesh2d_face_x", "f8", ("mesh2d_nFaces",))[:] = [1.0]
        nc.createVariable("mesh2d_face_y", "f8", ("mesh2d_nFaces",))[:] = [1.0]
    with pytest.raises(sc.StageError):
        lf.read_face_areas(net, 1)


def test_coverage_persists_the_exact_parameter_table_without_host_paths(world, tmp_path):
    summary = lf.write_fields(world["net"], world["params"], tmp_path / "out")
    expected = {k: v for k, v in world["params"].items() if not k.startswith("_")}
    assert summary["params"] == expected
    assert summary["params"]["calibrated"] is False
    assert str(world["root"]) not in json.dumps(summary)


def test_write_fields_is_reproducible(world, tmp_path):
    lf.write_fields(world["net"], world["params"], tmp_path / "a")
    lf.write_fields(world["net"], world["params"], tmp_path / "b")
    for name in ("manning.xyz", "infiltration.xyz", "coverage.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_write_fields_rejects_invalid_params_before_writing(world, tmp_path):
    bad = copy.deepcopy(world["params"])
    bad["infiltration"]["pervious_rate_mm_h"] = 9.0
    with pytest.raises(sc.ConfigError):
        lf.write_fields(world["net"], bad, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


def test_write_fields_rejects_net_without_faces(tmp_path, world):
    net = write_net(tmp_path / "empty.nc", np.empty((0, 2)))
    with pytest.raises(sc.SrError):
        lf.write_fields(net, world["params"], tmp_path / "out")


def test_write_fields_reports_unknown_group_from_the_gpkg(world, tmp_path):
    p = parcels((1, "Spaceport", box(0, 0, 10, 10))).rename(columns={"id": "HCAD_NUM", "label": "group_dscr"})
    write_sources(world["root"], p, roads())
    with pytest.raises(sc.ConfigError, match="Spaceport"):
        lf.write_fields(world["net"], world["params"], tmp_path / "out")


def test_write_fields_reprojects_sources_to_the_model_crs(world, tmp_path):
    p = gpd.read_file(world["root"] / "LandbaseAndRoads.gpkg", layer="parcels_landuse").to_crs("EPSG:4326")
    p.to_file(world["root"] / "LandbaseAndRoads.gpkg", layer="parcels_landuse", driver="GPKG")
    summary = lf.write_fields(world["net"], world["params"], tmp_path / "out")
    assert summary["origins"]["parcel"] == 3


# ---- attach_fields --------------------------------------------------------

FIELD_FILE = """\
# written by HYDROLIB-core 1.0.1

[General]
fileVersion = 2.00     # File version. Do not edit this.
fileType    = iniField # File type. Should be 'iniField'. Do not edit this.

[Initial]
quantity            = waterdepth
dataFile            = initialwaterdepth.ini
dataFileType        = 1dField
operand             = O
extrapolationMethod = 0
locationType        = all

[Parameter]
quantity            = PotentialEvaporation  # Name of the quantity.
dataFile            = 2D_extent.pol
dataFileType        = polygon
interpolationMethod = constant
operand             = O
extrapolationMethod = 0
locationType        = all
value               = 0.2
"""

MDU = """\
[General]
fileVersion = 1.09
[Geometry]
iniFieldFile                   = fieldFile.ini   # Initial and parameter field file <*.ini>.
[Physics]
unifFrictCoef                  = 0.023   # Uniform friction coefficient (0: no friction).
unifFrictType                  = 0       # Uniform friction type (0: Chezy, 1: Manning).
unifFrictCoef1D                = 0.023
[Time]
dtUser = 900
"""


def make_model(tmp_path, xy, mdu=MDU, eol="\n"):
    fm = tmp_path / "model" / "dflowfm"
    fm.mkdir(parents=True)
    (fm / "fieldFile.ini").write_text(FIELD_FILE.replace("\n", eol), encoding="utf-8", newline="")
    (fm / "DFM.mdu").write_text(mdu.replace("\n", eol), encoding="utf-8", newline="")
    write_net(fm / "DFM_net.nc", xy)
    return fm


@pytest.fixture
def attached(world, tmp_path):
    fields = tmp_path / "fields"
    lf.write_fields(world["net"], world["params"], fields)
    return {"fm": make_model(tmp_path, world["xy"]), "fields": fields, **world}


def blocks(text):
    out, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = {"_name": s.strip("[]").lower()}
            out.append(cur)
        elif cur is not None and "=" in s:
            k, v = s.split("=", 1)
            cur.setdefault(k.strip().lower(), v.split("#")[0].strip())
    return out


def test_attach_adds_the_two_parameter_blocks(attached):
    lf.attach_fields(attached["fm"], attached["fields"])
    params = {b["quantity"].lower(): b for b in blocks((attached["fm"] / "fieldFile.ini").read_text(encoding="utf-8"))
              if b["_name"] == "parameter" and "quantity" in b}
    for quantity, name in (("frictioncoefficient", "manning.xyz"), ("infiltrationcapacity", "infiltration.xyz")):
        b = params[quantity]
        assert (b["datafile"], b["datafiletype"], b["interpolationmethod"]) == (name, "sample", "triangulation")
        assert (b["locationtype"], b["operand"]) == ("2d", "O")
        assert (attached["fm"] / name).read_bytes() == (attached["fields"] / name).read_bytes()


def test_attach_sets_mdu_keys_and_keeps_the_uniform_capacity_in_m_per_s(attached):
    lf.attach_fields(attached["fm"], attached["fields"])
    text = (attached["fm"] / "DFM.mdu").read_text(encoding="utf-8")
    sections = {}
    for b in blocks(text):
        sections[b["_name"]] = b
    assert sections["physics"]["unifFrictType".lower()] == "1"
    assert sections["grw"]["groundwater"] == "0"
    assert sections["grw"]["infiltrationmodel"] == "2"
    assert float(sections["grw"]["unifinfiltrationcapacity"]) == 0.0
    assert "# Uniform friction type (0: Chezy, 1: Manning)." in text
    assert sections["physics"]["unifFrictCoef".lower()] == "0.023" and sections["time"]["dtuser"] == "900"


def test_attach_is_idempotent_byte_for_byte(attached):
    lf.attach_fields(attached["fm"], attached["fields"])
    snap = {f.name: f.read_bytes() for f in attached["fm"].iterdir() if f.is_file()}
    lf.attach_fields(attached["fm"], attached["fields"])
    assert {f.name: f.read_bytes() for f in attached["fm"].iterdir() if f.is_file()} == snap
    text = snap["fieldFile.ini"].decode()
    assert text.lower().count("quantity            = frictioncoefficient") == 1
    assert text.lower().count("quantity            = infiltrationcapacity") == 1


def test_attach_preserves_existing_blocks_and_one_d_quantities(attached):
    lf.attach_fields(attached["fm"], attached["fields"])
    text = (attached["fm"] / "fieldFile.ini").read_text(encoding="utf-8")
    assert text.startswith(FIELD_FILE.rstrip("\n"))
    assert "dataFileType        = 1dField" in text and "initialwaterdepth.ini" in text
    assert "quantity            = PotentialEvaporation  # Name of the quantity." in text


def test_attach_replaces_stale_blocks_and_duplicate_keys(attached):
    stale = FIELD_FILE + (
        "\n[Parameter]\nquantity = FrictionCoefficient\ndataFile = old.xyz\ndataFileType = sample\n"
        "\n[Parameter]\nquantity = InfiltrationCapacity\ndataFile = old2.xyz\ndataFileType = sample\n"
    )
    (attached["fm"] / "fieldFile.ini").write_text(stale, encoding="utf-8")
    mdu = MDU + "[grw]\nGroundWater = 1\nInfiltrationModel = 0\nGroundWater = 1\nUnifInfiltrationCapacity = 5e-6 # m/s\n"
    (attached["fm"] / "DFM.mdu").write_text(mdu, encoding="utf-8")
    lf.attach_fields(attached["fm"], attached["fields"])
    text = (attached["fm"] / "fieldFile.ini").read_text(encoding="utf-8")
    assert "old.xyz" not in text and "old2.xyz" not in text
    mdu_text = (attached["fm"] / "DFM.mdu").read_text(encoding="utf-8")
    assert mdu_text.lower().count("groundwater") == 1 and mdu_text.lower().count("[grw]") == 1
    grw = [b for b in blocks(mdu_text) if b["_name"] == "grw"][0]
    assert (grw["groundwater"], grw["infiltrationmodel"]) == ("0", "2")
    assert float(grw["unifinfiltrationcapacity"]) == 0.0


def test_attach_leaves_one_d_blocks_of_the_same_quantity_untouched(attached):
    one_d = "\n[Parameter]\nquantity = frictioncoefficient\ndataFile = roughness_1d.ini\ndataFileType = 1dField\nlocationType = 1d\n"
    path = attached["fm"] / "fieldFile.ini"
    path.write_text(FIELD_FILE + one_d, encoding="utf-8", newline="")
    lf.attach_fields(attached["fm"], attached["fields"])
    lf.attach_fields(attached["fm"], attached["fields"])
    text = path.read_text(encoding="utf-8")
    assert one_d.strip() in text
    frictions = [b for b in blocks(text) if b.get("quantity", "").lower() == "frictioncoefficient"]
    assert sorted(b["locationtype"] for b in frictions) == ["1d", "2d"]


def test_attach_keeps_crlf_line_endings(world, tmp_path):
    fields = tmp_path / "fields"
    lf.write_fields(world["net"], world["params"], fields)
    fm = make_model(tmp_path, world["xy"], eol="\r\n")
    lf.attach_fields(fm, fields)
    for name in ("fieldFile.ini", "DFM.mdu"):
        data = (fm / name).read_bytes()
        assert data.count(b"\r\n") == data.count(b"\n")


def test_attach_accepts_reordered_faces_and_rejects_changed_ones(attached, tmp_path):
    xy = np.asarray(attached["xy"])
    write_net(attached["fm"] / "DFM_net.nc", xy[::-1])
    lf.attach_fields(attached["fm"], attached["fields"])
    moved = xy.copy()
    moved[2, 0] += 0.5
    write_net(attached["fm"] / "DFM_net.nc", moved)
    with pytest.raises(lf.FieldsMismatch):
        lf.attach_fields(attached["fm"], attached["fields"])
    write_net(attached["fm"] / "DFM_net.nc", xy[:-1])
    with pytest.raises(lf.FieldsMismatch):
        lf.attach_fields(attached["fm"], attached["fields"])


def test_failed_attach_leaves_the_model_untouched(attached):
    write_net(attached["fm"] / "DFM_net.nc", np.asarray(attached["xy"])[:-1])
    snap = {f.name: f.read_bytes() for f in attached["fm"].iterdir() if f.is_file()}
    with pytest.raises(lf.FieldsMismatch):
        lf.attach_fields(attached["fm"], attached["fields"])
    assert {f.name: f.read_bytes() for f in attached["fm"].iterdir() if f.is_file()} == snap


@pytest.mark.parametrize("missing", ["fieldFile.ini", "DFM.mdu", "DFM_net.nc"])
def test_attach_reports_missing_model_files(attached, missing):
    (attached["fm"] / missing).unlink()
    with pytest.raises(sc.SrError):
        lf.attach_fields(attached["fm"], attached["fields"])


def test_attach_reports_incomplete_fields(attached):
    (attached["fields"] / "manning.xyz").unlink()
    with pytest.raises(sc.SrError):
        lf.attach_fields(attached["fm"], attached["fields"])


# ---- CLI -----------------------------------------------------------------


@pytest.fixture
def project(tmp_path):
    d = tmp_path / "houston_white_oak_bayou"
    (d / "sr" / "mesh" / "coarse").mkdir(parents=True)
    p = parcels((1, SFR, box(0, 0, 10, 10)), (2, UND, box(20, 0, 30, 10)))
    write_sources(d, p.rename(columns={"id": "HCAD_NUM", "label": "group_dscr"}), roads())
    (d / "sr" / "landuse_params.yaml").write_text(PARAMS_YAML.read_text(encoding="utf-8"), encoding="utf-8")
    (d / "sr" / "config.yaml").write_text("dataset: ..\nparams: landuse_params.yaml\n", encoding="utf-8")
    xy = [[5.0, 5.0], [25.0, 5.0], [100.0, 100.0]]
    write_net(d / "sr" / "mesh" / "coarse" / "mesh2d_net.nc", xy)
    return {"dir": d, "cfg": d / "sr" / "config.yaml", "xy": xy}


def run(project, *args):
    cmd = [sys.executable, "-m", "tool.scripts.landuse_fields", "--config", str(project["cfg"]), *args]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def test_cli_generate_publishes_a_valid_stage_and_skips_when_current(project):
    out = project["dir"] / "sr" / "fields" / "coarse"
    first = run(project, "generate", "--mesh", "coarse")
    assert first.returncode == 0, first.stderr
    assert sorted(f.name for f in out.iterdir()) == ["_SUCCESS.json", "coverage.json", "infiltration.xyz", "manning.xyz"]
    stamp = (out / "_SUCCESS.json").stat().st_mtime_ns
    second = run(project, "generate", "--mesh", "coarse")
    assert second.returncode == 0, second.stderr
    assert (out / "_SUCCESS.json").stat().st_mtime_ns == stamp


def test_cli_generate_rebuilds_when_the_table_changes(project):
    out = project["dir"] / "sr" / "fields" / "coarse"
    run(project, "generate", "--mesh", "coarse")
    before = (out / "infiltration.xyz").read_bytes()
    pfile = project["dir"] / "sr" / "landuse_params.yaml"
    pfile.write_text(pfile.read_text(encoding="utf-8").replace("pervious_rate_mm_h: 2.5", "pervious_rate_mm_h: 3.0"), encoding="utf-8")
    assert run(project, "generate", "--mesh", "coarse").returncode == 0
    assert (out / "infiltration.xyz").read_bytes() != before


def test_cli_generate_fails_on_invalid_table_without_publishing(project):
    pfile = project["dir"] / "sr" / "landuse_params.yaml"
    pfile.write_text(pfile.read_text(encoding="utf-8").replace("pervious_rate_mm_h: 2.5", "pervious_rate_mm_h: 40"), encoding="utf-8")
    res = run(project, "generate", "--mesh", "coarse")
    assert res.returncode == 1 and "error:" in res.stderr
    assert not (project["dir"] / "sr" / "fields" / "coarse").exists()


def test_cli_rejects_unknown_mesh(project):
    assert run(project, "generate", "--mesh", "medium").returncode == 2


def test_cli_attach_uses_published_fields(project, tmp_path):
    assert run(project, "generate", "--mesh", "coarse").returncode == 0
    fm = make_model(tmp_path, project["xy"])
    res = run(project, "attach", "--mesh", "coarse", "--model", str(fm.parent))
    assert res.returncode == 0, res.stderr
    assert (fm / "manning.xyz").read_bytes() == (project["dir"] / "sr" / "fields" / "coarse" / "manning.xyz").read_bytes()
    assert "infiltrationcapacity" in (fm / "fieldFile.ini").read_text(encoding="utf-8").lower()


def test_cli_attach_regenerates_from_the_model_net_on_mismatch(project, tmp_path):
    assert run(project, "generate", "--mesh", "coarse").returncode == 0
    xy = project["xy"][:2] + [[7.0, 7.0]]
    fm = make_model(tmp_path, xy)
    res = run(project, "attach", "--mesh", "coarse", "--model", str(fm.parent))
    assert res.returncode == 0, res.stderr
    got, _ = read_xyz(fm / "manning.xyz")
    np.testing.assert_array_equal(got[:, :2], np.asarray(xy))
    assert got[2, 2] == 0.08
    published, _ = read_xyz(project["dir"] / "sr" / "fields" / "coarse" / "manning.xyz")
    assert published[2, 0] == 100.0


def test_cli_attach_requires_generated_fields(project, tmp_path):
    fm = make_model(tmp_path, project["xy"])
    res = run(project, "attach", "--mesh", "coarse", "--model", str(fm.parent))
    assert res.returncode == 1 and "generate" in res.stderr
