import csv
import hashlib
import json
import re
from datetime import UTC, datetime, timedelta

import pytest
import requests
import yaml
from shapely.geometry import box

from tool.scripts import sr_events as ev
from tool.scripts import sr_precip as precip
from tool.scripts.sr_common import ConfigError, StageError, load_config

H = timedelta(hours=1)
T0 = datetime(2026, 3, 1, tzinfo=UTC)
SCREEN = {"rain": {"dry_hours": 6, "max_storm_h": 3, "wet_mm_h": 0.1, "heavy_mm_h": 10, "extreme_mm_h": 25}}


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def series(vals, start=T0):
    return {start + (i + 1) * H: v for i, v in enumerate(vals)}


def dry(n):
    return [0.0] * n


def find(vals, **kw):
    return ev.windows(series(vals), kw.get("dry_hours", 6), kw.get("wet_mm", 0.1), **{k: v for k, v in kw.items() if k in ("max_hours", "bounds")})


# --- windows -----------------------------------------------------------------

def test_five_dry_hours_stay_in_one_storm():
    [w] = find(dry(6) + [5.0] + dry(5) + [3.0] + dry(6))
    assert w["hourly_mm"] == [5.0, 0, 0, 0, 0, 0, 3.0]
    assert w["start_utc"] == stamp(T0 + 6 * H) and w["end_utc"] == stamp(T0 + 13 * H)
    assert w["duration_s"] == 7 * 3600 and w["total_mm"] == 8.0 and w["peak_mm_h"] == 5.0


def test_six_dry_hours_split_storms():
    found = find(dry(6) + [5.0] + dry(6) + [3.0] + dry(6))
    assert [w["hourly_mm"] for w in found] == [[5.0], [3.0]]


def test_drizzle_below_threshold_counts_as_dry():
    [w] = find(dry(6) + [0.09] + dry(6) + [4.0] + dry(6))
    assert w["hourly_mm"] == [4.0]
    assert find(dry(6) + [0.1] + dry(6))[0]["hourly_mm"] == [0.1]


def test_internal_drizzle_is_kept_as_observed():
    [w] = find(dry(6) + [5.0, 0.05, 6.0] + dry(6))
    assert w["hourly_mm"] == [5.0, 0.05, 6.0]


def test_unknown_hour_in_separation_rejects_with_reason():
    vals = dry(6) + [5.0] + dry(6)
    vals[3] = None
    scan = ev.scan(series(vals), 6, 0.1)
    assert scan.windows == [] and "incomplete_separation" in scan.rejected[0]["reasons"]


def test_unknown_hour_inside_storm_rejects():
    scan = ev.scan(series(dry(6) + [5.0, None, 5.0] + dry(6)), 6, 0.1)
    assert scan.windows == [] and "unknown_hour" in scan.rejected[0]["reasons"]


def test_missing_hours_are_unknown_not_dry():
    data = series(dry(6) + [5.0] + dry(6))
    del data[T0 + 10 * H]
    assert ev.windows(data, 6, 0.1) == []


def test_series_edge_without_buffer_rejects():
    scan = ev.scan(series(dry(3) + [5.0] + dry(6)), 6, 0.1)
    assert scan.windows == [] and "incomplete_separation" in scan.rejected[0]["reasons"]


def test_storm_crossing_study_limits_rejects():
    vals = dry(6) + [5.0, 5.0] + dry(6)
    limits = (T0 + 7 * H, T0 + 20 * H)
    scan = ev.scan(series(vals), 6, 0.1, bounds=limits)
    assert scan.windows == [] and "outside_study_limits" in scan.rejected[0]["reasons"]
    assert ev.windows(series(vals), 6, 0.1, bounds=(T0 + 6 * H, T0 + 8 * H))


def test_four_hour_storm_rejected_not_truncated():
    vals = dry(6) + [4.0] * 4 + dry(6)
    scan = ev.scan(series(vals), 6, 0.1, max_hours=3)
    assert scan.windows == [] and "too_long" in scan.rejected[0]["reasons"]
    assert len(ev.windows(series(dry(6) + [4.0] * 3 + dry(6)), 6, 0.1, max_hours=3)) == 1


def test_one_hour_event_ending_at_midnight_and_crossing_midnight():
    vals = dry(24 + 6) + [7.0] + dry(6)
    [w] = ev.windows(series(vals), 6, 0.1)
    assert w["start_utc"] == "2026-03-02T06:00:00Z" and w["end_utc"] == "2026-03-02T07:00:00Z"
    vals = dry(22) + [3.0, 3.0, 3.0] + dry(6)
    [w] = ev.windows(series(vals), 6, 0.1)
    assert w["start_utc"] == "2026-03-01T22:00:00Z" and w["end_utc"] == "2026-03-02T01:00:00Z"
    vals = dry(6 + 17) + [3.0] + dry(6)
    [w] = ev.windows(series(vals), 6, 0.1)
    assert w["end_utc"] == "2026-03-02T00:00:00Z"


# --- select ------------------------------------------------------------------

def cand(start_h, vals):
    start = T0 + start_h * H
    return {
        "start_utc": stamp(start), "end_utc": stamp(start + len(vals) * H), "duration_s": len(vals) * 3600,
        "hourly_mm": vals, "total_mm": sum(vals), "peak_mm_h": max(vals),
    }


def test_select_ranks_by_total_then_peak_then_time():
    cs = [cand(100, [5.0, 5.0]), cand(50, [10.0]), cand(10, [10.0]), cand(200, [4.0, 4.0, 2.0]), cand(300, [30.0])]
    ranked = ev.select(cs, SCREEN)
    assert [c["start_utc"] for c in ranked] == [stamp(T0 + h * H) for h in (300, 10, 50, 100, 200)]
    assert [c["rank"] for c in ranked] == [1, 2, 3, 4, 5]
    assert ranked[0]["intensity_class"] == "extreme" and ranked[1]["intensity_class"] == "heavy"
    assert ranked[-1]["intensity_class"] == "moderate"
    assert ranked[0]["storm_id"] == "storm_20260313T1200Z"


def test_select_is_independent_of_input_order():
    cs = [cand(h, [float(h % 7 + 1)]) for h in range(0, 200, 10)]
    assert ev.select(cs, SCREEN) == ev.select(list(reversed(cs)), SCREEN)


def test_select_drops_duplicates_overlaps_and_long_storms():
    cs = [cand(10, [9.0, 9.0]), cand(10, [9.0, 9.0]), cand(11, [8.0, 8.0]), cand(30, [1.0] * 4), cand(40, [2.0])]
    ranked = ev.select(cs, SCREEN)
    assert [c["start_utc"] for c in ranked] == [stamp(T0 + 10 * H), stamp(T0 + 40 * H)]


# --- MRMS resolution -----------------------------------------------------------

def mrms_rows(start, values, stage4=None):
    calls = []

    def read(source, end):
        calls.append((source, end))
        v = (values if source == "mrms" else stage4)[round((end - start) / H) - 1]
        if isinstance(v, str):
            return {"end_utc": stamp(end), "mm": None, "coverage": None, "status": v, "source_url": "u", "sha256": None, "error": "boom"}
        return {"end_utc": stamp(end), "mm": v, "coverage": 1.0, "status": "ok", "source_url": "u", "sha256": "ab", "error": None}

    read.calls = calls
    return read


def test_resolve_prefers_mrms_and_trims_dry_edges():
    c = cand(10, [4.0, 6.0, 5.0, 3.0])
    c["duration_s"] = 4 * 3600
    start = T0 + 10 * H
    out = ev.resolve_window(c, mrms_rows(start, [0.0, 12.0, 0.05, 8.0]), 0.1)
    assert out["outcome"] == "accepted" and out["source"] == "mrms" and out["fallback_reason"] is None
    assert out["hourly_mm"] == [12.0, 0.05, 8.0]
    assert out["start_utc"] == stamp(start + H) and out["end_utc"] == stamp(start + 4 * H)
    assert len(out["mrms_rows"]) == 4


def test_resolve_trims_trailing_dry_and_one_hour_remains():
    c = cand(10, [4.0, 6.0])
    out = ev.resolve_window(c, mrms_rows(T0 + 10 * H, [9.0, 0.0]), 0.1)
    assert out["hourly_mm"] == [9.0] and out["end_utc"] == stamp(T0 + 11 * H)


def test_resolve_rejects_dry_or_subthreshold_mrms():
    c = cand(10, [4.0, 6.0])
    for vals in ([0.0, 0.0], [0.05, 0.09]):
        out = ev.resolve_window(c, mrms_rows(T0 + 10 * H, vals), 0.1)
        assert out["outcome"] == "rejected" and "mrms" in out["reason"]


@pytest.mark.parametrize("bad", ["unavailable", "invalid", "partial"])
def test_resolve_falls_back_to_complete_stage4_window(bad):
    c = cand(10, [4.0, 0.5, 6.0])
    read = mrms_rows(T0 + 10 * H, [9.0, bad, 1.0], stage4=[4.0, 0.5, 6.0])
    out = ev.resolve_window(c, read, 0.1)
    assert out["outcome"] == "accepted" and out["source"] == "stage4"
    assert out["hourly_mm"] == [4.0, 0.5, 6.0] and out["start_utc"] == c["start_utc"]
    assert bad in out["fallback_reason"] and "2026-03-01T12:00:00Z" in out["fallback_reason"]


def test_resolve_does_not_ask_stage4_when_mrms_is_complete():
    read = mrms_rows(T0 + 10 * H, [9.0, 3.0], stage4=[1.0, 1.0])
    out = ev.resolve_window(cand(10, [4.0, 6.0]), read, 0.1)
    assert out["source"] == "mrms" and out["stage4_rows"] == [] and {s for s, _ in read.calls} == {"mrms"}


def test_resolve_fallback_stage4_is_trimmed_and_rejected_when_dry_or_incomplete():
    start = T0 + 10 * H
    out = ev.resolve_window(cand(10, [4.0, 6.0, 5.0]), mrms_rows(start, ["unavailable", 1.0, 1.0], stage4=[0.0, 7.0, 0.0]), 0.1)
    assert out["source"] == "stage4" and out["hourly_mm"] == [7.0] and out["start_utc"] == stamp(start + H)
    dry = ev.resolve_window(cand(10, [4.0, 6.0]), mrms_rows(start, ["invalid", 1.0], stage4=[0.0, 0.05]), 0.1)
    assert dry["outcome"] == "rejected" and "stage4" in dry["reason"]
    both = ev.resolve_window(cand(10, [4.0, 6.0]), mrms_rows(start, ["invalid", 1.0], stage4=[5.0, "unavailable"]), 0.1)
    assert both["outcome"] == "rejected" and "incomplete" in both["reason"]


# --- Atlas 14 ------------------------------------------------------------------

PFDS = """Point precipitation frequency estimates (millimeters)
NOAA Atlas 14 Volume 11 Version 2
Data type: Precipitation depth
Time series type: Partial duration
Project area: Texas
Location name (ESRI Maps): None
Station Name: None
Latitude: 29.83887 Degree
Longitude: -95.53678 Degree
Elevation (USGS): None None


PRECIPITATION FREQUENCY ESTIMATES
by duration for ARI (years):, 1,2,5,10,25,50,100,200,500,1000
5-min:, 13,15,18,21,25,28,31,35,39,43
60-min:, 48,56,70,81,96,107,120,134,156,174
2-hr:, 58,70,89,106,131,150,172,199,239,275
3-hr:, 63,79,102,123,155,181,211,248,305,354
24-hr:, 95,127,172,217,287,351,424,507,629,731

Date/time (GMT):  Sat Dec 19 05:07:09 2026
"""
RPS = (10, 25, 50, 100, 200, 500)


def atlas_csv(path, mutate=None):
    depth = {1: [81, 96, 107, 120, 134, 156], 2: [106, 131, 150, 172, 199, 239], 3: [123, 155, 181, 211, 248, 305]}
    rows = [(d, rp, depth[d][i]) for d in (1, 2, 3) for i, rp in enumerate(RPS)]
    if mutate:
        rows = mutate(rows)
    path.write_text("duration_h,return_period_y,depth_mm\n" + "".join(f"{d},{r},{x}\n" for d, r, x in rows), encoding="utf-8")
    return path


def test_parse_pfds_export_extracts_the_validated_table():
    meta, rows = ev.parse_pfds(PFDS)
    assert meta["units"] == "millimeters" and meta["version"] == "NOAA Atlas 14 Volume 11 Version 2"
    assert meta["series"] == "Partial duration" and meta["latitude"] == 29.83887 and meta["longitude"] == -95.53678
    assert (1, 100, 120.0) in rows and (3, 500, 305.0) in rows and (2, 10, 106.0) in rows
    assert all(d in (1, 2, 3) for d, _, _ in rows)


def test_parse_pfds_converts_inches():
    meta, rows = ev.parse_pfds(PFDS.replace("(millimeters)", "(inches)").replace("60-min:, 48", "60-min:, 2"))
    assert meta["units"] == "inches" and (1, 1, 50.8) in rows


def test_parse_pfds_rejects_html_and_missing_rows():
    with pytest.raises(StageError, match="PFDS"):
        ev.parse_pfds("<html>Service unavailable</html>")
    with pytest.raises(StageError, match="3-hr"):
        ev.parse_pfds(PFDS.replace("3-hr:", "9-hr:"))


def test_read_atlas14_validates_table(tmp_path):
    table = ev.read_atlas14(atlas_csv(tmp_path / "a.csv"), (1, 2, 3), RPS)
    assert table[(1, 100)] == 120.0 and len(table) == 18
    bad = {
        "missing row": lambda rows: rows[:-1],
        "duplicate": lambda rows: rows + [rows[0]],
        "non-positive": lambda rows: [(d, r, 0) if (d, r) == (1, 10) else (d, r, x) for d, r, x in rows],
        "not increasing": lambda rows: [(d, r, 1) if (d, r) == (2, 500) else (d, r, x) for d, r, x in rows],
        "duration order": lambda rows: [(d, r, x) if d != 2 else (d, r, 5) for d, r, x in rows],
    }
    for name, mutate in bad.items():
        with pytest.raises(StageError):
            ev.read_atlas14(atlas_csv(tmp_path / "b.csv", mutate), (1, 2, 3), RPS)


def test_read_atlas14_rejects_wrong_header(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("d,rp,mm\n1,10,81\n", encoding="utf-8")
    with pytest.raises(StageError, match="header"):
        ev.read_atlas14(p, (1,), (10,))


def test_fetch_pfds_uses_one_request_and_rejects_html(monkeypatch):
    calls = []

    class Resp:
        status_code = 200
        headers = {}

        def __init__(self, body):
            self.content = body

    def get(url, timeout):
        calls.append(url)
        return Resp(PFDS.encode())

    monkeypatch.setattr(requests, "get", get)
    cfg = {"rain": {"atlas14_centroid": {"lat": 29.83887, "lon": -95.53678}, "retries": 0, "rate_limit_per_s": 1000}}
    assert ev.fetch_pfds(cfg) == PFDS.encode()
    assert len(calls) == 1 and "lat=29.83887" in calls[0] and "lon=-95.53678" in calls[0]
    assert "units=metric" in calls[0] and "series=pds" in calls[0] and "fe_text_mean.csv" in calls[0]


# --- event assembly, BC and splits ----------------------------------------------

def make(i, cls="heavy", synthetic=False, group=None, start=None):
    mm = {"moderate": 4.0, "heavy": 12.0, "extreme": 30.0}[cls]
    return {
        "id": f"{'syn' if synthetic else 'obs'}_{i:03d}", "storm_id": group or f"storm_{i:03d}", "intensity_class": cls,
        "synthetic": synthetic, "start_utc": stamp(start or T0 + i * 24 * H), "hourly_mm": [mm],
    }


def mixed(n=50):
    classes = ["extreme"] * 8 + ["heavy"] * 20 + ["moderate"] * 22
    return [make(i, classes[i % 50], synthetic=i >= n - 6) for i in range(n)]


def test_split_50_gives_30_12_8_with_disjoint_storms():
    events = mixed()
    split = ev.split_events(events, 42, {"train": 30, "val": 12, "test": 8})
    counts = {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")}
    assert counts == {"train": 30, "val": 12, "test": 8}
    groups = {}
    for e in events:
        groups.setdefault(e["storm_id"], set()).add(split[e["id"]])
    assert all(len(v) == 1 for v in groups.values())


def test_split_is_stratified_and_holds_out_observed_storms():
    events = mixed()
    split = ev.split_events(events, 42, {"train": 30, "val": 12, "test": 8})
    by_id = {e["id"]: e for e in events}
    assert all(not by_id[i]["synthetic"] for i, s in split.items() if s in ("val", "test"))
    test_classes = sorted(by_id[i]["intensity_class"] for i, s in split.items() if s == "test")
    assert test_classes == ["extreme"] + ["heavy"] * 3 + ["moderate"] * 4


def test_split_is_deterministic_and_order_independent_but_seed_sensitive():
    events = mixed()
    quotas = {"train": 30, "val": 12, "test": 8}
    a = ev.split_events(events, 42, quotas)
    assert a == ev.split_events(list(reversed(events)), 42, quotas)
    assert a != ev.split_events(events, 43, quotas)


def test_split_never_breaks_a_group_and_reports_actual_counts():
    events = [make(i, "heavy", group="big" if i < 3 else None) for i in range(10)]
    split = ev.split_events(events, 1, {"train": 6, "val": 2, "test": 2})
    assert len({split[f"obs_{i:03d}"] for i in range(3)}) == 1


@pytest.mark.parametrize("n,expected", [(20, {"train": 12, "val": 5, "test": 3}), (7, {"train": 4, "val": 2, "test": 1}), (1, {"train": 1, "val": 0, "test": 0})])
def test_split_fewer_events_uses_largest_remainders(n, expected):
    events = [make(i, ["heavy", "moderate"][i % 2]) for i in range(n)]
    split = ev.split_events(events, 5, {"train": 30, "val": 12, "test": 8})
    assert {s: sum(v == s for v in split.values()) for s in expected} == expected


def test_split_report_flags_infeasible_strata():
    events = [make(i, "extreme") for i in range(2)] + [make(i, "moderate") for i in range(2, 12)]
    quotas = {"train": 6, "val": 3, "test": 3}
    split = ev.split_events(events, 3, quotas)
    rep = ev.split_report(events, split, quotas)
    assert rep["actual"] == {"train": 6, "val": 3, "test": 3}
    assert isinstance(rep["infeasible"], list)


def parse_bc(path):
    text = path.read_text(encoding="utf-8")
    units = re.findall(r"^unit\s*=\s*(.+)$", text, re.M)
    rows = [tuple(map(float, ln.split())) for ln in text.splitlines() if re.fullmatch(r"[\d.eE+-]+\s+[\d.eE+-]+", ln.strip())]
    key = dict(re.findall(r"^(\w+)\s*=\s*(.+)$", text, re.M))
    return units, rows, key


@pytest.mark.parametrize("start,hours", [("2026-03-08T18:00:00Z", [24.0, 10.0]), ("2026-03-08T23:00:00Z", [3.0, 0.0, 7.5]), ("2026-03-08T00:00:00Z", [1.0])])
def test_write_bc_round_trip_matches_contract(tmp_path, start, hours):
    event = {"id": "obs_x", "start_utc": start, "duration_s": 3600 * len(hours), "hourly_mm": hours, "total_mm": sum(hours)}
    path = tmp_path / "x.bc"
    ev.write_bc(event, path)
    units, rows, key = parse_bc(path)
    day = start[:10]
    assert units == [f"seconds since {day} 00:00:00", "mm day-1"] and key["timeInterpolation"] == "block-To"
    assert key["name"] == "global" and key["function"] == "timeseries"
    t0 = int(start[11:13]) * 3600
    assert rows[0] == (t0, hours[0] * 24) and rows[-1][0] == t0 + 3600 * len(hours)
    times = [r[0] for r in rows]
    assert times == sorted(set(times))
    assert [r[1] for r in rows[1:]] == [h * 24 for h in hours]
    integral = sum(rows[i][1] * (rows[i][0] - rows[i - 1][0]) / 86400 for i in range(1, len(rows)))
    assert abs(integral - sum(hours)) < 1e-9


def test_write_bc_is_read_by_hydrolib_as_the_rainfall_forcing(tmp_path):
    bc = pytest.importorskip("hydrolib.core.dflowfm.bc.models")
    event = {"id": "obs_x", "start_utc": "2026-03-08T23:00:00Z", "duration_s": 10800, "hourly_mm": [3.0, 0.0, 7.5]}
    path = tmp_path / "x.bc"
    ev.write_bc(event, path)
    forcing = bc.ForcingModel(path).forcing[0]
    assert (forcing.name, forcing.function, forcing.timeinterpolation) == ("global", "timeseries", "block-To")
    assert [(q.quantity, q.unit) for q in forcing.quantityunitpair] == [("time", "seconds since 2026-03-08 00:00:00"), ("rainfall", "mm day-1")]
    assert forcing.datablock == [[82800.0, 72.0], [86400.0, 72.0], [90000.0, 0.0], [93600.0, 180.0]]


def test_write_bc_is_idempotent_and_rejects_bad_events(tmp_path):
    event = {"id": "obs_x", "start_utc": "2026-03-08T18:00:00Z", "duration_s": 3600, "hourly_mm": [2.0]}
    path = tmp_path / "x.bc"
    ev.write_bc(event, path)
    mtime = path.stat().st_mtime_ns
    ev.write_bc(event, path)
    assert path.stat().st_mtime_ns == mtime
    with pytest.raises(StageError):
        ev.write_bc(dict(event, hourly_mm=[2.0, 1.0]), tmp_path / "y.bc")
    with pytest.raises(StageError):
        ev.write_bc(dict(event, hourly_mm=[-1.0]), tmp_path / "y.bc")
    assert not (tmp_path / "y.bc").exists()


# --- end to end ------------------------------------------------------------------

CONFIG = """dataset: ..
seed: 7
dt_s: 900
max_duration_s: 10800
rain:
  start: "2026-03-01"
  end_exclusive: "2026-04-10"
  dry_hours: 6
  max_storm_h: 3
  wet_mm_h: 0.1
  heavy_mm_h: 10
  extreme_mm_h: 25
  coverage_min: 0.99
  retries: 0
  atlas14_centroid: {lat: 29.83887, lon: -95.53678}
  split_counts: {train: 3, val: 1, test: 1}
  synthetic: {enabled: true, durations_h: [1, 2, 3], return_periods_y: [10, 25, 50, 100, 200, 500]}
"""
STORMS = {  # start hour offset -> stage4 hourly values
    3 * 24 + 18: [24.0, 10.0],
    8 * 24 + 23: [12.0, 6.0, 2.0],
    15 * 24 + 5: [3.0],
    20 * 24 + 12: [8.0, 8.0, 8.0, 8.0],
    25 * 24 + 2: [15.0, 1.0],
    30 * 24 + 10: [5.0, 5.0],
}
MRMS_BY_START = {
    "2026-03-04T18:00:00Z": [26.0, 12.0],
    "2026-03-09T23:00:00Z": [0.0, 14.0, 7.0],
    "2026-03-26T02:00:00Z": [0.0, 0.0],
    "2026-03-31T10:00:00Z": [5.5, 4.5],
}


def row(end, mm, status="ok"):
    return {"end_utc": stamp(end), "mm": mm, "coverage": 1.0, "status": status, "source_url": f"http://x/{stamp(end)}", "sha256": "cd", "error": None}


def storm_values(storms=STORMS):
    vals = {}
    for off, vs in storms.items():
        for i, v in enumerate(vs):
            vals[T0 + (off + i + 1) * H] = v
    return vals


def build_stage4(dataset, gaps=(), source="stage4", vals=None, only=None):
    start, stop, buf = datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 4, 10, tzinfo=UTC), 6
    vals = storm_values() if vals is None else vals
    first, last = start - buf * H + H, stop + buf * H
    folder = dataset / "sr" / "rain" / source
    folder.mkdir(parents=True)
    (dataset / "wob_regions.gpkg").touch()
    cfg = load_config(dataset / "sr" / "config.yaml")
    key = precip._source_fingerprint(cfg, source)
    rows, end = {}, first
    while end <= last:
        r = row(end, vals.get(end, 0.0))
        if end in gaps:
            r = row(end, None, "unavailable")
        if only is None or end in only:
            rows.setdefault(end.strftime("%Y-%m"), []).append(r)
        end += H
    months = {}
    for month, rs in rows.items():
        precip._publish_month(folder / f"{month}.csv", rs, key)
        months[month] = {"counts": {}, "gaps": {}}
    precip._write_report(folder.parent / "coverage.json", source, {
        "fingerprint": key, "requested_start_utc": stamp(start), "requested_end_utc": stamp(stop),
        "buffer_hours": buf, "months": months,
    })


@pytest.fixture
def pipeline(dataset, make_config, monkeypatch):
    cfg = make_config(CONFIG)
    build_stage4(dataset)
    monkeypatch.setattr(precip, "load_roi", lambda path, layer: box(0, 0, 1, 1))

    def fake_read(source, end_utc, cfg, polygon, weights):
        assert source == "mrms"
        end = precip._utc_hour(end_utc)
        if stamp(end) == "2026-03-16T06:00:00Z":
            return {**row(end, None, "unavailable"), "error": "HTTP 404"}
        for start, vals in MRMS_BY_START.items():
            s = precip._utc_hour(start)
            if s < end <= s + len(vals) * H:
                return row(end, vals[round((end - s) / H) - 1])
        return row(end, 0.0)

    monkeypatch.setattr(precip, "read_hour", fake_read)
    atlas_csv(dataset / "sr" / "rain" / "atlas14.csv")
    return cfg


def run(cfg, *args):
    return ev.main(["--config", str(cfg), *args])


def build_all(cfg):
    for cmd in ("select", "resolve", "publish", "verify"):
        assert run(cfg, cmd) == 0, cmd


def rain_dir(dataset):
    return dataset / "sr" / "rain"


def snapshot(root):
    return {str(p): p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_select_writes_ranked_candidates_with_audit_reasons(pipeline, dataset):
    assert run(pipeline, "select") == 0
    with (rain_dir(dataset) / "candidates.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ranked = [r for r in rows if r["eligible"] == "true"]
    assert [r["total_mm"] for r in ranked] == ["34.0", "20.0", "16.0", "10.0", "3.0"]
    assert [r["rank"] for r in ranked] == ["1", "2", "3", "4", "5"]
    long = [r for r in rows if r["eligible"] == "false"]
    assert len(long) == 1 and "too_long" in long[0]["reasons"]
    sel = json.loads((rain_dir(dataset) / "selected.json").read_text(encoding="utf-8"))
    assert sel["counts"]["eligible"] == 5 and sel["counts"]["rejected"] == {"too_long": 1}
    first = sel["ranked"][0]
    assert first["observations"]["stage4"][0]["sha256"] == "cd" and first["observations"]["mrms"] == [None, None]
    assert first["sources"] == ["stage4", "stage4"] and sel["sensitivity"]
    assert not (rain_dir(dataset) / "resolved").exists()
    assert sel["screening"]["min_class"] == "moderate"


@pytest.mark.parametrize("min_class, expected", [("heavy", ["heavy", "extreme"]), ("extreme", ["extreme"])])
def test_min_class_ranks_qualified_storms_and_audits_exclusions(dataset, make_config, min_class, expected):
    cfg = make_config(CONFIG.replace("rain:\n", f"rain:\n  min_class: {min_class}\n"))
    build_stage4(dataset, vals=storm_values({24: [9.0] * 3, 48: [10.0] * 3, 72: [25.0]}))
    assert run(cfg, "select") == 0
    rain = rain_dir(dataset)
    selected = json.loads((rain / "selected.json").read_text(encoding="utf-8"))
    assert selected["screening"]["min_class"] == min_class
    assert [c["intensity_class"] for c in selected["ranked"]] == expected
    assert [c["rank"] for c in selected["ranked"]] == list(range(1, len(expected) + 1))
    assert selected["counts"]["rejected"] == {"below_min_class": 3 - len(expected)}
    with (rain / "candidates.csv").open(newline="", encoding="utf-8") as f:
        excluded = [r for r in csv.DictReader(f) if r["eligible"] == "false"]
    assert sorted(r["intensity_class"] for r in excluded) == sorted({"moderate", "heavy", "extreme"} - set(expected))
    assert all(r["reasons"] == "below_min_class" and not r["rank"] for r in excluded)


@pytest.mark.parametrize("invalid", ["light", None, ["heavy"]])
def test_select_rejects_invalid_min_class(invalid):
    with pytest.raises(ConfigError, match=r"rain\.min_class"):
        ev.select([], {"rain": {"min_class": invalid}})


def test_publish_all_atlas_designs_after_21_observed(dataset, make_config, monkeypatch):
    counts = {"train": 24, "val": 9, "test": 6}
    cfg = make_config(CONFIG.replace("rain:\n", "rain:\n  min_class: heavy\n").replace(
        "{train: 3, val: 1, test: 1}", "{train: 24, val: 9, test: 6}",
    ))
    storms = {24 * day: [25.0 if day <= 5 else 10.0] for day in range(1, 22)}
    vals = storm_values({**storms, 22 * 24: [9.0] * 3})
    build_stage4(dataset, vals=vals)
    monkeypatch.setattr(precip, "load_roi", lambda path, layer: box(0, 0, 1, 1))

    def fake_read(source, end_utc, cfg, polygon, weights):
        end = precip._utc_hour(end_utc)
        assert end <= T0 + 21 * 24 * H + H
        return row(end, vals[end])

    monkeypatch.setattr(precip, "read_hour", fake_read)
    rain = rain_dir(dataset)
    atlas_csv(rain / "atlas14.csv")
    build_all(cfg)
    doc = yaml.safe_load((rain / "events.yaml").read_text(encoding="utf-8"))
    assert len(doc["events"]) == 39 and doc["split_counts"] == counts
    observed = [e for e in doc["events"] if not e["synthetic"]]
    assert len(observed) == 21 and all(e["source"] == "mrms" for e in observed)
    designs = [e for e in doc["events"] if e["synthetic"]]
    assert {(e["duration_s"] // 3600, e["return_period_y"]) for e in designs} == {
        (d, rp) for d in (1, 2, 3) for rp in RPS
    }
    report = json.loads((rain / "catalogue_report.json").read_text(encoding="utf-8"))
    assert report["shortfall"]["missing"] == 0


def test_resolve_rejects_downgraded_fallback_and_continues(pipeline, dataset, monkeypatch):
    pipeline.write_text(CONFIG.replace("rain:\n", "rain:\n  min_class: heavy\n").replace(
        "{train: 3, val: 1, test: 1}", "{train: 1, val: 0, test: 0}",
    ), encoding="utf-8")
    assert run(pipeline, "select") == 0
    first, second = json.loads((rain_dir(dataset) / "selected.json").read_text(encoding="utf-8"))["ranked"][:2]
    resolve_window = ev.resolve_window

    def resolve(candidate, read, wet_mm):
        if candidate["rank"] == first["rank"]:
            def read_with_downgrade(source, end):
                original = read(source, end)
                if source == "stage4":
                    return {**original, "mm": 8.0}
                return {**original, "mm": None, "status": "unavailable", "error": "HTTP 404"}
            return resolve_window(candidate, read_with_downgrade, wet_mm)
        return resolve_window(candidate, read, wet_mm)

    monkeypatch.setattr(ev, "resolve_window", resolve)
    for cmd in ("resolve", "publish", "verify"):
        assert run(pipeline, cmd) == 0
    rain = rain_dir(dataset)
    resolved = json.loads((rain / "resolved" / "resolved.json").read_text(encoding="utf-8"))
    rejected, accepted = resolved["outcomes"]
    assert rejected["outcome"] == "rejected" and rejected["reason"] == "below_min_class_after_resolve"
    assert accepted["storm_id"] == second["storm_id"] and resolved["accepted"] == 1
    published = yaml.safe_load((rain / "events.yaml").read_text(encoding="utf-8"))
    assert [e["storm_id"] for e in published["events"]] == [second["storm_id"]]


@pytest.mark.parametrize("change", ["min_class: heavy", "heavy_mm_h: 11", "extreme_mm_h: 26",
                                    "wet_mm_h: 0.2", "dry_hours: 5", "max_storm_h: 2"])
def test_resolve_and_publish_reject_stale_screening(pipeline, capsys, change):
    for cmd in ("select", "resolve"):
        assert run(pipeline, cmd) == 0
    name = change.split(":")[0]
    updated = re.sub(rf"^  {name}: .*\n", "", CONFIG, flags=re.MULTILINE)
    pipeline.write_text(updated.replace("rain:\n", f"rain:\n  {change}\n"), encoding="utf-8")
    capsys.readouterr()
    for cmd in ("resolve", "publish"):
        assert run(pipeline, cmd) == 1
        assert "rerun sr_events select" in capsys.readouterr().err


def test_merged_series_prefers_mrms_and_fills_gaps_with_stage4(dataset, make_config, monkeypatch):
    cfg = make_config(CONFIG)
    mrms_vals = storm_values({3 * 24 + 18: [30.0, 11.0], 8 * 24 + 23: [13.0, 7.0, 3.0]})
    gap = T0 + (8 * 24 + 24) * H
    build_stage4(dataset)
    build_stage4(dataset, source="mrms", vals=mrms_vals, only=set(mrms_vals) - {gap})
    live = []

    def fake_read(source, end_utc, cfg, polygon, weights):
        live.append((source, end_utc))
        assert source == "mrms"
        return {**row(precip._utc_hour(end_utc), None, "unavailable"), "error": "HTTP 404"}

    monkeypatch.setattr(precip, "load_roi", lambda path, layer: box(0, 0, 1, 1))
    monkeypatch.setattr(precip, "read_hour", fake_read)
    assert run(cfg, "select") == 0
    selected = json.loads((rain_dir(dataset) / "selected.json").read_text(encoding="utf-8"))
    first, second = selected["ranked"][:2]
    assert first["sources"] == ["mrms", "mrms"] and first["hourly_mm"] == [30.0, 11.0]
    assert second["sources"] == ["stage4", "mrms", "mrms"] and second["hourly_mm"] == [12.0, 7.0, 3.0]
    assert first["observations"]["stage4"][0]["mm"] == 24.0
    assert run(cfg, "resolve") == 0 and run(cfg, "publish") == 0
    outcomes = {o["storm_id"]: o for o in json.loads((dataset / "sr" / "rain" / "resolved" / "resolved.json").read_text(encoding="utf-8"))["outcomes"]}
    first, second = outcomes["storm_20260304T1800Z"], outcomes["storm_20260309T2300Z"]
    assert first["source"] == "mrms" and first["hourly_mm"] == [30.0, 11.0] and first["stage4_rows"] == []
    assert second["source"] == "stage4" and second["hourly_mm"] == [12.0, 6.0, 2.0] and "HTTP 404" in second["fallback_reason"]
    assert [src for src, end in live if end == precip._utc_hour("2026-03-04T19:00:00Z")] == []
    prov = json.loads((rain_dir(dataset) / "provenance" / "obs_20260309T2300Z.json").read_text(encoding="utf-8"))
    assert prov["selection"]["catalogue_sources"] == ["stage4", "mrms", "mrms"]


def test_select_refuses_a_broad_stage4_outage(dataset, make_config, capsys):
    cfg = make_config(CONFIG)
    build_stage4(dataset, gaps=[T0 + h * H for h in range(1, 400)])
    assert run(cfg, "select") == 1
    assert "outage" in capsys.readouterr().err


def test_full_pipeline_publishes_a_verified_catalogue(pipeline, dataset):
    build_all(pipeline)
    rain = rain_dir(dataset)
    doc = yaml.safe_load((rain / "events.yaml").read_text(encoding="utf-8"))
    assert {k: doc[k] for k in ("version", "domain", "crs", "dt_s", "seed", "landuse_calibrated")} == {
        "version": 1, "domain": "sub1", "crs": "EPSG:32140", "dt_s": 900, "seed": 7, "landuse_calibrated": False,
    }
    events = {e["id"]: e for e in doc["events"]}
    assert doc["split_counts"] == {"train": 3, "val": 1, "test": 1} and len(events) == 5
    mr = events["obs_20260310T0000Z"]
    assert mr["source"] == "mrms" and mr["hourly_mm"] == [14.0, 7.0] and mr["storm_id"] == "storm_20260309T2300Z"
    assert mr["duration_s"] == 7200 and mr["end_utc"] == "2026-03-10T02:00:00Z" and mr["total_mm"] == 21.0
    fb = events["obs_20260316T0500Z"]
    assert fb["source"] == "stage4" and "HTTP 404" in fb["fallback_reason"] and fb["synthetic"] is False
    assert "obs_20260326T0200Z" not in events and "obs_20260326T0300Z" not in events
    syn = [e for e in events.values() if e["synthetic"]]
    assert len(syn) == 1 and syn[0]["source"] == "atlas14" and syn[0]["return_period_y"] in RPS and syn[0]["split"] == "train"
    assert syn[0]["fallback_reason"] is None and syn[0]["total_mm"] > 80
    for e in events.values():
        assert e["bc_sha256"] == hashlib.sha256((dataset / "sr" / e["bc"]).read_bytes()).hexdigest()
        prov = json.loads((dataset / "sr" / e["provenance"]).read_text(encoding="utf-8"))
        assert prov["id"] == e["id"] and prov["source"] == e["source"]
    assert {e["split"] for e in events.values()} == {"train", "val", "test"}
    storms = {}
    for e in events.values():
        storms.setdefault(e["storm_id"], set()).add(e["split"])
    assert all(len(v) == 1 for v in storms.values())
    rep = json.loads((rain / "catalogue_report.json").read_text(encoding="utf-8"))
    assert rep["shortfall"]["real"] == 4 and rep["shortfall"]["synthetic"] == 1 and rep["shortfall"]["missing"] == 0


def test_repeat_run_changes_no_file_and_rebuild_is_byte_identical(pipeline, dataset):
    build_all(pipeline)
    rain = rain_dir(dataset)
    before = snapshot(rain)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in rain.glob("*") if p.is_file()}
    build_all(pipeline)
    assert snapshot(rain) == before
    for name in ("events.yaml", "catalogue_report.json"):
        (rain / name).unlink()
    for p in rain.glob("*.bc"):
        p.unlink()
    assert run(pipeline, "publish") == 0
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in rain.glob("*") if p.is_file()} == hashes


def test_shortfall_without_atlas_table_fails_and_disabled_synthetic_publishes_fewer(pipeline, dataset, make_config):
    (rain_dir(dataset) / "atlas14.csv").unlink()
    assert run(pipeline, "select") == 0 and run(pipeline, "resolve") == 0
    assert run(pipeline, "publish") == 1
    make_config(CONFIG.replace("enabled: true", "enabled: false"))
    assert run(pipeline, "publish") == 0
    doc = yaml.safe_load((rain_dir(dataset) / "events.yaml").read_text(encoding="utf-8"))
    assert len(doc["events"]) == 4 and sum(doc["split_counts"].values()) == 4
    rep = json.loads((rain_dir(dataset) / "catalogue_report.json").read_text(encoding="utf-8"))
    assert rep["shortfall"]["missing"] == 1


def test_synthetic_pool_exhaustion_keeps_fewer_events(pipeline, dataset, make_config):
    make_config(CONFIG.replace("{train: 3, val: 1, test: 1}", "{train: 30, val: 12, test: 8}"))
    build_all(pipeline)
    doc = yaml.safe_load((rain_dir(dataset) / "events.yaml").read_text(encoding="utf-8"))
    assert len(doc["events"]) == 4 + 18
    rep = json.loads((rain_dir(dataset) / "catalogue_report.json").read_text(encoding="utf-8"))
    assert rep["shortfall"] == {"target": 50, "real": 4, "synthetic": 18, "missing": 28}
    epochs = [e["start_utc"] for e in doc["events"] if e["synthetic"]]
    assert len(set(epochs)) == 18
    by_duration = {}
    for e in doc["events"]:
        if e["synthetic"]:
            by_duration.setdefault(e["duration_s"], set()).add((e["storm_id"], e["split"]))
    assert all(len(v) == 1 for v in by_duration.values()), "siblings of one design family must share a split"


def test_verify_rejects_tampering(pipeline, dataset):
    build_all(pipeline)
    rain = rain_dir(dataset)
    doc = yaml.safe_load((rain / "events.yaml").read_text(encoding="utf-8"))
    bc = rain / (next(e["id"] for e in doc["events"] if e["source"] == "mrms") + ".bc")
    original = bc.read_bytes()
    bc.write_bytes(original.replace(b"block-To", b"block-From"))
    assert run(pipeline, "verify") == 1
    bc.write_bytes(original)
    assert run(pipeline, "verify") == 0
    leaked = yaml.safe_load((rain / "events.yaml").read_text(encoding="utf-8"))
    leaked["events"][0]["storm_id"] = leaked["events"][1]["storm_id"]
    leaked["events"][0]["split"] = "test" if leaked["events"][1]["split"] != "test" else "val"
    (rain / "events.yaml").write_text(yaml.safe_dump(leaked, sort_keys=False), encoding="utf-8")
    assert run(pipeline, "verify") == 1


def test_publish_refuses_to_change_a_catalogue_the_campaign_already_uses(pipeline, dataset):
    build_all(pipeline)
    (dataset / "sr" / "campaign_state.json").write_text("{}", encoding="utf-8")
    assert run(pipeline, "publish") == 0
    atlas_csv(rain_dir(dataset) / "atlas14.csv", lambda rows: [(d, r, x + 1) for d, r, x in rows])
    assert run(pipeline, "publish") == 1


def test_atlas14_command_imports_an_export(pipeline, dataset, tmp_path):
    export = tmp_path / "pfds.csv"
    export.write_bytes(PFDS.encode())
    (rain_dir(dataset) / "atlas14.csv").unlink()
    assert run(pipeline, "atlas14", "--export", str(export)) == 0
    table = ev.read_atlas14(rain_dir(dataset) / "atlas14.csv", (1, 2, 3), RPS)
    assert table[(3, 50)] == 181.0
    meta = json.loads((rain_dir(dataset) / "atlas14.json").read_text(encoding="utf-8"))
    assert meta["source_sha256"] == hashlib.sha256(PFDS.encode()).hexdigest() and meta["units"] == "millimeters"
    assert (rain_dir(dataset) / "atlas14_source.csv").read_bytes() == PFDS.encode()


def test_atlas14_command_rejects_a_distant_point(pipeline, dataset, tmp_path):
    export = tmp_path / "pfds.csv"
    export.write_bytes(PFDS.replace("29.83887", "35.0").encode())
    assert run(pipeline, "atlas14", "--export", str(export)) == 1


def test_publish_requires_resolved_stage(pipeline):
    assert run(pipeline, "select") == 0
    assert run(pipeline, "publish") == 1


def test_verify_rejects_unexplained_split_counts_and_provenance_drift(pipeline, dataset):
    build_all(pipeline)
    rain = rain_dir(dataset)
    events_path = rain / "events.yaml"
    doc = yaml.safe_load(events_path.read_text(encoding="utf-8"))
    original = events_path.read_text(encoding="utf-8")
    victim = next(e for e in doc["events"] if e["split"] == "train" and not e["synthetic"])
    victim["split"] = "test"
    doc["split_counts"] = {n: sum(e["split"] == n for e in doc["events"]) for n in ("train", "val", "test")}
    events_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    assert run(pipeline, "verify") == 1
    events_path.write_text(original, encoding="utf-8")
    assert run(pipeline, "verify") == 0
    prov = rain / "provenance" / f"{victim['id']}.json"
    record = json.loads(prov.read_text(encoding="utf-8"))
    prov.write_text(json.dumps({**record, "bc_sha256": "0" * 64}), encoding="utf-8")
    assert run(pipeline, "verify") == 1
