import csv
import hashlib
import importlib.util
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from shapely.geometry import box

from tool.scripts import sr_events as ev
from tool.scripts import sr_precip as precip
from tool.scripts.sr_common import StageError, load_config


H = timedelta(hours=1)
T0 = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_series(vals, start=T0):
    return {start + (i + 1) * H: v for i, v in enumerate(vals)}


def load_sr_run():
    try:
        from tool.scripts import sr_run
        return sr_run
    except ImportError:
        repo = Path(ev.__file__).resolve().parents[2]
        src = subprocess.check_output(
            ["git", "-C", str(repo), "show", "sr-dataset:tool/scripts/sr_run.py"],
            text=True, encoding="utf-8",
        )
        spec = importlib.util.spec_from_loader("sr_run_from_sr_dataset", loader=None)
        mod = importlib.util.module_from_spec(spec)
        exec(compile(src, "sr-dataset:tool/scripts/sr_run.py", "exec"), mod.__dict__)
        return mod


def test_dry_separation_drizzle_gaps_midnight_and_4h_rejection():
    # 5 dry hours keep one storm (7h total -> rejected as too_long at max_hours=3); 6 dry hours split into two 1h storms.
    merged = ev.scan(make_series([0.0] * 6 + [5.0] + [0.0] * 5 + [4.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert merged.windows == [] and "too_long" in merged.rejected[0]["reasons"]

    split = ev.windows(make_series([0.0] * 6 + [5.0] + [0.0] * 6 + [4.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert [w["hourly_mm"] for w in split] == [[5.0], [4.0]]

    # Drizzle (< 0.1) outside is dry; drizzle inside a storm is retained as observed.
    drizzle = ev.windows(make_series([0.0] * 6 + [0.09] + [0.0] * 6 + [6.0, 0.04, 7.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert len(drizzle) == 1 and drizzle[0]["hourly_mm"] == [6.0, 0.04, 7.0]

    # Unknown hour 7h away is harmless; unknown hour inside separation or storm rejects.
    far_gap = ev.windows(make_series([None] + [0.0] * 6 + [8.0] + [0.0] * 6 + [None]), 6, 0.1, max_hours=3)
    assert len(far_gap) == 1
    near_gap = ev.scan(make_series([0.0] * 5 + [None, 8.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert near_gap.windows == [] and "incomplete_separation" in near_gap.rejected[0]["reasons"]
    mid_gap = ev.scan(make_series([0.0] * 6 + [8.0, None, 8.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert mid_gap.windows == [] and "unknown_hour" in mid_gap.rejected[0]["reasons"]

    # 4h storm is rejected (never truncated); midnight-crossing 23:00-02:00 and 1h ending 00:00 are accepted.
    four_h = ev.scan(make_series([0.0] * 6 + [10.0] * 4 + [0.0] * 6), 6, 0.1, max_hours=3)
    assert four_h.windows == [] and "too_long" in four_h.rejected[0]["reasons"]
    cross = ev.windows(make_series([0.0] * 23 + [4.0, 0.0, 6.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert cross[0]["start_utc"] == "2026-03-01T23:00:00Z" and cross[0]["end_utc"] == "2026-03-02T02:00:00Z"
    end_mid = ev.windows(make_series([0.0] * 23 + [4.0] + [0.0] * 6), 6, 0.1, max_hours=3)
    assert end_mid[0]["start_utc"] == "2026-03-01T23:00:00Z" and end_mid[0]["end_utc"] == "2026-03-02T00:00:00Z"


def test_fixed_seed_ties_and_mrms_resolution_single_source_and_dry_rejection():
    cfg = {"rain": {"dry_hours": 6, "max_storm_h": 3, "wet_mm_h": 0.1, "heavy_mm_h": 10, "extreme_mm_h": 25}}
    # Equal total (20.0): higher peak wins; equal total & peak: earlier UTC wins regardless of input order.
    cands = [
        {"start_utc": "2026-03-05T10:00:00Z", "end_utc": "2026-03-05T12:00:00Z", "duration_s": 7200, "hourly_mm": [10.0, 10.0], "total_mm": 20.0, "peak_mm_h": 10.0},
        {"start_utc": "2026-03-02T10:00:00Z", "end_utc": "2026-03-02T12:00:00Z", "duration_s": 7200, "hourly_mm": [15.0, 5.0], "total_mm": 20.0, "peak_mm_h": 15.0},
        {"start_utc": "2026-03-01T10:00:00Z", "end_utc": "2026-03-01T12:00:00Z", "duration_s": 7200, "hourly_mm": [15.0, 5.0], "total_mm": 20.0, "peak_mm_h": 15.0},
    ]
    r1 = ev.select(cands, cfg)
    r2 = ev.select(list(reversed(cands)), cfg)
    assert r1 == r2
    assert [c["start_utc"] for c in r1] == ["2026-03-01T10:00:00Z", "2026-03-02T10:00:00Z", "2026-03-05T10:00:00Z"]

    # MRMS dry/subthreshold rejects without falling back to Stage IV.
    cand = {"start_utc": "2026-03-04T18:00:00Z", "end_utc": "2026-03-04T20:00:00Z", "duration_s": 7200, "hourly_mm": [15.0, 5.0]}

    def dry_mrms(source, end):
        if source == "mrms":
            return {"end_utc": stamp(end), "mm": 0.05, "coverage": 1.0, "status": "ok", "source_url": "u", "sha256": "a", "error": None}
        raise AssertionError("dry MRMS must not fall back to Stage IV")

    res_dry = ev.resolve_window(cand, dry_mrms, 0.1)
    assert res_dry["outcome"] == "rejected" and "mrms" in res_dry["reason"]

    # MRMS missing one hour falls back to complete Stage IV (single source per event).
    def missing_one_mrms(source, end):
        if source == "mrms" and end == datetime(2026, 3, 4, 20, tzinfo=UTC):
            return {"end_utc": stamp(end), "mm": None, "coverage": None, "status": "unavailable", "source_url": "u", "sha256": None, "error": "HTTP 404"}
        val = 12.0 if source == "mrms" else 8.0
        return {"end_utc": stamp(end), "mm": val, "coverage": 1.0, "status": "ok", "source_url": "u", "sha256": "b", "error": None}

    res_fb = ev.resolve_window(cand, missing_one_mrms, 0.1)
    assert res_fb["outcome"] == "accepted" and res_fb["source"] == "stage4"
    assert res_fb["hourly_mm"] == [8.0, 8.0] and "HTTP 404" in res_fb["fallback_reason"]


def test_stratified_30_12_8_no_group_leakage_and_observed_holdouts():
    events = []
    # 38 observed storms across extreme/heavy/moderate + 12 synthetic Atlas 14 grouped into 3 duration families of 4.
    classes = ["extreme"] * 6 + ["heavy"] * 16 + ["moderate"] * 16
    for i, cls in enumerate(classes):
        events.append({"id": f"obs_{i:03d}", "storm_id": f"storm_{i:03d}", "intensity_class": cls, "synthetic": False})
    for d in (1, 2, 3):
        for rp in (10, 25, 50, 100):
            events.append({"id": f"syn_{d}h_{rp}y", "storm_id": f"atlas14_{d}h", "intensity_class": "extreme", "synthetic": True})

    quotas = {"train": 30, "val": 12, "test": 8}
    a1 = ev.split_events(events, 42, quotas)
    a2 = ev.split_events(list(reversed(events)), 42, quotas)
    assert a1 == a2
    assert {s: sum(v == s for v in a1.values()) for s in quotas} == quotas

    by_id = {e["id"]: e for e in events}
    # All val/test holdouts must be observed when enough observed exist.
    assert all(not by_id[eid]["synthetic"] for eid, sp in a1.items() if sp in ("val", "test"))
    # Zero group leakage across splits.
    groups = {}
    for e in events:
        groups.setdefault(e["storm_id"], set()).add(a1[e["id"]])
    assert all(len(sp) == 1 for sp in groups.values())


def test_bc_accepted_by_committed_sr_run_and_end_to_end_publish_verify(tmp_path, monkeypatch):
    sr_run = load_sr_run()
    dataset = tmp_path / "dataset"
    (dataset / "sr" / "rain" / "stage4").mkdir(parents=True)
    cfg_path = dataset / "sr" / "config.yaml"
    cfg_path.write_text(
        "dataset: ..\nseed: 42\ndt_s: 900\nmax_duration_s: 10800\n"
        "rain:\n"
        "  start: '2026-03-01'\n  end_exclusive: '2026-03-25'\n"
        "  dry_hours: 6\n  max_storm_h: 3\n  wet_mm_h: 0.1\n  heavy_mm_h: 10\n  extreme_mm_h: 25\n"
        "  coverage_min: 0.99\n  retries: 0\n"
        "  atlas14_centroid: {lat: 29.83887, lon: -95.53678}\n"
        "  split_counts: {train: 3, val: 1, test: 1}\n"
        "  synthetic: {enabled: true, durations_h: [1, 2, 3], return_periods_y: [10, 25, 50, 100, 200, 500]}\n",
        encoding="utf-8",
    )

    # 3 real storms (afternoon 2h, midnight-crossing 3h, midnight-start 1h) + many 0.05 mm drizzle hours (must NOT lower threshold).
    start, stop, buf = datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 25, tzinfo=UTC), 6
    vals = {
        datetime(2026, 3, 3, 19, tzinfo=UTC): 24.0,
        datetime(2026, 3, 3, 20, tzinfo=UTC): 10.0,
        datetime(2026, 3, 8, 0, tzinfo=UTC): 5.0,
        datetime(2026, 3, 8, 1, tzinfo=UTC): 0.0,
        datetime(2026, 3, 8, 2, tzinfo=UTC): 12.0,
        datetime(2026, 3, 15, 1, tzinfo=UTC): 30.0,
        datetime(2026, 3, 20, 12, tzinfo=UTC): 0.05,
        datetime(2026, 3, 22, 12, tzinfo=UTC): 0.09,
    }
    rows, cur = [], start - buf * H + H
    while cur <= stop + buf * H:
        rows.append({
            "end_utc": stamp(cur), "mm": vals.get(cur, 0.0), "coverage": 1.0,
            "status": "ok", "source_url": f"https://example.test/{stamp(cur)}", "sha256": "aa", "error": None,
        })
        cur += H
    (dataset / "wob_regions.gpkg").touch()
    key = precip._source_fingerprint(load_config(cfg_path), "stage4")
    by_month = {}
    for r in rows:
        by_month.setdefault(r["end_utc"][:7], []).append(r)
    for ym, mrows in by_month.items():
        precip._publish_month(dataset / "sr" / "rain" / "stage4" / f"{ym}.csv", mrows, key)
    precip._write_report(dataset / "sr" / "rain" / "coverage.json", "stage4", {
        "fingerprint": key, "requested_start_utc": stamp(start), "requested_end_utc": stamp(stop),
        "buffer_hours": buf, "months": {ym: {"counts": {}, "gaps": {}} for ym in by_month},
    })

    # Non-divisible 3h Atlas 14 depths (211/3 = 70.333333...) test BC integral precision within 1e-6 mm.
    depth = {1: [81, 96, 107, 120, 134, 156], 2: [106, 131, 150, 172, 199, 239], 3: [123, 155, 181, 211, 248, 305]}
    rps = (10, 25, 50, 100, 200, 500)
    (dataset / "sr" / "rain" / "atlas14.csv").write_text(
        "duration_h,return_period_y,depth_mm\n"
        + "".join(f"{d},{rp},{depth[d][i]}\n" for d in (1, 2, 3) for i, rp in enumerate(rps)),
        encoding="utf-8",
    )

    monkeypatch.setattr(precip, "load_roi", lambda path, layer: box(0, 0, 1, 1))

    def fake_read(source, end_utc, cfg, polygon, weights):
        end = precip._utc_hour(end_utc)
        if source == "mrms" and end == datetime(2026, 3, 15, 1, tzinfo=UTC):
            return {"end_utc": stamp(end), "mm": None, "coverage": None, "status": "unavailable", "source_url": "u", "sha256": None, "error": "HTTP 404"}
        return {"end_utc": stamp(end), "mm": vals.get(end, 0.0), "coverage": 1.0, "status": "ok", "source_url": "u", "sha256": "bb", "error": None}

    monkeypatch.setattr(precip, "read_hour", fake_read)

    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd

    events_path = dataset / "sr" / "rain" / "events.yaml"
    doc = yaml.safe_load(events_path.read_text(encoding="utf-8"))
    assert len(doc["events"]) == 5
    # Drizzle storms (0.05, 0.09) were NOT selected; shortfall of 2 filled by Atlas 14 synthetics.
    assert sum(not e["synthetic"] for e in doc["events"]) == 3
    assert sum(e["synthetic"] for e in doc["events"]) == 2
    assert doc["split_counts"] == {"train": 3, "val": 1, "test": 1}

    # Every published event and BC must pass committed sr_run.clock and sr_run._bc_errors AND have string UTC stamps.
    for e in doc["events"]:
        assert isinstance(e["start_utc"], str) and isinstance(e["end_utc"], str)
        clk = sr_run.clock(e, dt_s=doc["dt_s"])
        bc_path = dataset / "sr" / e["bc"]
        assert sr_run._bc_errors(bc_path, e, clk) == [], f"{e['id']} failed sr_run._bc_errors"

    # Also explicitly check a non-divisible 3h Atlas 14 synthetic (211/3 mm) against committed sr_run._bc_errors.
    syn_3h = ev._event(
        ev.screen({"rain": {"dry_hours": 6, "max_storm_h": 3, "wet_mm_h": 0.1, "heavy_mm_h": 10, "extreme_mm_h": 25}}),
        start="2000-01-01T12:00:00Z", hourly_mm=[211.0 / 3] * 3, source="atlas14",
        storm_id="atlas14_3h", event_id="syn_atlas14_3h_100y", synthetic=True, return_period=100,
    )
    syn_bc = tmp_path / "syn_3h.bc"
    ev.write_bc(syn_3h, syn_bc)
    syn_3h["bc_sha256"] = hashlib.sha256(syn_bc.read_bytes()).hexdigest()
    assert sr_run._bc_errors(syn_bc, syn_3h, sr_run.clock(syn_3h, dt_s=900)) == []

    # Freeze check: once campaign_state.json exists, re-running unchanged publish succeeds, changing selected depths fails.
    (dataset / "sr" / "campaign_state.json").write_text("{}", encoding="utf-8")
    assert ev.main(["--config", str(cfg_path), "publish"]) == 0
    (dataset / "sr" / "rain" / "atlas14.csv").write_text(
        "duration_h,return_period_y,depth_mm\n"
        + "".join(f"{d},{rp},{depth[d][i] + 1}\n" for d in (1, 2, 3) for i, rp in enumerate(rps)),
        encoding="utf-8",
    )
    assert ev.main(["--config", str(cfg_path), "publish"]) == 1
