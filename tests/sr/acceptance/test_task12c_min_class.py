"""Acceptance tests for Task 12c (rain.min_class). Dev code first on sys.path; base = sr_events at sr-dataset 54a384e."""
import csv
import importlib.util
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from shapely.geometry import box

from tool.scripts import sr_events as ev
from tool.scripts import sr_precip as precip
from tool.scripts.sr_common import ConfigError, load_config

H = timedelta(hours=1)
T0 = datetime(2026, 3, 1, tzinfo=UTC)
RPS = (10, 25, 50, 100, 200, 500)
DEPTH = {1: [81, 96, 107, 120, 134, 156], 2: [106, 131, 150, 172, 199, 239], 3: [123, 155, 181, 211, 248, 305]}
BASE_SHA = "54a384e"
PRECIP_SRC = Path(precip.__file__).resolve()


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_base():
    repo = PRECIP_SRC.parents[2]
    try:
        src = subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{BASE_SHA}:tool/scripts/sr_events.py"], text=True, encoding="utf-8",
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, OSError):
        pytest.skip("base commit not available")
    spec = importlib.util.spec_from_loader("sr_events_base_54a384e", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "tool.scripts"
    exec(compile(src, f"{BASE_SHA}:sr_events.py", "exec"), mod.__dict__)
    return mod


def write_source(dataset, cfg_path, source, start, stop, buf, vals):
    cfg = load_config(cfg_path)
    key = precip._source_fingerprint(cfg, source)
    folder = dataset / "sr" / "rain" / source
    folder.mkdir(parents=True, exist_ok=True)
    by_month, cur = {}, start - buf * H + H
    while cur <= stop + buf * H:
        r = {
            "end_utc": stamp(cur), "mm": vals.get(cur, 0.0), "coverage": 1.0, "status": "ok",
            "source_url": f"https://example.test/{source}/{stamp(cur)}", "sha256": f"{source}_sha", "error": "",
        }
        by_month.setdefault(r["end_utc"][:7], []).append(r)
        cur += H
    for ym, rows in by_month.items():
        precip._publish_month(folder / f"{ym}.csv", rows, key)
    precip._write_report(dataset / "sr" / "rain" / "coverage.json", source, {
        "fingerprint": key, "requested_start_utc": stamp(start), "requested_end_utc": stamp(stop),
        "buffer_hours": buf, "months": {ym: {"counts": {}, "gaps": {}} for ym in by_month},
    })


def make_config(tmp_path, start, end, extra="", counts="{train: 3, val: 1, test: 1}", synthetic="{enabled: false}"):
    dataset = tmp_path / "dataset"
    (dataset / "sr" / "rain").mkdir(parents=True)
    (dataset / "wob_regions.gpkg").write_bytes(b"fake")
    cfg_path = dataset / "sr" / "config.yaml"
    cfg_path.write_text(
        "dataset: ..\nseed: 42\ndt_s: 900\nmax_duration_s: 10800\n"
        "rain:\n"
        f"  start: '{start}'\n  end_exclusive: '{end}'\n"
        "  dry_hours: 6\n  max_storm_h: 3\n  wet_mm_h: 0.1\n  heavy_mm_h: 10\n  extreme_mm_h: 25\n"
        "  coverage_min: 0.99\n  retries: 0\n"
        "  atlas14_centroid: {lat: 29.83887, lon: -95.53678}\n"
        f"{extra}"
        f"  split_counts: {counts}\n  synthetic: {synthetic}\n",
        encoding="utf-8",
    )
    return dataset, cfg_path


def rain_dir(dataset):
    return dataset / "sr" / "rain"


def atlas(dataset):
    (rain_dir(dataset) / "atlas14.csv").write_text(
        "duration_h,return_period_y,depth_mm\n" + "".join(f"{d},{rp},{DEPTH[d][i]}\n" for d in (1, 2, 3) for i, rp in enumerate(RPS)),
        encoding="utf-8",
    )


@pytest.fixture
def no_network(monkeypatch):
    calls = []
    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))

    def fake_read(source, end_utc, cfg, polygon, weights):
        calls.append((source, stamp(precip._utc_hour(end_utc))))
        raise AssertionError(f"unexpected live read {source} {end_utc}")

    monkeypatch.setattr(precip, "read_hour", fake_read)
    return calls


def mixed_series():
    """Storms (end-hour -> mm) of every kind: moderate (long, big total), heavy, extreme, too long, drizzle."""
    vals = {}

    def storm(day, hour, mm):
        for i, v in enumerate(mm):
            vals[datetime(2026, 3, day, hour, tzinfo=UTC) + i * H] = v

    storm(2, 3, [9.0, 9.0, 9.0])      # moderate, total 27 (largest total)
    storm(4, 3, [12.0])               # heavy, total 12
    storm(6, 3, [5.0, 8.0])           # moderate, total 13
    storm(8, 3, [30.0])               # extreme, total 30
    storm(10, 3, [10.0, 1.0, 1.0])    # heavy, total 12
    storm(12, 3, [9.9])               # moderate, just below heavy
    storm(14, 3, [25.0, 2.0])         # extreme (boundary), total 27
    storm(16, 3, [5.0, 5.0, 5.0, 5.0])  # too long
    storm(18, 3, [0.05])              # drizzle
    storm(20, 3, [9.0, 11.0])         # heavy
    return vals


def build_mixed(tmp_path, extra="", counts="{train: 3, val: 1, test: 1}", synthetic="{enabled: false}"):
    dataset, cfg_path = make_config(tmp_path, "2026-03-01", "2026-03-25", extra, counts, synthetic)
    vals = mixed_series()
    start, stop = datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 25, tzinfo=UTC)
    write_source(dataset, cfg_path, "mrms", start, stop, 6, vals)
    write_source(dataset, cfg_path, "stage4", start, stop, 6, vals)
    return dataset, cfg_path


def selected(dataset):
    return json.loads((rain_dir(dataset) / "selected.json").read_text(encoding="utf-8"))


def excluded_rows(dataset):
    with (rain_dir(dataset) / "candidates.csv").open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["eligible"] == "false"]


# --- default behaviour is unchanged ----------------------------------------------------------

def test_default_config_output_identical_to_base_except_min_class_key(tmp_path, no_network):
    base = load_base()
    dataset, cfg_path = build_mixed(tmp_path)
    out = rain_dir(dataset)
    snap = {}
    for name, mod in (("base", base), ("dev", ev)):
        for stale in ("selected.json", "candidates.csv", "events.yaml", "catalogue_report.json"):
            (out / stale).unlink(missing_ok=True)
        shutil.rmtree(out / "resolved", ignore_errors=True)
        shutil.rmtree(out / "provenance", ignore_errors=True)
        atlas(dataset)
        for cmd in ("select", "resolve", "publish", "verify"):
            assert mod.main(["--config", str(cfg_path), cmd]) == 0, (name, cmd)
        snap[name] = {
            "candidates": (out / "candidates.csv").read_bytes(),
            "selected": json.loads((out / "selected.json").read_text(encoding="utf-8")),
            "events": (out / "events.yaml").read_bytes(),
            "report": json.loads((out / "catalogue_report.json").read_text(encoding="utf-8")),
            "bc": {p.name: p.read_bytes() for p in sorted(out.glob("*.bc"))},
        }
    assert snap["base"]["candidates"] == snap["dev"]["candidates"]
    assert snap["base"]["events"] == snap["dev"]["events"]
    assert snap["base"]["bc"] == snap["dev"]["bc"]
    dev_sel = snap["dev"]["selected"]
    assert dev_sel["screening"].pop("min_class") == "moderate"
    assert snap["base"]["selected"] == dev_sel
    base_rep, dev_rep = snap["base"]["report"], snap["dev"]["report"]
    for rep in (base_rep, dev_rep):
        rep["inputs"].pop("selected_sha256")
    assert base_rep == dev_rep
    assert len(dev_sel["ranked"]) == 8 - 0 and not excluded_rows_reasons(out, "below_min_class")


def excluded_rows_reasons(out, reason):
    with (out / "candidates.csv").open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if reason in r["reasons"]]


def test_select_function_default_matches_base_on_overlapping_candidates():
    base = load_base()
    cfg = {"rain": {}}
    cands = [
        {"start_utc": stamp(T0 + i * H), "end_utc": stamp(T0 + (i + d) * H), "duration_s": 3600 * d, "total_mm": t, "peak_mm_h": p, "hourly_mm": [t / d] * d}
        for i, (d, t, p) in enumerate([(3, 27.0, 9.0), (2, 20.0, 12.0), (1, 30.0, 30.0), (3, 5.0, 2.0), (2, 20.0, 12.0)])
    ]
    assert ev.select(cands, cfg) == base.select(cands, cfg)


# --- min_class filtering -----------------------------------------------------------------------

@pytest.mark.parametrize("min_class, kept_classes", [("moderate", {"moderate", "heavy", "extreme"}), ("heavy", {"heavy", "extreme"}), ("extreme", {"extreme"})])
def test_min_class_ranked_resolve_and_candidates(tmp_path, no_network, monkeypatch, min_class, kept_classes):
    dataset, cfg_path = build_mixed(tmp_path, extra=f"  min_class: {min_class}\n", counts="{train: 30, val: 12, test: 8}")
    assert ev.main(["--config", str(cfg_path), "select"]) == 0
    sel = selected(dataset)
    ranked = sel["ranked"]
    assert {c["intensity_class"] for c in ranked} <= kept_classes
    assert [c["rank"] for c in ranked] == list(range(1, len(ranked) + 1))
    # Same order as the full ranking filtered, i.e. ranks are contiguous over what remains.
    totals = [c["total_mm"] for c in ranked]
    assert totals == sorted(totals, reverse=True)
    expect_n = {"moderate": 8, "heavy": 5, "extreme": 2}[min_class]
    assert len(ranked) == expect_n and sel["counts"]["eligible"] == expect_n
    below = 8 - expect_n
    assert sel["counts"]["rejected"].get("below_min_class", 0) == below
    assert sel["screening"]["min_class"] == min_class
    rows = excluded_rows(dataset)
    bm = [r for r in rows if r["reasons"] == "below_min_class"]
    assert len(bm) == below and all(not r["rank"] and r["eligible"] == "false" for r in bm)
    assert all(r["intensity_class"] not in kept_classes for r in bm)
    # Other rejection reasons are untouched (too long still reported).
    assert any("too_long" in r["reasons"] for r in rows)
    # Eligible rows in candidates.csv are exactly ranked.
    with (rain_dir(dataset) / "candidates.csv").open(newline="", encoding="utf-8") as f:
        eligible = [r for r in csv.DictReader(f) if r["eligible"] == "true"]
    assert [int(r["rank"]) for r in eligible] == list(range(1, expect_n + 1))
    assert {r["storm_id"] for r in eligible} == {c["storm_id"] for c in ranked}
    # Sensitivity at the configured wet/dry point equals the eligible count.
    centre = [s for s in sel["sensitivity"] if s["wet_mm_h"] == 0.1 and s["dry_hours"] == 6]
    assert centre and centre[0]["eligible"] == expect_n

    seen = []
    real = ev.resolve_window

    def spy(cand, read, wet_mm):
        seen.append((cand["storm_id"], cand["intensity_class"]))
        return real(cand, read, wet_mm)

    monkeypatch.setattr(ev, "resolve_window", spy)
    assert ev.main(["--config", str(cfg_path), "resolve"]) == 0
    assert {sid for sid, _ in seen} == {c["storm_id"] for c in ranked}
    assert all(cls in kept_classes for _, cls in seen)
    assert no_network == []


def test_moderate_storm_never_blocks_overlapping_heavy_one():
    cfg = {"rain": {"min_class": "heavy"}}
    big_moderate = {"start_utc": "2026-03-01T00:00:00Z", "end_utc": "2026-03-01T03:00:00Z", "duration_s": 10800, "total_mm": 27.0, "peak_mm_h": 9.0, "hourly_mm": [9.0] * 3}
    heavy = {"start_utc": "2026-03-01T02:00:00Z", "end_utc": "2026-03-01T04:00:00Z", "duration_s": 7200, "total_mm": 14.0, "peak_mm_h": 12.0, "hourly_mm": [2.0, 12.0]}
    heavy_two = {**heavy, "start_utc": "2026-03-01T03:00:00Z", "end_utc": "2026-03-01T05:00:00Z", "total_mm": 13.0}
    out = ev.select([big_moderate, heavy, heavy_two], cfg)
    assert [c["start_utc"] for c in out] == [heavy["start_utc"]] and out[0]["rank"] == 1
    # Without min_class the moderate storm still wins and blocks (old behaviour).
    out = ev.select([big_moderate, heavy, heavy_two], {"rain": {}})
    assert [c["start_utc"] for c in out] == [big_moderate["start_utc"], heavy_two["start_utc"]]
    # The heavier overlapping storm keeps its precedence over a lighter heavy one.
    out = ev.select([heavy_two, big_moderate, heavy], cfg)
    assert [c["start_utc"] for c in out] == [heavy["start_utc"]]


@pytest.mark.parametrize("bad", ["light", "Heavy", "HEAVY", "", " heavy", "heavy ", None, 1, True, ["heavy"], {"a": 1}])
def test_invalid_min_class_is_config_error_everywhere(tmp_path, no_network, bad):
    with pytest.raises(ConfigError):
        ev.screen({"rain": {"min_class": bad}})
    with pytest.raises(ConfigError):
        ev.select([], {"rain": {"min_class": bad}})
    dataset, cfg_path = build_mixed(tmp_path)
    text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(text.replace("rain:\n", "rain:\n  min_class: " + json.dumps(bad) + "\n", 1), encoding="utf-8")
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 1, cmd
    assert not (rain_dir(dataset) / "selected.json").exists()


def test_yaml_example_loads_with_min_class_and_counts():
    path = PRECIP_SRC.parents[2] / "houston" / "sr_sub1.example.yaml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    rain = doc["rain"]
    assert rain["min_class"] == "heavy" and rain["split_counts"] == {"train": 24, "val": 9, "test": 6}
    assert len(rain["synthetic"]["durations_h"]) * len(rain["synthetic"]["return_periods_y"]) == 18
    line = [ln for ln in path.read_text(encoding="utf-8").splitlines() if "min_class" in ln]
    assert len(line) == 1 and line[0].count("#") == 1
    assert ev.screen({"rain": rain}).min_class == "heavy"
    assert sum(ev.quotas({"rain": rain}).values()) == 39


def test_pfds_url_and_no_tls_bypass():
    assert ev.PFDS_URL.startswith("https://hdsc.nws.noaa.gov/cgi-bin/new/fe_text_mean.csv?")
    assert "/hdsc/new/" not in ev.PFDS_URL
    ev.PFDS_URL.format(lat=1, lon=2)
    src = Path(ev.__file__).read_text(encoding="utf-8")
    assert "verify=False" not in src and "CERT_NONE" not in src and "_create_unverified_context" not in src


# --- 21 observed + 18 Atlas designs -> 39 ---------------------------------------------------------

def storm_vals(n_extreme, n_heavy, n_moderate=22):
    vals, day = {}, 1
    for peak in [30.0] * n_extreme + [12.0] * n_heavy:
        vals[T0 + day * 24 * H] = peak
        day += 1
    for _ in range(n_moderate):  # moderate storms with a bigger total than any heavy 1 h storm
        for k in range(3):
            vals[T0 + (day * 24 + k) * H] = 9.0
        day += 1
    return vals, day


@pytest.mark.parametrize("n_extreme, n_heavy", [(5, 16), (0, 21), (21, 0), (10, 11), (2, 19)])
def test_publish_21_observed_plus_18_designs_gives_39_split_24_9_6(tmp_path, no_network, n_extreme, n_heavy):
    vals, days = storm_vals(n_extreme, n_heavy)
    end = T0 + (days + 2) * 24 * H
    dataset, cfg_path = make_config(
        tmp_path, "2026-03-01", end.strftime("%Y-%m-%d"), "  min_class: heavy\n", "{train: 24, val: 9, test: 6}",
        "{enabled: true, durations_h: [1, 2, 3], return_periods_y: [10, 25, 50, 100, 200, 500]}",
    )
    write_source(dataset, cfg_path, "mrms", T0, end, 6, vals)
    write_source(dataset, cfg_path, "stage4", T0, end, 6, vals)
    atlas(dataset)
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd
    sel = selected(dataset)
    assert len(sel["ranked"]) == 21 and sel["counts"]["rejected"]["below_min_class"] == 22
    doc = yaml.safe_load((rain_dir(dataset) / "events.yaml").read_text(encoding="utf-8"))
    events = doc["events"]
    assert len(events) == 39
    assert doc["split_counts"] == {"train": 24, "val": 9, "test": 6}
    assert sum(not e["synthetic"] for e in events) == 21 and sum(e["synthetic"] for e in events) == 18
    assert {e["intensity_class"] for e in events if not e["synthetic"]} <= {"heavy", "extreme"}
    assert {(e["duration_s"] // 3600, e["return_period_y"]) for e in events if e["synthetic"]} == {(d, rp) for d in (1, 2, 3) for rp in RPS}
    groups = {}
    for e in events:
        groups.setdefault(e["storm_id"], set()).add(e["split"])
    assert all(len(v) == 1 for v in groups.values())
    report = json.loads((rain_dir(dataset) / "catalogue_report.json").read_text(encoding="utf-8"))
    assert report["shortfall"] == {"target": 39, "real": 21, "synthetic": 18, "missing": 0}
    assert report["split"]["actual"] == {"train": 24, "val": 9, "test": 6}
    print("infeasible", n_extreme, n_heavy, report["split"]["infeasible"])
    # val/test hold only observed storms; synthetic siblings all in train.
    assert all(not e["synthetic"] for e in events if e["split"] in ("val", "test"))


def test_split_events_direct_variants_hold_24_9_6():
    quotas = {"train": 24, "val": 9, "test": 6}
    for n_ext in (0, 3, 5, 8, 21):
        events = []
        for i in range(21):
            events.append({"id": f"o{i}", "storm_id": f"s{i}", "intensity_class": "extreme" if i < n_ext else "heavy", "synthetic": False})
        for d in (1, 2, 3):
            for rp in RPS:
                events.append({"id": f"s{d}_{rp}", "storm_id": f"atlas14_{d}h", "intensity_class": "extreme", "synthetic": True})
        for seed in (0, 1, 42):
            a = ev.split_events(events, seed, quotas)
            assert {s: sum(v == s for v in a.values()) for s in quotas} == quotas, (n_ext, seed)
            groups = {}
            for e in events:
                groups.setdefault(e["storm_id"], set()).add(a[e["id"]])
            assert all(len(v) == 1 for v in groups.values())


# --- fix-round probes (resolve class recheck, stale selection) ------------------------------------

def fallback_dataset(tmp_path, monkeypatch, with_survivor=True, counts="{train: 2, val: 0, test: 0}"):
    """Storm A: heavy in the merged series (MRMS 12 mm, 2nd MRMS hour missing) but Stage IV peaks 8 mm/h.
    Storm C: same gap, Stage IV peaks 11 mm/h (stays heavy). Storm B: complete MRMS, 12 mm/h."""
    dataset, cfg_path = make_config(tmp_path, "2026-03-01", "2026-03-10", "  min_class: heavy\n", counts)
    a1, a2 = datetime(2026, 3, 3, 10, tzinfo=UTC), datetime(2026, 3, 3, 11, tzinfo=UTC)
    c1, c2 = datetime(2026, 3, 7, 10, tzinfo=UTC), datetime(2026, 3, 7, 11, tzinfo=UTC)
    b1 = datetime(2026, 3, 5, 10, tzinfo=UTC)
    mrms = {a1: 12.0, a2: 2.0, c1: 13.0, c2: 2.0}
    stage4 = {a1: 8.0, a2: 2.0, c1: 11.0, c2: 2.0}
    if with_survivor:
        mrms[b1] = stage4[b1] = 12.0
    start, stop = T0, datetime(2026, 3, 10, tzinfo=UTC)
    write_source(dataset, cfg_path, "mrms", start, stop, 6, mrms)
    write_source(dataset, cfg_path, "stage4", start, stop, 6, stage4)
    csv_path = rain_dir(dataset) / "mrms" / "2026-03.csv"
    text = csv_path.read_text(encoding="utf-8")
    for gap in (a2, c2):
        line = [ln for ln in text.splitlines() if ln.startswith(stamp(gap))][0]
        text = text.replace(line + "\n", "")
    csv_path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))

    def fake_read(source, end_utc, cfg, polygon, weights):
        end = precip._utc_hour(end_utc)
        return {"end_utc": stamp(end), "mm": None, "coverage": None, "status": "unavailable", "source_url": "u", "sha256": None, "error": "HTTP 404"}

    monkeypatch.setattr(precip, "read_hour", fake_read)
    return dataset, cfg_path


def test_resolve_rejects_stage4_fallback_that_drops_below_min_class(tmp_path, monkeypatch):
    dataset, cfg_path = fallback_dataset(tmp_path, monkeypatch)
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd
    ranked = selected(dataset)["ranked"]
    assert [c["intensity_class"] for c in ranked] == ["heavy"] * 3
    resolved = json.loads((rain_dir(dataset) / "resolved" / "resolved.json").read_text(encoding="utf-8"))
    by_id = {o["storm_id"]: o for o in resolved["outcomes"]}
    a = by_id["storm_20260303T0900Z"]
    assert a["outcome"] == "rejected" and a["reason"] == "below_min_class_after_resolve"
    assert by_id["storm_20260307T0900Z"]["outcome"] == "accepted" and by_id["storm_20260307T0900Z"]["source"] == "stage4"
    assert by_id["storm_20260305T0900Z"]["outcome"] == "accepted" and by_id["storm_20260305T0900Z"]["source"] == "mrms"
    assert resolved["accepted"] == 2
    doc = yaml.safe_load((rain_dir(dataset) / "events.yaml").read_text(encoding="utf-8"))
    assert [(e["intensity_class"], e["source"]) for e in doc["events"]] == [("heavy", "mrms"), ("heavy", "stage4")]
    assert all(e["storm_id"] != "storm_20260303T0900Z" for e in doc["events"])


def test_rejected_after_resolve_does_not_consume_target(tmp_path, monkeypatch):
    # Target 2: the rejected highest-ranked fallback storm must not use a slot; the two survivors fill it.
    dataset, cfg_path = fallback_dataset(tmp_path, monkeypatch, counts="{train: 2, val: 0, test: 0}")
    for cmd in ("select", "resolve"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0
    resolved = json.loads((rain_dir(dataset) / "resolved" / "resolved.json").read_text(encoding="utf-8"))
    assert resolved["accepted"] == 2 and len(resolved["outcomes"]) == 3


def test_all_candidates_rejected_after_resolve_does_not_crash(tmp_path, monkeypatch):
    dataset, cfg_path = fallback_dataset(tmp_path, monkeypatch, with_survivor=False)
    for cmd in ("select", "resolve"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0
    assert ev.main(["--config", str(cfg_path), "publish"]) == 0
    assert ev.main(["--config", str(cfg_path), "verify"]) == 0


def test_default_min_class_keeps_stage4_fallback_moderate_event(tmp_path, monkeypatch):
    dataset, cfg_path = fallback_dataset(tmp_path, monkeypatch)
    cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("  min_class: heavy\n", ""), encoding="utf-8")
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd
    resolved = json.loads((rain_dir(dataset) / "resolved" / "resolved.json").read_text(encoding="utf-8"))
    assert {o["outcome"] for o in resolved["outcomes"]} == {"accepted"}
    assert not any(o.get("reason") == "below_min_class_after_resolve" for o in resolved["outcomes"])


def test_changing_min_class_after_select_is_refused_then_recovers(tmp_path, no_network, capsys):
    dataset, cfg_path = build_mixed(tmp_path, counts="{train: 30, val: 12, test: 8}")
    for cmd in ("select", "resolve", "publish"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0
    assert len(selected(dataset)["ranked"]) == 8
    events_path = rain_dir(dataset) / "events.yaml"
    before = events_path.read_bytes()
    original = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(original.replace("rain:\n", "rain:\n  min_class: heavy\n", 1), encoding="utf-8")
    capsys.readouterr()
    assert [ev.main(["--config", str(cfg_path), cmd]) for cmd in ("resolve", "publish")] == [1, 1]
    assert "select" in capsys.readouterr().err
    assert events_path.read_bytes() == before
    # verify only reads the catalogue and still passes on the old one; reselecting makes the new config consistent.
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd
    doc = yaml.safe_load(events_path.read_text(encoding="utf-8"))
    assert {e["intensity_class"] for e in doc["events"]} <= {"heavy", "extreme"} and len(doc["events"]) == 5
    # Going back to the default config is refused too until select is rerun.
    cfg_path.write_text(original, encoding="utf-8")
    assert [ev.main(["--config", str(cfg_path), cmd]) for cmd in ("resolve", "publish")] == [1, 1]


@pytest.mark.parametrize("key, value", [("heavy_mm_h", 11), ("extreme_mm_h", 30), ("wet_mm_h", 0.2), ("dry_hours", 5), ("max_storm_h", 2)])
def test_any_screening_change_after_select_is_refused(tmp_path, no_network, key, value):
    dataset, cfg_path = build_mixed(tmp_path, counts="{train: 30, val: 12, test: 8}")
    assert ev.main(["--config", str(cfg_path), "select"]) == 0
    text = cfg_path.read_text(encoding="utf-8")
    import re
    new = re.sub(rf"(  {key}: )\S+", rf"\g<1>{value}", text)
    assert new != text
    cfg_path.write_text(new, encoding="utf-8")
    assert [ev.main(["--config", str(cfg_path), cmd]) for cmd in ("resolve", "publish")] == [1, 1]


def test_selected_json_written_before_12c_is_refused_and_reselect_fixes_it(tmp_path, no_network):
    dataset, cfg_path = build_mixed(tmp_path, counts="{train: 30, val: 12, test: 8}")
    assert ev.main(["--config", str(cfg_path), "select"]) == 0
    path = rain_dir(dataset) / "selected.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    del doc["screening"]["min_class"]
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert ev.main(["--config", str(cfg_path), "resolve"]) == 1
    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd


def test_resolve_stage_from_before_the_key_bump_is_redone_not_trusted(tmp_path, no_network):
    base = load_base()
    dataset, cfg_path = build_mixed(tmp_path, counts="{train: 30, val: 12, test: 8}")
    for cmd in ("select", "resolve"):
        assert base.main(["--config", str(cfg_path), cmd]) == 0
    old = (rain_dir(dataset) / "resolved" / "resolved.json").read_bytes()
    # base select wrote no min_class, so the new code refuses until select is rerun.
    assert ev.main(["--config", str(cfg_path), "resolve"]) == 1
    assert ev.main(["--config", str(cfg_path), "select"]) == 0
    assert ev.main(["--config", str(cfg_path), "resolve"]) == 0
    new = json.loads((rain_dir(dataset) / "resolved" / "resolved.json").read_text(encoding="utf-8"))
    assert new["key"] != json.loads(old.decode("utf-8"))["key"]
