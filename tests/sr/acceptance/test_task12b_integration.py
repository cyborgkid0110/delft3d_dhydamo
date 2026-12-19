import json
from datetime import UTC, datetime, timedelta

from shapely.geometry import box

from tool.scripts import sr_events as ev
from tool.scripts import sr_precip as precip
from tool.scripts.sr_common import load_config


H = timedelta(hours=1)


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_source_slice(dataset, cfg_path, source, start, stop, buf, vals, missing=()):
    cfg = load_config(cfg_path)
    key = precip._source_fingerprint(cfg, source)
    folder = dataset / "sr" / "rain" / source
    folder.mkdir(parents=True, exist_ok=True)
    missing_set = set(missing)
    by_month = {}
    cur = start - buf * H + H
    while cur <= stop + buf * H:
        if cur in missing_set:
            r = {
                "end_utc": stamp(cur), "mm": None, "coverage": None, "status": "unavailable",
                "source_url": f"https://example.test/{source}/{stamp(cur)}", "sha256": None, "error": "HTTP 404",
            }
        else:
            r = {
                "end_utc": stamp(cur), "mm": vals.get(cur, 0.0), "coverage": 1.0, "status": "ok",
                "source_url": f"https://example.test/{source}/{stamp(cur)}", "sha256": f"{source}_sha", "error": "",
            }
        by_month.setdefault(r["end_utc"][:7], []).append(r)
        cur += H
    for ym, mrows in by_month.items():
        precip._publish_month(folder / f"{ym}.csv", mrows, key)
    precip._write_report(dataset / "sr" / "rain" / "coverage.json", source, {
        "fingerprint": key, "requested_start_utc": stamp(start), "requested_end_utc": stamp(stop),
        "buffer_hours": buf, "months": {ym: {"counts": {}, "gaps": {}} for ym in by_month},
    })
    return key


def make_dataset(tmp_path, start="2026-03-01", end_exclusive="2026-04-01"):
    dataset = tmp_path / "dataset"
    (dataset / "sr" / "rain").mkdir(parents=True)
    (dataset / "wob_regions.gpkg").write_bytes(b"fake-gpkg-bytes")
    cfg_path = dataset / "sr" / "config.yaml"
    cfg_path.write_text(
        "dataset: ..\nseed: 42\ndt_s: 900\nmax_duration_s: 10800\n"
        "rain:\n"
        f"  start: '{start}'\n  end_exclusive: '{end_exclusive}'\n"
        "  dry_hours: 6\n  max_storm_h: 3\n  wet_mm_h: 0.1\n  heavy_mm_h: 10\n  extreme_mm_h: 25\n"
        "  coverage_min: 0.99\n  retries: 0\n"
        "  sources:\n"
        "    mrms: {rate_limit_per_s: 8, max_concurrency: 8}\n"
        "    stage4: {rate_limit_per_s: 1, max_concurrency: 2}\n"
        "  atlas14_centroid: {lat: 29.83887, lon: -95.53678}\n"
        "  split_counts: {train: 2, val: 1, test: 0}\n"
        "  synthetic: {enabled: false}\n",
        encoding="utf-8",
    )
    return dataset, cfg_path


def test_merged_select_resolve_and_tamper_fallback_with_sources_dict(tmp_path, monkeypatch):
    dataset, cfg_path = make_dataset(tmp_path, start="2026-03-01", end_exclusive="2026-03-20")
    start, stop, buf = datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 20, tzinfo=UTC), 6
    s1_h1, s1_h2 = datetime(2026, 3, 5, 10, tzinfo=UTC), datetime(2026, 3, 5, 11, tzinfo=UTC)
    s2_h1, s2_h2 = datetime(2026, 3, 12, 14, tzinfo=UTC), datetime(2026, 3, 12, 15, tzinfo=UTC)
    mrms_vals = {s1_h1: 30.0, s1_h2: 10.0, s2_h1: 12.0, s2_h2: 8.0}
    s4_vals = {s1_h1: 20.0, s1_h2: 5.0, s2_h1: 11.0, s2_h2: 7.0}
    write_source_slice(dataset, cfg_path, "stage4", start, stop, buf, s4_vals)
    write_source_slice(dataset, cfg_path, "mrms", start, stop, buf, mrms_vals)

    # Tamper one MRMS row in s2: checksum mismatch must drop it so Stage IV fills that hour in select and full window in resolve.
    mrms_csv = dataset / "sr" / "rain" / "mrms" / "2026-03.csv"
    text = mrms_csv.read_text(encoding="utf-8")
    tampered = text.replace(f"{stamp(s2_h2)},8.0,", f"{stamp(s2_h2)},999.0,")
    assert tampered != text
    mrms_csv.write_text(tampered, encoding="utf-8")

    live_calls = []

    def fake_read(source, end_utc, cfg, polygon, weights):
        live_calls.append((source, stamp(precip._utc_hour(end_utc))))
        return {
            "end_utc": stamp(precip._utc_hour(end_utc)), "mm": None, "coverage": None,
            "status": "unavailable", "source_url": "u", "sha256": None, "error": "HTTP 404",
        }

    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))
    monkeypatch.setattr(precip, "read_hour", fake_read)

    for cmd in ("select", "resolve", "publish", "verify"):
        assert ev.main(["--config", str(cfg_path), cmd]) == 0, cmd

    selected = json.loads((dataset / "sr" / "rain" / "selected.json").read_text(encoding="utf-8"))
    assert set(selected["inputs"]["fingerprints"]) == {"mrms", "stage4"}
    assert "mrms/2026-03.csv" in selected["inputs"]["months"]
    assert "stage4/2026-03.csv" in selected["inputs"]["months"]
    by_id = {c["storm_id"]: c for c in selected["ranked"]}
    assert by_id["storm_20260305T0900Z"]["sources"] == ["mrms", "mrms"]
    assert by_id["storm_20260312T1300Z"]["sources"] == ["mrms", "stage4"]
    assert by_id["storm_20260312T1300Z"]["hourly_mm"] == [12.0, 7.0]

    # Live read was only attempted for the single tampered MRMS hour; Stage IV came entirely from cached observations.
    assert live_calls == [("mrms", stamp(s2_h2))]
    resolved = {o["storm_id"]: o for o in json.loads((dataset / "sr" / "rain" / "resolved" / "resolved.json").read_text(encoding="utf-8"))["outcomes"]}
    assert resolved["storm_20260305T0900Z"]["source"] == "mrms" and resolved["storm_20260305T0900Z"]["hourly_mm"] == [30.0, 10.0]
    assert resolved["storm_20260312T1300Z"]["source"] == "stage4" and resolved["storm_20260312T1300Z"]["hourly_mm"] == [11.0, 7.0]


def test_partial_stage4_slice_does_not_truncate_configured_study_window_or_bypass_outage(tmp_path):
    # Case 1: full month of MRMS (with storm on March 15) + 2-day Stage IV backfill with buffer_hours=0.
    dataset, cfg_path = make_dataset(tmp_path / "case1", start="2026-03-01", end_exclusive="2026-04-01")
    full_start, full_stop = datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 4, 1, tzinfo=UTC)
    storm_h = datetime(2026, 3, 15, 12, tzinfo=UTC)
    write_source_slice(dataset, cfg_path, "mrms", full_start, full_stop, 6, {storm_h: 40.0})
    write_source_slice(
        dataset, cfg_path, "stage4",
        datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 3, tzinfo=UTC), 0, {},
    )

    cfg = load_config(cfg_path)
    plain = precip.load_merged_series(cfg)
    detailed = precip.load_merged_series(cfg, include_details=True)
    assert [r["end_utc"] for r in detailed.rows] == [r["end_utc"] for r in plain]
    assert detailed.study == (full_start, full_stop)
    assert detailed.buffer_hours == 6
    assert ev.main(["--config", str(cfg_path), "select"]) == 0
    selected = json.loads((dataset / "sr" / "rain" / "selected.json").read_text(encoding="utf-8"))
    assert [c["storm_id"] for c in selected["ranked"]] == ["storm_20260315T1100Z"]

    # Case 2: only a 2-day slice was downloaded against a 31-day config -> select MUST fail with outage error.
    d2, cfg2 = make_dataset(tmp_path / "case2", start="2026-03-01", end_exclusive="2026-04-01")
    write_source_slice(
        d2, cfg2, "mrms",
        datetime(2026, 3, 1, tzinfo=UTC), datetime(2026, 3, 3, tzinfo=UTC), 6, {},
    )
    assert ev.main(["--config", str(cfg2), "select"]) == 1
