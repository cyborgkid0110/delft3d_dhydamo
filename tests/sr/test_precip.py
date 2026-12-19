import csv
import gzip
import hashlib
import json
import threading
import time
from datetime import UTC, datetime
from email.utils import formatdate
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from tool.scripts import sr_precip as precip


MIDNIGHT = datetime(2026, 3, 8, tzinfo=UTC)
END = int(MIDNIGHT.timestamp())
GRIB = b"GRIB\0\0\0\x02fake7777"
STAGE4 = {
    "GRIB_REF_TIME": str(END - 3600),
    "GRIB_VALID_TIME": str(END),
    "GRIB_ELEMENT": "APCP01",
    "GRIB_UNIT": "[kg/(m^2)]",
    "GRIB_PDS_PDTN": "8",
    "GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES": "1 8 2 0 182 0 0 1 0 1 0 0 255 0 0 2026 3 8 0 0 0 1 255 1 2 1 1 255 0",
}
MRMS = {
    "GRIB_REF_TIME": str(END),
    "GRIB_VALID_TIME": str(END),
    "GRIB_ELEMENT": "MultiSensor_QPE_01H_Pass2",
    "GRIB_UNIT": "[mm]",
    "GRIB_PDS_PDTN": "0",
    "GRIB_DISCIPLINE": "209",
    "GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES": "6 37 8 0 97 0 0 0 0 0 0 0 255 1 0",
}


@pytest.fixture
def grib_reader(monkeypatch):
    def use(tags, values=((3, 5), (7, 9)), grib=GRIB):
        mem = MemoryFile()
        with mem.open(
            driver="GTiff", width=2, height=2, count=1, dtype="float32",
            crs="EPSG:32140", transform=from_origin(0, 2, 1, 1),
        ) as ds:
            ds.write(np.array(values, dtype="float32"), 1)
            ds.update_tags(1, **tags)

        class MockMemoryFile:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                mem.close()

            def open(self, *, driver):
                assert driver == "GRIB"
                return mem.open()

        def open_grib(blob):
            assert blob == grib
            return MockMemoryFile()

        monkeypatch.setattr(precip, "MemoryFile", open_grib)

    return use


def response(status, content=b""):
    reply = requests.Response()
    reply.url = "https://example.test"
    reply.status_code = status
    reply._content = content
    return reply


def test_stage4_midnight_and_backoff(monkeypatch, grib_reader):
    grib_reader(STAGE4)
    replies = iter((response(503), response(200, GRIB)))
    urls, sleeps = [], []

    def get(url, **kwargs):
        urls.append(url)
        return next(replies)

    monkeypatch.setattr(precip.requests, "get", get)
    monkeypatch.setattr(precip.time, "sleep", sleeps.append)
    cfg = {"rain": {"retries": 1, "backoff_s": 2, "rate_limit_per_s": 1000}}
    assert precip.hourly_source("stage4", MIDNIGHT, cfg) == GRIB
    assert urls == [
        "https://mesonet.agron.iastate.edu/archive/data/2026/03/08/stage4/ST4.2026030800.01h.grib"
    ] * 2
    assert 2 in sleeps


def test_mrms_downloads_only_the_selected_valid_hour(monkeypatch, grib_reader):
    grib_reader(MRMS)
    urls = []
    wire = gzip.compress(GRIB)

    def get(url, **kwargs):
        urls.append(url)
        return response(200, wire)

    monkeypatch.setattr(precip.requests, "get", get)
    record = precip.read_hour("mrms", MIDNIGHT, {}, box(0, 1, 2, 2), {})
    assert record["mm"] == 4
    assert record["coverage"] == 1
    assert record["sha256"] == hashlib.sha256(wire).hexdigest()
    assert urls == [
        "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_01H_Pass2_00.00/"
        "20260308/MRMS_MultiSensor_QPE_01H_Pass2_00.00_20260308-000000.grib2.gz"
    ]


@pytest.mark.parametrize(("source", "tags"), [
    ("stage4", {**STAGE4, "GRIB_REF_TIME": str(END - 86400), "GRIB_ELEMENT": "APCP24"}),
    ("stage4", {**STAGE4, "GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES": STAGE4["GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES"].replace("2 1 1 255", "2 1 24 255")}),
    ("stage4", {**STAGE4, "GRIB_VALID_TIME": str(END + 3600)}),
    ("mrms", {**MRMS, "GRIB_VALID_TIME": str(END - 3600)}),
    ("mrms", {**MRMS, "GRIB_ELEMENT": "MultiSensor_QPE_24H_Pass2"}),
    ("mrms", {**MRMS, "GRIB_UNIT": "[m]"}),
])
def test_reject_mismatched_grib_metadata(source, tags, monkeypatch, grib_reader):
    grib_reader(tags)
    monkeypatch.setattr(precip.requests, "get", lambda *a, **kw: response(200, GRIB))
    with pytest.raises(precip.InvalidPrecip):
        precip.hourly_source(source, MIDNIGHT, {})


def test_http_200_html_is_invalid(monkeypatch):
    monkeypatch.setattr(precip.requests, "get", lambda *a, **kw: response(200, b"<!doctype html>"))
    with pytest.raises(precip.InvalidPrecip):
        precip.hourly_source("stage4", MIDNIGHT, {})


@pytest.mark.parametrize("duration", [1, 24])
def test_legacy_stage4_reads_grib1_accumulation_range(duration, monkeypatch, grib_reader):
    pds = bytearray(28)
    pds[8] = 61
    pds[17:21] = bytes((1, 0, duration, 4))
    grib = b"GRIB\0\0\x28\x01" + pds + b"7777"
    grib_reader({
        "GRIB_ELEMENT": "APCP", "GRIB_UNIT": "[kg/m^2]",
        "GRIB_VALID_TIME": str(END), "GRIB_REF_TIME": str(END - 3600 * duration),
    }, grib=grib)
    monkeypatch.setattr(precip.requests, "get", lambda *a, **kw: response(200, grib))
    cfg = {"rain": {"rate_limit_per_s": 1000}}
    if duration == 1:
        assert precip.hourly_source("stage4", MIDNIGHT, cfg) == grib
    else:
        with pytest.raises(precip.InvalidPrecip):
            precip.hourly_source("stage4", MIDNIGHT, cfg)


@pytest.mark.parametrize("transform", [
    from_origin(0, 2, 1, 1),
    from_origin(0, 1, 1, -1),
])
def test_overlap_without_pixel_centres_and_grid_orientation(transform):
    with MemoryFile() as mem, mem.open(
        driver="GTiff", width=2, height=2, count=1, dtype="float32",
        crs="EPSG:32140", transform=transform,
    ) as ds:
        ds.write(np.array([[2, 8], [4, 6]], dtype="float32"), 1)
        roi = box(0.8, 1.6, 1.3, 1.9)
        if transform.e > 0:
            with pytest.raises(precip.InvalidPrecip):
                precip.basin_mean(ds, roi, {})
        else:
            assert precip.basin_mean(ds, roi, {}) == pytest.approx((5.6, 1))


def test_valid_area_uses_full_polygon_and_excludes_bad_cells():
    with MemoryFile() as mem, mem.open(
        driver="GTiff", width=5, height=1, count=1, dtype="float32", nodata=9999,
        crs="EPSG:32140", transform=from_origin(0, 1, 1, 1),
    ) as ds:
        ds.write(np.array([[0, 9999, np.nan, -1, 8]], dtype="float32"), 1)
        weights = {}
        assert precip.basin_mean(ds, box(0, 0, 6, 1), weights) == pytest.approx((4, 2 / 6))
        assert precip.basin_mean(ds, box(0, 0, 1, 1), weights) == (0, 1)
        assert precip.basin_mean(ds, box(1, 0, 2, 1), weights) == (None, 0)


def test_read_hour_flags_partial_coverage(monkeypatch, grib_reader):
    grib_reader(STAGE4, ((0, -3), (7, 9)))
    monkeypatch.setattr(precip.requests, "get", lambda *a, **kw: response(200, GRIB))
    record = precip.read_hour("stage4", MIDNIGHT, {}, box(0, 1, 2, 2), {})
    assert (record["status"], record["mm"], record["coverage"]) == ("partial", None, 0.5)


def test_complete_coverage_accepts_rounding_at_threshold_one(monkeypatch, grib_reader):
    grib_reader(STAGE4)
    monkeypatch.setattr(precip.requests, "get", lambda *a, **kw: response(200, GRIB))
    cfg = {"rain": {"coverage_min": 1}}
    row = precip.read_hour("stage4", MIDNIGHT, cfg, box(0.8, 1.6, 1.3, 1.9), {})
    assert row["status"] == "ok"
    assert row["coverage"] == 1


def test_cli_publishes_missing_hours_and_retries_only_gaps(make_config, monkeypatch):
    config = make_config()
    rain = config.parent / "rain"
    roi_path = config.parent.parent / "wob_regions.gpkg"
    roi_path.touch()
    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))
    calls = []
    failures = {MIDNIGHT}

    def read_hour(source, end_utc, cfg, polygon, weights):
        calls.append(end_utc)
        row = {
            "end_utc": end_utc.isoformat().replace("+00:00", "Z"), "coverage": 1.0,
            "mm": 0.0, "status": "ok", "source_url": "https://example.test/ok", "sha256": "a" * 64,
        }
        if end_utc in failures:
            row.update(status="unavailable", mm=None, coverage=None, sha256=None, error="HTTP 404")
        return row

    monkeypatch.setattr(precip, "read_hour", read_hour)
    args = [
        "--config", str(config), "stage4", "--start", "2026-03-07T23:00Z",
        "--end-exclusive", "2026-03-08T02:00Z", "--resume",
    ]
    assert precip.main(args) == 0
    monthly = rain / "stage4" / "2026-03.csv"
    with monthly.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 3
    assert records[0]["end_utc"] == "2026-03-08T00:00:00Z"
    assert records[0]["mm"] == ""
    assert records[1]["mm"] == "0.0"
    assert "HTTP 404" in (rain / "coverage.json").read_text(encoding="utf-8")

    calls.clear()
    failures.clear()
    assert precip.main(args) == 0
    assert calls == [MIDNIGHT]

    calls.clear()
    monthly.write_text("end_utc,mm\n2026-03-08T00:00:00Z,", encoding="utf-8")
    assert precip.main(args) == 0
    assert len(calls) == 3
    assert "HTTP 404" not in (rain / "coverage.json").read_text(encoding="utf-8")


def _fake_rows(calls):
    def read_hour(source, end_utc, cfg, polygon, weights):
        calls.append(end_utc)
        return {
            "end_utc": end_utc.isoformat().replace("+00:00", "Z"), "coverage": 1.0, "mm": 0.0,
            "status": "ok", "source_url": "https://example.test/ok", "sha256": "a" * 64,
        }

    return read_hour


def test_default_buffer_is_rain_dry_hours(make_config, monkeypatch):
    config = make_config("dataset: ..\nrain:\n  dry_hours: 2\n")
    config.parent.parent.joinpath("wob_regions.gpkg").touch()
    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))
    calls = []
    monkeypatch.setattr(precip, "read_hour", _fake_rows(calls))
    args = ["--config", str(config), "stage4", "--start", "2026-03-08T00:00Z", "--end-exclusive", "2026-03-08T02:00Z"]
    assert precip.main(args) == 0
    assert len(calls) == 6
    calls.clear()
    assert precip.main([*args, "--buffer-hours", "0"]) == 0
    assert len(calls) == 2


def test_resume_keeps_verified_rows_without_a_report_and_drops_only_tampered_rows(make_config, monkeypatch):
    config = make_config()
    config.parent.parent.joinpath("wob_regions.gpkg").touch()
    monkeypatch.setattr(precip, "load_roi", lambda *a: box(0, 0, 1, 1))
    calls = []
    monkeypatch.setattr(precip, "read_hour", _fake_rows(calls))
    args = [
        "--config", str(config), "stage4", "--start", "2026-03-08T00:00Z",
        "--end-exclusive", "2026-03-08T03:00Z", "--resume",
    ]
    assert precip.main(args) == 0
    rain = config.parent / "rain"
    (rain / "coverage.json").unlink()
    monthly = rain / "stage4" / "2026-03.csv"
    monthly.write_text(monthly.read_text(encoding="utf-8").replace(",0.0,1.0,", ",9.9,1.0,", 1), encoding="utf-8")
    calls.clear()
    assert precip.main(args) == 0
    assert calls == [datetime(2026, 3, 8, 1, tzinfo=UTC)]
    assert json.loads((rain / "coverage.json").read_text(encoding="utf-8"))["months"]["2026-03"]["counts"] == {"ok": 3}


def _reply(status, headers=None):
    reply = response(status)
    reply.headers.update(headers or {})
    return reply


def _fake_clock(monkeypatch):
    now = [0.0]
    sleeps = []

    def sleep(sec):
        sleeps.append(sec)
        now[0] += sec

    monkeypatch.setattr(precip, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(precip, "_RATE_LIMITER", precip._RateLimiter())
    return now, sleeps


@pytest.mark.parametrize(("status", "header", "expected"), [
    (429, "7", 7.0),
    (503, "7", 7.0),
    (429, "9999", 300.0),
    (429, "date+60", 60.0),
    (429, "date-60", 0.0),
])
def test_retry_after_is_parsed_and_capped(status, header, expected):
    if header.startswith("date"):
        header = formatdate(time.time() + int(header[4:]), usegmt=True)
    reply = _reply(status, {"Retry-After": header})
    assert precip._retry_after(reply, 300) == pytest.approx(expected, abs=5)


@pytest.mark.parametrize("headers", [{"Retry-After": "soon"}, {}])
def test_retry_after_absent_or_garbage_is_none(headers):
    assert precip._retry_after(_reply(429, headers), 300) is None


def test_retry_after_pauses_other_workers_too(monkeypatch):
    now, sleeps = _fake_clock(monkeypatch)
    replies = iter((_reply(503, {"Retry-After": "20"}), _reply(200)))
    monkeypatch.setattr(precip.requests, "get", lambda url, **kw: next(replies))
    rain = {"rate_limit_per_s": 1000, "retries": 1, "backoff_s": 1}
    assert precip._download("https://example.test", rain) == b""
    # A different worker asking after the 503 must still wait out the shared pause.
    assert now[0] >= 20.0
    precip._RATE_LIMITER.pause_until(now[0] + 5)
    start = now[0]
    precip._RATE_LIMITER.wait(1000)
    assert now[0] - start == pytest.approx(5.0)


def test_retry_after_without_header_uses_backoff(monkeypatch):
    now, sleeps = _fake_clock(monkeypatch)
    replies = iter((_reply(429), _reply(200)))
    monkeypatch.setattr(precip.requests, "get", lambda url, **kw: next(replies))
    rain = {"rate_limit_per_s": 1000, "retries": 1, "backoff_s": 3}
    precip._download("https://example.test", rain)
    assert 3 in sleeps


def test_workers_reuse_one_session_each_with_user_agent(monkeypatch):
    sessions = []

    class FakeSession:
        def __init__(self):
            self.headers = {}
            sessions.append(self)
            self.calls = 0

        def get(self, url, **kw):
            self.calls += 1
            return response(200, b"ok")

    precip._LOCAL.__dict__.clear()
    monkeypatch.setattr(precip.requests, "Session", FakeSession)
    rain = {"rate_limit_per_s": 1000}
    for _ in range(3):
        assert precip._download("https://example.test", rain) == b"ok"
    assert len(sessions) == 1 and sessions[0].calls == 3
    assert sessions[0].headers["User-Agent"] == precip.USER_AGENT
    assert "flood-sr-precip" in precip.USER_AGENT
    worker = threading.Thread(target=lambda: precip._download("https://example.test", rain))
    worker.start()
    worker.join()
    assert len(sessions) == 2
    precip._LOCAL.__dict__.clear()
