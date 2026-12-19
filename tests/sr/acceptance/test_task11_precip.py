import csv
import gzip
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from tool.scripts import sr_common as sr
from tool.scripts import sr_precip as precip


FEB_MIDNIGHT = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)


def read_csv_map(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["end_utc"]: row for row in csv.DictReader(fh)}


@pytest.fixture
def precip_env(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    roi = box(0, 0, 1000, 1000)
    gpd.GeoDataFrame(geometry=[roi], crs="EPSG:32140").to_file(dataset / "wob_regions.gpkg", layer="white_oak_sub1")
    cfg = tmp_path / "config.yaml"
    cfg.write_text("dataset: dataset\nrain:\n  max_concurrency: 1\n", encoding="utf-8")
    calls, status_by_hour = [], {}

    def fake_read(source, end_utc, cfg, polygon, weights):
        stamp = end_utc.isoformat().replace("+00:00", "Z")
        calls.append(stamp)
        status = status_by_hour.get(stamp, "ok")
        base = {"end_utc": stamp, "status": status, "source_url": f"https://example.test/{stamp}"}
        if status == "ok":
            return {**base, "mm": 0.0, "coverage": 1.0, "sha256": "1" * 64}
        if status == "partial":
            return {**base, "mm": None, "coverage": 0.4, "sha256": "2" * 64, "error": "below threshold"}
        return {**base, "mm": None, "coverage": None, "sha256": None, "error": "HTTP 503"}

    monkeypatch.setattr(precip, "read_hour", fake_read)
    return cfg, dataset / "sr" / "rain", calls, status_by_hour


def test_buffer_hours_and_month_boundary_split(precip_env):
    cfg, rain_root, calls, status_by_hour = precip_env
    status_by_hour["2026-02-01T00:00:00Z"] = "unavailable"
    status_by_hour["2026-02-01T01:00:00Z"] = "partial"
    args = [
        "--config", str(cfg), "stage4",
        "--start", "2026-01-31T23:00Z", "--end-exclusive", "2026-02-01T01:00Z",
        "--buffer-hours", "1", "--resume",
    ]
    assert precip.main(args) == 0
    assert calls == [
        "2026-01-31T23:00:00Z",
        "2026-02-01T00:00:00Z",
        "2026-02-01T01:00:00Z",
        "2026-02-01T02:00:00Z",
    ]
    jan = read_csv_map(rain_root / "stage4" / "2026-01.csv")
    feb = read_csv_map(rain_root / "stage4" / "2026-02.csv")
    assert list(jan) == ["2026-01-31T23:00:00Z"]
    assert jan["2026-01-31T23:00:00Z"]["mm"] == "0.0"
    assert list(feb) == ["2026-02-01T00:00:00Z", "2026-02-01T01:00:00Z", "2026-02-01T02:00:00Z"]
    assert feb["2026-02-01T00:00:00Z"]["mm"] == ""
    assert feb["2026-02-01T01:00:00Z"]["mm"] == ""
    assert feb["2026-02-01T02:00:00Z"]["mm"] == "0.0"

    status_by_hour.clear()
    calls.clear()
    assert precip.main(args) == 0
    assert calls == ["2026-02-01T00:00:00Z", "2026-02-01T01:00:00Z"]


def test_crash_after_csv_replace_before_report_preserves_verified_hours(precip_env, monkeypatch):
    cfg, rain_root, calls, status_by_hour = precip_env
    status_by_hour["2026-02-01T01:00:00Z"] = "unavailable"
    args = [
        "--config", str(cfg), "stage4",
        "--start", "2026-01-31T23:00Z", "--end-exclusive", "2026-02-01T01:00Z", "--resume",
    ]
    assert precip.main(args) == 0
    feb_path = rain_root / "stage4" / "2026-02.csv"
    verified_midnight = read_csv_map(feb_path)["2026-02-01T00:00:00Z"]
    assert verified_midnight["status"] == "ok"

    status_by_hour.clear()
    calls.clear()
    with monkeypatch.context() as scoped:
        scoped.setattr(precip, "atomic_json", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            precip.main(args)
    assert calls == ["2026-02-01T01:00:00Z"]

    status_by_hour["2026-02-01T00:00:00Z"] = "unavailable"
    calls.clear()
    assert precip.main(args) == 0
    reloaded = read_csv_map(feb_path)
    assert reloaded["2026-02-01T00:00:00Z"] == verified_midnight, f"lost verified hour on resume; refetched {calls}"
    assert reloaded["2026-02-01T01:00:00Z"]["status"] == "ok"


def test_reprojected_fractional_overlap_and_weight_caching():
    roi = box(940000, 4220000, 940500, 4220500)
    with MemoryFile() as mem, mem.open(
        driver="GTiff", width=4, height=4, count=1, dtype="float32", nodata=-9999,
        crs="EPSG:4326", transform=from_origin(-95.60, 29.90, 0.04, 0.04),
    ) as ds:
        grid = np.array(
            [[10, 20, 30, 40], [5, 15, 25, 35], [1, 2, 3, 4], [8, 9, 10, 11]],
            dtype="float32",
        )
        ds.write(grid, 1)
        weights = {}
        mm1, cov1 = precip.basin_mean(ds, roi, weights)
        assert len(weights) == 1
        assert cov1 == pytest.approx(1.0)
        mm2, cov2 = precip.basin_mean(ds, roi, weights)
        assert (mm1, cov1) == (mm2, cov2)


def test_rate_limit_and_429_retry_spacing(monkeypatch):
    now = [0.0]
    timestamps = []
    statuses = iter((429, 500, 404))

    def fake_sleep(sec):
        now[0] += sec

    def fake_get(url, *, timeout):
        timestamps.append(now[0])
        return SimpleNamespace(status_code=next(statuses), content=b"")

    monkeypatch.setattr(precip, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=fake_sleep))
    monkeypatch.setattr(precip, "_RATE_LIMITER", type(precip._RATE_LIMITER)())
    monkeypatch.setattr(precip.requests, "get", fake_get)
    cfg = {"rain": {"rate_limit_per_s": 2, "backoff_s": 1, "retries": 2}}
    with pytest.raises(precip.HourUnavailable, match="HTTP 404"):
        precip.hourly_source("stage4", FEB_MIDNIGHT, cfg)
    assert timestamps == [0.0, 1.0, 3.0]


def test_roi_path_escape_is_rejected(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text("dataset: dataset\nroi_layer: ../outside.gpkg:layer\n", encoding="utf-8")
    code = precip.main(["--config", str(cfg), "stage4", "--start", "2026-02-01", "--end-exclusive", "2026-02-02"])
    assert code == 1


def test_grib_validation_rejects_html_corrupt_gzip_and_24h(monkeypatch):
    bad_payloads = [
        b"<html>503 Service Unavailable</html>",
        b"\x1f\x8btruncated-gzip",
        gzip.compress(b"not-a-grib"),
        b"GRIB\0\0\0\x02no-end-marker",
    ]
    for payload in bad_payloads:
        monkeypatch.setattr(precip.requests, "get", lambda *a, p=payload, **kw: SimpleNamespace(status_code=200, content=p))
        with pytest.raises(precip.InvalidPrecip):
            precip.hourly_source("stage4", FEB_MIDNIGHT, {"rain": {"rate_limit_per_s": 10000}})


def test_row_checksum_tampering_missing_report_and_fingerprint_change(precip_env):
    cfg, rain_root, calls, _ = precip_env
    args = [
        "--config", str(cfg), "stage4",
        "--start", "2026-01-31T23:00Z", "--end-exclusive", "2026-02-01T02:00Z",
        "--buffer-hours", "0", "--resume",
    ]
    assert precip.main(args) == 0
    assert len(calls) == 3

    # Deleting coverage.json alone must rebuild report with zero refetches.
    (rain_root / "coverage.json").unlink()
    calls.clear()
    assert precip.main(args) == 0
    assert calls == []
    assert json.loads((rain_root / "coverage.json").read_text(encoding="utf-8"))["months"]["2026-02"]["counts"] == {"ok": 3}

    # Tampering one row invalidates only that row.
    feb = rain_root / "stage4" / "2026-02.csv"
    lines = feb.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[2] = lines[2].replace(",0.0,1.0,", ",7.5,1.0,", 1)
    feb.write_text("".join(lines), encoding="utf-8")
    calls.clear()
    assert precip.main(args) == 0
    assert calls == ["2026-02-01T01:00:00Z"]

    # Changing coverage_min changes the fingerprint and invalidates all cached rows.
    cfg.write_text("dataset: dataset\nrain:\n  max_concurrency: 1\n  coverage_min: 0.95\n", encoding="utf-8")
    calls.clear()
    assert precip.main(args) == 0
    assert len(calls) == 3


def test_429_honours_retry_after_and_pauses_rate_limiter(monkeypatch):
    now = [0.0]
    timestamps = []
    replies = iter((
        SimpleNamespace(status_code=429, headers={"Retry-After": "12"}, content=b""),
        SimpleNamespace(status_code=404, headers={}, content=b""),
    ))

    def fake_sleep(sec):
        now[0] += sec

    def fake_get(url, *, timeout):
        timestamps.append(now[0])
        return next(replies)

    monkeypatch.setattr(precip, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=fake_sleep))
    limiter = type(precip._RATE_LIMITER)()
    monkeypatch.setattr(precip, "_RATE_LIMITER", limiter)
    monkeypatch.setattr(precip.requests, "get", fake_get)
    cfg = {"rain": {"rate_limit_per_s": 2, "backoff_s": 1, "retries": 1}}
    with pytest.raises(precip.HourUnavailable, match="HTTP 404"):
        precip.hourly_source("stage4", FEB_MIDNIGHT, cfg)
    assert timestamps[1] - timestamps[0] >= 12.0, (
        f"429 Retry-After: 12 ignored; retried after {timestamps[1] - timestamps[0]:.2f}s"
    )


def test_real_session_path_honours_retry_after_sends_ua_and_pauses_sibling_thread():
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    lock = threading.Lock()
    hits = []
    sent_429 = [False]
    t_429 = [None]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            now = time.monotonic()
            ua = self.headers.get("User-Agent", "")
            with lock:
                first = not sent_429[0]
                if first:
                    sent_429[0] = True
                    t_429[0] = now
                hits.append((self.path, now, ua, self.client_address))
            if first:
                body = b"slow down"
                self.send_response(429)
                self.send_header("retry-after", "1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b"ok-payload"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    orig_limiter = precip._RATE_LIMITER
    precip._RATE_LIMITER = precip._RateLimiter()
    precip._LOCAL.__dict__.clear()
    try:
        rain = {"rate_limit_per_s": 50, "retries": 2, "backoff_s": 0.1, "retry_after_max_s": 5}
        base = f"http://127.0.0.1:{port}"
        sibling_result = []

        def run_first():
            assert precip._download(f"{base}/first", rain) == b"ok-payload"
            # Second call on the same thread should reuse the TCP connection via requests.Session.
            assert precip._download(f"{base}/reuse", rain) == b"ok-payload"

        def run_sibling():
            # Wait briefly so /first hits 429 and sets the shared pause_until deadline.
            time.sleep(0.15)
            sibling_result.append(precip._download(f"{base}/sibling", rain))

        t1 = threading.Thread(target=run_first)
        t2 = threading.Thread(target=run_sibling)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        assert not t1.is_alive() and not t2.is_alive()
        assert sibling_result == [b"ok-payload"]
    finally:
        server.shutdown()
        server.server_close()
        precip._RATE_LIMITER = orig_limiter
        precip._LOCAL.__dict__.clear()

    assert len(hits) == 4
    assert all(ua == precip.USER_AGENT for _, _, ua, _ in hits)
    # Every request after the 429 (including /sibling on another thread) must wait >= ~0.85s past t_429.
    after_429 = [ts - t_429[0] for path, ts, _, _ in hits[1:]]
    assert all(dt >= 0.85 for dt in after_429), f"sibling/retry bypassed Retry-After pause: {after_429}"
    # /first (retry) and /reuse ran on the same worker thread and should share a keep-alive client port.
    first_ports = [addr for path, _, _, addr in hits if path in ("/first", "/reuse")]
    assert len(set(first_ports)) == 1, f"expected keep-alive reuse on worker thread, got {first_ports}"


