"""Read verified hourly precipitation and publish area-weighted Stage IV partitions."""

import csv
import gzip
import hashlib
import json
import math
import os
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import partial
from itertools import groupby
from threading import Lock, local

import geopandas as gpd
import numpy as np
import requests
from pyproj import Transformer
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.windows import Window, from_bounds
from shapely import segmentize
from shapely.geometry import box
from shapely.ops import transform

from .sr_common import ConfigError, SrError, atomic_json, cli, fingerprint, safe_join, stage_lock


STAGE4_URL = "https://mesonet.agron.iastate.edu/archive/data/{yyyy}/{mm}/{dd}/stage4/ST4.{yyyymmddhh}.01h.grib"
MRMS_PRODUCT = "MultiSensor_QPE_01H_Pass2"
MRMS_URL = f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/{MRMS_PRODUCT}_00.00/"
METRIC_CRS = "EPSG:32140"
HOUR = timedelta(hours=1)
COLUMNS = ("end_utc", "mm", "coverage", "status", "source_url", "sha256", "error")
CSV_COLUMNS = (*COLUMNS, "row_sha256")
TIME_UNIT_S = {0: 60, 1: 3600, 2: 86400, 10: 10800, 11: 21600, 12: 43200, 13: 1, 254: 1}
WEIGHTS_LOCK = Lock()


class InvalidPrecip(SrError):
    pass


class HourUnavailable(SrError):
    pass


def _utc_hour(value):
    try:
        hour = datetime.fromisoformat(value) if isinstance(value, str) else value
        hour = hour.replace(tzinfo=UTC) if hour.tzinfo is None else hour.astimezone(UTC)
        if any((hour.minute, hour.second, hour.microsecond)):
            raise ValueError
    except (AttributeError, ValueError, TypeError) as exc:
        raise ConfigError(f"expected an hourly UTC timestamp, got {value!r}") from exc
    return hour


def _stamp(hour):
    return hour.isoformat().replace("+00:00", "Z")


def _url(source, hour, rain):
    if source == "stage4":
        return rain.get("stage4_url", STAGE4_URL).format(
            yyyy=hour.strftime("%Y"), mm=hour.strftime("%m"), dd=hour.strftime("%d"),
            yyyymmddhh=hour.strftime("%Y%m%d%H"),
        )
    if source == "mrms":
        base = rain.get("mrms_url", MRMS_URL).rstrip("/")
        return f"{base}/{hour:%Y%m%d}/MRMS_{MRMS_PRODUCT}_00.00_{hour:%Y%m%d-%H%M%S}.grib2.gz"
    raise ConfigError(f"unknown hourly precipitation source {source!r}")


USER_AGENT = "flood-sr-precip/1.0 (research batch download)"
PAUSE_STATUSES = (429, 503)
_REQUESTS_GET = requests.get
_LOCAL = local()


class _RateLimiter:
    def __init__(self):
        self.last = -math.inf
        self.resume = -math.inf
        self.lock = Lock()

    def pause_until(self, deadline):
        """Hold every worker, not just the caller, until this monotonic time."""
        with self.lock:
            self.resume = max(self.resume, deadline)

    def wait(self, rate):
        with self.lock:
            delay = max(self.last + 1 / rate, self.resume) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


_RATE_LIMITER = _RateLimiter()


def _get(url, timeout):
    """GET over this thread's keep-alive session; a replaced requests.get is the test seam."""
    if requests.get is not _REQUESTS_GET:
        return requests.get(url, timeout=timeout)
    session = getattr(_LOCAL, "session", None)
    if session is None:
        session = _LOCAL.session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
    return session.get(url, timeout=timeout)


def _retry_after(response, cap):
    """Seconds the server asked us to wait (delta or HTTP date), capped; None if absent or unparsable."""
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError, IndexError):
            return None
    return min(max(seconds, 0.0), cap) if math.isfinite(seconds) else None


def _download(url, rain):
    rate = float(rain.get("rate_limit_per_s", 1))
    retries = int(rain.get("retries", 6))
    timeout = float(rain.get("timeout_s", 60))
    backoff = float(rain.get("backoff_s", 2))
    retry_after_max = float(rain.get("retry_after_max_s", 300))
    if not math.isfinite(rate) or rate <= 0:
        raise ConfigError("rain.rate_limit_per_s must be positive")
    if retries < 0 or not math.isfinite(timeout) or timeout <= 0 or not math.isfinite(backoff) or backoff < 0:
        raise ConfigError("invalid rain retries, timeout_s or backoff_s")
    if not math.isfinite(retry_after_max) or retry_after_max < 0:
        raise ConfigError("rain.retry_after_max_s must be nonnegative")
    for attempt in range(retries + 1):
        _RATE_LIMITER.wait(rate)
        pause = None
        try:
            response = _get(url, timeout)
            status = response.status_code
            if status == 200:
                return response.content
            error = f"HTTP {status}"
            retryable = status in (408, 429) or 500 <= status <= 599
            if status in PAUSE_STATUSES:
                pause = _retry_after(response, retry_after_max)
        except requests.RequestException as exc:
            error = str(exc)
            retryable = True
        if not retryable or attempt == retries:
            raise HourUnavailable(f"{url}: {error}")
        if pause is None:
            time.sleep(min(backoff * (2 ** min(attempt, 16)), 60))
        else:
            _RATE_LIMITER.pause_until(time.monotonic() + pause)


def _stage4_duration(tags, grib, end, start):
    if grib[7] == 1:
        # GRIB1 section 1 carries the accumulation range that GDAL omits from band tags.
        pds = grib[8:]
        unit, p1, p2, range_type = pds[17:21]
        seconds = TIME_UNIT_S[unit]
        return (
            pds[8] == 61 and range_type == 4
            and (p2 - p1) * seconds == 3600 and start + p2 * seconds == end
        )
    if tags["GRIB_PDS_PDTN"] != "8":
        return False
    pdt = list(map(int, tags["GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES"].split()))
    # GRIB2 template 4.8 declares the interval end and one accumulation range.
    return (
        pdt[:2] == [1, 8] and pdt[21] == 1 and pdt[23] == 1
        and datetime(*pdt[15:21], tzinfo=UTC).timestamp() == end
        and pdt[26] * TIME_UNIT_S[pdt[25]] == 3600
        and start + pdt[8] * TIME_UNIT_S[pdt[7]] + 3600 == end
    )


def _validate_hour(dataset, grib, source, hour):
    if dataset.count != 1:
        raise InvalidPrecip("expected one GRIB precipitation band")
    tags = dataset.tags(1)
    try:
        end = int(tags["GRIB_VALID_TIME"].split()[0])
        start = int(tags["GRIB_REF_TIME"].split()[0])
        element = tags["GRIB_ELEMENT"]
        unit = tags["GRIB_UNIT"]
        if source == "stage4":
            valid = (
                element in {"APCP", "APCP01"}
                and unit in {"[mm]", "[kg/(m^2)]", "[kg/m^2]"}
                and _stage4_duration(tags, grib, end, start)
            )
        else:
            # NOAA MRMS discipline 209, category 6, number 37 identifies the 60-minute Pass2 product.
            valid = (
                grib[7] == 2 and element == MRMS_PRODUCT and unit == "[mm]" and start == end
                and tags["GRIB_PDS_PDTN"] == "0" and tags["GRIB_DISCIPLINE"] == "209"
                and tags["GRIB_PDS_TEMPLATE_ASSEMBLED_VALUES"].split()[:2] == ["6", "37"]
            )
    except (KeyError, ValueError, IndexError, OverflowError) as exc:
        raise InvalidPrecip(f"{source}: missing or malformed precipitation metadata") from exc
    if not valid or end != hour.timestamp():
        raise InvalidPrecip(f"{source}: expected hourly accumulation in mm ending {_stamp(hour)}")


@contextmanager
def _open_hour(blob, source, hour):
    try:
        grib = gzip.decompress(blob) if blob.startswith(b"\x1f\x8b") else blob
        if len(grib) < 12 or not grib.startswith(b"GRIB") or grib[7] not in (1, 2) or not grib.endswith(b"7777"):
            raise InvalidPrecip("response is not a complete GRIB file")
        with MemoryFile(grib) as mem, mem.open(driver="GRIB") as dataset:
            _validate_hour(dataset, grib, source, hour)
            yield dataset
    except (RasterioError, OSError, EOFError, zlib.error) as exc:
        raise InvalidPrecip(f"unreadable GRIB: {exc}") from exc


def hourly_source(source: str, end_utc, cfg) -> bytes:
    """Return verified archive bytes, retaining any gzip wrapper."""
    hour = _utc_hour(end_utc)
    rain = cfg.get("rain", {})
    blob = _download(_url(source, hour, rain), rain)
    with _open_hour(blob, source, hour):
        return blob


def load_roi(path, layer):
    try:
        frame = gpd.read_file(path, layer=layer)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"cannot read precipitation ROI {path}:{layer}: {exc}") from exc
    if frame.empty or frame.crs is None:
        raise ConfigError(f"precipitation ROI {path}:{layer} needs geometry and a CRS")
    return frame.to_crs(METRIC_CRS).geometry.union_all()


def _overlaps(dataset, polygon):
    affine = dataset.transform
    to_grid = Transformer.from_crs(METRIC_CRS, dataset.crs, always_xy=True)
    to_metric = Transformer.from_crs(dataset.crs, METRIC_CRS, always_xy=True)
    roi_bounds = to_grid.transform_bounds(*polygon.bounds, densify_pts=21)
    window = from_bounds(*roi_bounds, transform=affine)
    row0 = max(0, math.floor(window.row_off))
    row1 = min(dataset.height, math.ceil(window.row_off + window.height))
    col0 = max(0, math.floor(window.col_off))
    col1 = min(dataset.width, math.ceil(window.col_off + window.width))
    if row1 <= row0 or col1 <= col0:
        return None, None
    areas = np.zeros((row1 - row0, col1 - col0))
    for row in range(row0, row1):
        for col in range(col0, col1):
            west, north = affine * (col, row)
            east, south = affine * (col + 1, row + 1)
            pixel = segmentize(box(west, south, east, north), min(affine.a, -affine.e) / 8)
            metric_pixel = transform(to_metric.transform, pixel)
            areas[row - row0, col - col0] = polygon.intersection(metric_pixel).area
    return Window(col0, row0, col1 - col0, row1 - row0), areas


def basin_mean(dataset, polygon, weights):
    """Return (mm or None, valid area fraction) for an EPSG:32140 Shapely polygon and a grid cache."""
    affine = dataset.transform
    if dataset.crs is None or affine.b != 0 or affine.d != 0 or affine.a <= 0 or affine.e >= 0:
        raise InvalidPrecip("precipitation grid must have a CRS and be north-up without rotation")
    if polygon.geom_type not in ("Polygon", "MultiPolygon") or not polygon.is_valid or polygon.area <= 0:
        raise ConfigError("precipitation ROI must be a valid polygon with positive area")
    key = (dataset.crs.to_wkt(), tuple(affine), dataset.width, dataset.height, hashlib.sha256(polygon.wkb).hexdigest())
    with WEIGHTS_LOCK:
        if key not in weights:
            weights[key] = _overlaps(dataset, polygon)
        window, areas = weights[key]
    if window is None:
        return None, 0.0
    pixels = dataset.read(1, window=window, masked=True)
    data = pixels.data
    valid = (areas > 0) & ~np.ma.getmaskarray(pixels) & np.isfinite(data) & (data >= 0)
    covered = float(areas[valid].sum())
    if not covered:
        return None, 0.0
    coverage = min(covered / polygon.area, 1.0)
    if math.isclose(coverage, 1.0, rel_tol=1e-12):
        coverage = 1.0
    return float(np.dot(data[valid], areas[valid]) / covered), coverage


def _coverage_min(rain):
    threshold = float(rain.get("coverage_min", 0.99))
    if not 0 < threshold <= 1:
        raise ConfigError("rain.coverage_min must be in (0, 1]")
    return threshold


def read_hour(source: str, end_utc, cfg, polygon, weights) -> dict:
    """Read one selected hour. The row includes error detail for every retryable gap."""
    hour = _utc_hour(end_utc)
    rain = cfg.get("rain", {})
    threshold = _coverage_min(rain)
    url = _url(source, hour, rain)
    row = dict(end_utc=_stamp(hour), mm=None, coverage=None, status="ok", source_url=url, sha256=None)
    try:
        blob = _download(url, rain)
        row["sha256"] = hashlib.sha256(blob).hexdigest()
        with _open_hour(blob, source, hour) as dataset:
            mm, coverage = basin_mean(dataset, polygon, weights)
        row["coverage"] = coverage
        if coverage >= threshold:
            row["mm"] = mm
        else:
            row.update(status="partial", error=f"valid coverage {coverage:.6f} below {threshold:g}")
    except HourUnavailable as exc:
        row.update(status="unavailable", error=str(exc))
    except InvalidPrecip as exc:
        row.update(status="invalid", error=str(exc))
    return row


def _row_check(key, row):
    fields = [key, *("" if row.get(c) is None else str(row[c]) for c in COLUMNS)]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def _cached_rows(path, key):
    """Rows whose own checksum matches this fingerprint; a crash between CSV and report cannot orphan them."""
    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != list(CSV_COLUMNS):
                return {}
            return {
                row["end_utc"]: row for row in reader
                if row["row_sha256"] == _row_check(key, row)
            }
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        return {}


def _publish_month(path, rows, key):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(dict(row, row_sha256=_row_check(key, row)) for row in rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _stage4(cfg, args):
    rain = cfg.get("rain", {})
    start = _utc_hour(args.start or rain.get("start"))
    stop = _utc_hour(args.end_exclusive or rain.get("end_exclusive"))
    workers = int(rain.get("max_concurrency", 2))
    buffer_hours = int(rain.get("dry_hours", 0)) if args.buffer_hours is None else args.buffer_hours
    if stop <= start or buffer_hours < 0 or workers < 1:
        raise ConfigError("expected a positive date range and concurrency, and a nonnegative buffer")
    roi_file, sep, layer = cfg.get("roi_layer", "wob_regions.gpkg:white_oak_sub1").partition(":")
    if not sep or not layer:
        raise ConfigError("roi_layer must be a dataset-relative GPKG path followed by :layer")
    roi_path = safe_join(cfg["dataset"], roi_file)
    polygon = load_roi(roi_path, layer)
    folder = safe_join(cfg["sr_root"], "rain/stage4")
    report_path = safe_join(cfg["sr_root"], "rain/coverage.json")
    key = fingerprint([roi_path], {
        "version": 2, "layer": layer, "metric_crs": METRIC_CRS, "coverage_min": _coverage_min(rain),
        "stage4_url": rain.get("stage4_url", STAGE4_URL),
    })
    buffer = buffer_hours * HOUR
    first = start - buffer + HOUR
    n_hours = (stop + buffer - first) // HOUR + 1
    hours = (first + i * HOUR for i in range(n_hours))
    read = partial(read_hour, "stage4", cfg=cfg, polygon=polygon, weights={})
    with stage_lock(folder / ".lock"), ThreadPoolExecutor(max_workers=workers) as pool:
        months = {}
        if args.resume:
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if report.get("fingerprint") == key:
                    months = report["months"]
            except (OSError, ValueError, KeyError, AttributeError):
                pass
        report = {
            "fingerprint": key, "requested_start_utc": _stamp(start), "requested_end_utc": _stamp(stop),
            "buffer_hours": buffer_hours, "months": months,
        }
        for month, group in groupby(hours, key=lambda hour: hour.strftime("%Y-%m")):
            path = folder / f"{month}.csv"
            rows = _cached_rows(path, key) if args.resume else {}
            pending = [hour for hour in group if rows.get(_stamp(hour), {}).get("status") != "ok"]
            for row in pool.map(read, pending):
                rows[row["end_utc"]] = row
            ordered = [rows[end] for end in sorted(rows)]
            if pending:
                _publish_month(path, ordered, key)
            months[month] = {
                "counts": dict(Counter(row["status"] for row in ordered)),
                "gaps": {
                    row["end_utc"]: {"status": row["status"], "error": row.get("error", "")}
                    for row in ordered if row["status"] != "ok"
                },
            }
            atomic_json(report_path, report)
        atomic_json(report_path, report)


def _stage4_args(parser):
    parser.add_argument("--start", help="UTC start of the first interval")
    parser.add_argument("--end-exclusive", help="UTC cutoff for interval starts (included as the final ending hour)")
    parser.add_argument(
        "--buffer-hours", type=int, default=None,
        help="extra hours before and after the requested interval (default: rain.dry_hours from the config)",
    )
    parser.add_argument("--resume", action="store_true", help="reuse verified hours and retry gaps")


def main(argv=None):
    return cli(__doc__, {"stage4": (_stage4, _stage4_args)}, argv)


if __name__ == "__main__":
    raise SystemExit(main())
