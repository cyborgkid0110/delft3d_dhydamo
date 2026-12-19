"""Read verified hourly precipitation and publish area-weighted monthly partitions."""

import csv
import gzip
import hashlib
import json
import math
import os
import tempfile
import time
import zlib
from collections import ChainMap, Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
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

from .sr_common import ConfigError, SrError, atomic_json, cli, file_sha256, fingerprint, safe_join, stage_lock


STAGE4_URL = "https://mesonet.agron.iastate.edu/archive/data/{yyyy}/{mm}/{dd}/stage4/ST4.{yyyymmddhh}.01h.grib"
MRMS_PRODUCT = "MultiSensor_QPE_01H_Pass2"
MRMS_URL = f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/{MRMS_PRODUCT}_00.00/"
MRMS_START_UTC = datetime(2020, 10, 14, 20, 0, tzinfo=UTC)
SOURCE_DEFAULTS = {
    "mrms": {"rate_limit_per_s": 8, "max_concurrency": 8},
    "stage4": {"rate_limit_per_s": 1, "max_concurrency": 2},
}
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
_RATE_LIMITERS = {"stage4": _RATE_LIMITER, "mrms": _RateLimiter()}


def _source_rain(rain, source):
    if source not in SOURCE_DEFAULTS:
        raise ConfigError(f"unknown hourly precipitation source {source!r}")
    sources = rain.get("sources") or {}
    if not isinstance(sources, dict):
        raise ConfigError("rain.sources must be a mapping")
    override = sources.get(source) or {}
    if not isinstance(override, dict):
        raise ConfigError(f"rain.sources.{source} must be a mapping")
    merged = dict(SOURCE_DEFAULTS[source])
    merged.update({k: v for k, v in rain.items() if k != "sources"})
    merged.update(override)
    return merged


def _limiter(source):
    return _RATE_LIMITER if source in (None, "stage4") else _RATE_LIMITERS[source]


def _mrms_before_start(source, hour):
    if source == "mrms" and hour < MRMS_START_UTC:
        return f"before MRMS archive start ({_stamp(MRMS_START_UTC)})"
    return None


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


def _download(url, rain, limiter=None):
    limiter = _RATE_LIMITER if limiter is None else limiter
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
        limiter.wait(rate)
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
            limiter.pause_until(time.monotonic() + pause)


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
    rain = _source_rain(cfg.get("rain", {}), source)
    url = _url(source, hour, rain)
    reason = _mrms_before_start(source, hour)
    if reason:
        raise HourUnavailable(f"{url}: {reason}")
    blob = _download(url, rain, limiter=_limiter(source))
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
    rain = _source_rain(cfg.get("rain", {}), source)
    threshold = _coverage_min(rain)
    url = _url(source, hour, rain)
    row = dict(end_utc=_stamp(hour), mm=None, coverage=None, status="ok", source_url=url, sha256=None)
    reason = _mrms_before_start(source, hour)
    if reason:
        row.update(status="unavailable", error=reason)
        return row
    try:
        blob = _download(url, rain, limiter=_limiter(source))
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


def _roi_spec(cfg):
    roi_file, sep, layer = cfg.get("roi_layer", "wob_regions.gpkg:white_oak_sub1").partition(":")
    if not sep or not layer:
        raise ConfigError("roi_layer must be a dataset-relative GPKG path followed by :layer")
    return safe_join(cfg["dataset"], roi_file), layer


def _source_fingerprint(cfg, source, roi_path=None, layer=None):
    if roi_path is None or layer is None:
        roi_path, layer = _roi_spec(cfg)
    rain = _source_rain(cfg.get("rain", {}), source)
    options = {
        "version": 2, "layer": layer, "metric_crs": METRIC_CRS, "coverage_min": _coverage_min(rain),
    }
    if source == "stage4":
        options["stage4_url"] = rain.get("stage4_url", STAGE4_URL)
    else:
        options["source"] = source
        options["mrms_url"] = rain.get("mrms_url", MRMS_URL)
    return fingerprint([roi_path], options)


def _hour_range(rain, start=None, end_exclusive=None, buffer_hours=None):
    start_dt = _utc_hour(start or rain.get("start"))
    stop_dt = _utc_hour(end_exclusive or rain.get("end_exclusive"))
    buf = int(rain.get("dry_hours", 0)) if buffer_hours is None else int(buffer_hours)
    if stop_dt <= start_dt or buf < 0:
        raise ConfigError("expected a positive date range and a nonnegative buffer")
    buffer = buf * HOUR
    first = start_dt - buffer + HOUR
    n_hours = (stop_dt + buffer - first) // HOUR + 1
    return start_dt, stop_dt, buf, [first + i * HOUR for i in range(n_hours)]


def _read_report(report_path):
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_report(report_path, source, section):
    report = _read_report(report_path)
    sources = report.get("sources")
    sources = dict(sources) if isinstance(sources, dict) else {}
    sources[source] = section
    report["sources"] = sources
    if source == "stage4":
        report.update(section)
    atomic_json(report_path, report)


def _row_map(rows):
    if isinstance(rows, dict):
        return rows
    return {row["end_utc"]: row for row in rows}


def _verified_row(row, source):
    if not row or row.get("status") != "ok":
        return None
    raw_mm, raw_cov = row.get("mm"), row.get("coverage")
    if raw_mm in (None, "") or raw_cov in (None, ""):
        return None
    try:
        mm, cov = float(raw_mm), float(raw_cov)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(mm) and mm >= 0 and math.isfinite(cov)):
        return None
    return {
        "end_utc": row["end_utc"], "mm": mm, "coverage": cov, "status": "ok",
        "source": source, "source_url": row.get("source_url"), "sha256": row.get("sha256"), "error": "",
    }


def _gap_detail(row, label):
    if not row:
        return f"{label}: missing"
    detail = row.get("error") or row.get("status") or "unavailable"
    return f"{label}: {detail}"


def merge_series(mrms_rows, stage4_rows, hours=None, *, include_observations=False) -> list[dict]:
    """Merge verified MRMS and Stage IV rows, preferring MRMS and recording source per hour."""
    mrms = _row_map(mrms_rows)
    stage4 = _row_map(stage4_rows)
    stamps = sorted(set(mrms) | set(stage4)) if hours is None else [_stamp(_utc_hour(h)) for h in hours]
    merged = []
    for end_utc in stamps:
        m_row, s_row = mrms.get(end_utc), stage4.get(end_utc)
        m_obs = _verified_row(m_row, "mrms")
        s_obs = _verified_row(s_row, "stage4")
        picked = m_obs or s_obs or {
            "end_utc": end_utc, "mm": None, "coverage": None, "status": "unavailable",
            "source": None, "source_url": None, "sha256": None,
            "error": f"{_gap_detail(m_row, 'mrms')}; {_gap_detail(s_row, 'stage4')}",
        }
        if include_observations:
            picked = {**picked, "observations": {"mrms": m_obs, "stage4": s_obs}}
        merged.append(picked)
    return merged


@dataclass(frozen=True)
class MergedCatalogue:
    rows: list[dict]
    study: tuple[datetime, datetime]
    buffer_hours: int
    inputs: dict


def load_merged_series(cfg, start=None, end_exclusive=None, buffer_hours=None, *, include_details=False) -> list[dict] | MergedCatalogue:
    """Load verified hourly rows, optionally with source observations, study bounds and input hashes."""
    rain = cfg.get("rain", {})
    rain_dir = safe_join(cfg["sr_root"], "rain")
    report_path = rain_dir / "coverage.json"
    start = rain.get("start") if start is None else start
    end_exclusive = rain.get("end_exclusive") if end_exclusive is None else end_exclusive
    buffer_hours = rain.get("dry_hours") if buffer_hours is None else buffer_hours
    if None in (start, end_exclusive, buffer_hours):
        report = _read_report(report_path)
        sections = report.get("sources")
        sections = sections if isinstance(sections, dict) else {}
        study_report = ChainMap(*(section for section in (sections.get("stage4"), report, sections.get("mrms")) if isinstance(section, dict)))
        start = study_report.get("requested_start_utc") if start is None else start
        end_exclusive = study_report.get("requested_end_utc") if end_exclusive is None else end_exclusive
        buffer_hours = study_report.get("buffer_hours", 0) if buffer_hours is None else buffer_hours
    start_dt, stop_dt, buf, hours = _hour_range(rain, start, end_exclusive, buffer_hours)
    month_names = sorted({h.strftime("%Y-%m") for h in hours})
    roi_path, layer = _roi_spec(cfg)
    loaded, fingerprints, months = {}, {}, {}
    for source in ("mrms", "stage4"):
        folder = safe_join(cfg["sr_root"], f"rain/{source}")
        key = _source_fingerprint(cfg, source, roi_path, layer)
        fingerprints[source] = key
        rows = {}
        for month in month_names:
            path = folder / f"{month}.csv"
            rows.update(_cached_rows(path, key))
            if include_details and path.is_file():
                months[f"{source}/{path.name}"] = file_sha256(path)
        loaded[source] = rows
    merged = merge_series(loaded["mrms"], loaded["stage4"], hours=hours, include_observations=include_details)
    if not include_details:
        return merged
    inputs = {
        "fingerprints": fingerprints, "sources": list(fingerprints), "months": months,
        "coverage_sha256": file_sha256(report_path) if report_path.is_file() else None,
    }
    return MergedCatalogue(merged, (start_dt, stop_dt), buf, inputs)


def _catalogue(cfg, args, source=None):
    source = source or args.source
    rain = _source_rain(cfg.get("rain", {}), source)
    start, stop, buffer_hours, hours = _hour_range(rain, args.start, args.end_exclusive, args.buffer_hours)
    workers = int(rain["max_concurrency"])
    if workers < 1:
        raise ConfigError("rain max_concurrency must be positive")
    roi_path, layer = _roi_spec(cfg)
    polygon = load_roi(roi_path, layer)
    folder = safe_join(cfg["sr_root"], f"rain/{source}")
    report_path = safe_join(cfg["sr_root"], "rain/coverage.json")
    key = _source_fingerprint(cfg, source, roi_path, layer)
    read = partial(read_hour, source, cfg=cfg, polygon=polygon, weights={})
    with stage_lock(folder / ".lock"), ThreadPoolExecutor(max_workers=workers) as pool:
        months = {}
        if args.resume:
            existing = _read_report(report_path)
            prev = (existing.get("sources") or {}).get(source)
            if not isinstance(prev, dict) and source == "stage4":
                prev = existing
            if isinstance(prev, dict) and prev.get("fingerprint") == key and isinstance(prev.get("months"), dict):
                months = prev["months"]
        section = {
            "fingerprint": key, "requested_start_utc": _stamp(start), "requested_end_utc": _stamp(stop),
            "buffer_hours": buffer_hours, "months": months,
        }
        for month, group in groupby(hours, key=lambda hour: hour.strftime("%Y-%m")):
            path = folder / f"{month}.csv"
            rows = _cached_rows(path, key) if args.resume else {}
            pending = []
            for hour in group:
                cached = rows.get(_stamp(hour), {})
                if cached.get("status") == "ok":
                    continue
                pre = _mrms_before_start(source, hour)
                if pre and cached.get("status") == "unavailable" and cached.get("error") == pre:
                    continue
                pending.append(hour)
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
            _write_report(report_path, source, section)
        _write_report(report_path, source, section)


def _stage4(cfg, args):
    return _catalogue(cfg, args, source="stage4")


def _stage4_args(parser):
    parser.add_argument("--start", help="UTC start of the first interval")
    parser.add_argument("--end-exclusive", help="UTC cutoff for interval starts (included as the final ending hour)")
    parser.add_argument(
        "--buffer-hours", type=int, default=None,
        help="extra hours before and after the requested interval (default: rain.dry_hours from the config)",
    )
    parser.add_argument("--resume", action="store_true", help="reuse verified hours and retry gaps")


def _catalogue_args(parser):
    parser.add_argument("--source", choices=tuple(SOURCE_DEFAULTS), default="mrms", help="hourly archive source")
    _stage4_args(parser)


def main(argv=None):
    return cli(__doc__, {"catalogue": (_catalogue, _catalogue_args), "stage4": (_stage4, _stage4_args)}, argv)


if __name__ == "__main__":
    raise SystemExit(main())
