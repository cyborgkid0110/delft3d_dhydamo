"""Storm windows, selected forcings and leakage-free splits for the sub1 SR event catalogue."""

import csv
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import Counter, namedtuple
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from functools import partial
from pathlib import Path

import yaml

from . import sr_precip as precip
from .sr_common import ConfigError, StageError, atomic_json, cli, file_sha256, fingerprint, run_stage, safe_id, safe_join, stage_lock, valid_stage

HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
CLASS_ORDER = ("extreme", "heavy", "moderate")
SOURCES = ("mrms", "stage4")
DEFAULT_QUOTAS = {"train": 30, "val": 12, "test": 8}
MM_DIGITS = 6
BC_TOLERANCE_MM = 1e-6
SYNTHETIC_EPOCH = "2000-01-01T12:00:00Z"
PFDS_URL = "https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/fe_text_mean.csv?lat={lat}&lon={lon}&data=depth&units=metric&series=pds"
PFDS_UNITS = {"millimeters": 1.0, "inches": 25.4}
PFDS_POINT_TOLERANCE_DEG = 0.05
CANDIDATE_COLUMNS = (
    "rank", "storm_id", "start_utc", "end_utc", "duration_s", "total_mm", "peak_mm_h", "intensity_class", "eligible", "reasons",
)
UNCERTAINTY = {
    "mrms": "MRMS Pass2 hours were read only inside the Stage IV storm window; rain outside it was not examined.",
    "stage4": "Hourly Stage IV basin mean over the complete selected window; MRMS could not supply every hour.",
    "atlas14": "Point depth from NOAA Atlas 14 applied uniformly over the basin and the block; the real temporal pattern is unknown.",
}

_hr = precip._utc_hour
_stamp = precip._stamp
Scan = namedtuple("Scan", "windows rejected")


@dataclass(frozen=True)
class Screen:
    dry_hours: int
    wet_mm: float
    heavy_mm_h: float
    extreme_mm_h: float
    max_storm_h: int


def _rain(cfg):
    return cfg["rain"] if isinstance(cfg.get("rain"), dict) else cfg


def screen(cfg):
    rain = _rain(cfg)
    try:
        return Screen(
            int(rain.get("dry_hours", 6)), float(rain.get("wet_mm_h", 0.1)), float(rain.get("heavy_mm_h", 10)),
            float(rain.get("extreme_mm_h", 25)), int(rain.get("max_storm_h", 3)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid rain screening values: {exc}") from exc


def quotas(cfg):
    counts = _rain(cfg).get("split_counts", DEFAULT_QUOTAS)
    if not isinstance(counts, dict) or not counts or not all(isinstance(v, int) and v >= 0 for v in counts.values()) or not sum(counts.values()):
        raise ConfigError("rain.split_counts must map split names to nonnegative counts with a positive total")
    return {safe_id(k): v for k, v in counts.items()}


def intensity_class(peak_mm_h, s):
    return "extreme" if peak_mm_h >= s.extreme_mm_h else "heavy" if peak_mm_h >= s.heavy_mm_h else "moderate"


# --- storm windows -------------------------------------------------------------

def _hourly(series):
    out = {}
    for end, mm in series.items() if hasattr(series, "items") else series:
        mm = None if mm is None else float(mm)
        out[_hr(end)] = mm if mm is not None and math.isfinite(mm) and mm >= 0 else None
    return out


def _storm(first, last, hours):
    span = [first + i * HOUR for i in range((last - first) // HOUR + 1)]
    known = [hours[h] for h in span if hours.get(h) is not None]
    return {
        "start_utc": _stamp(first - HOUR), "end_utc": _stamp(last), "duration_s": len(span) * 3600,
        "hourly_mm": [hours.get(h) for h in span], "total_mm": round(math.fsum(known), MM_DIGITS), "peak_mm_h": max(known),
    }


def scan(series, dry_hours, wet_mm, max_hours=None, bounds=None):
    """Split a continuous hourly series (end_utc -> mm, None unknown) into eligible and rejected storms."""
    hours = _hourly(series)
    limits = None if bounds is None else tuple(_hr(b) for b in bounds)
    clusters = []
    for h in sorted(h for h, mm in hours.items() if mm is not None and mm >= wet_mm):
        if clusters and h - clusters[-1][-1] <= dry_hours * HOUR:
            clusters[-1].append(h)
        else:
            clusters.append([h])
    result = Scan([], [])
    for cluster in clusters:
        first, last = cluster[0], cluster[-1]
        storm = _storm(first, last, hours)
        around = [first - i * HOUR for i in range(1, dry_hours + 1)] + [last + i * HOUR for i in range(1, dry_hours + 1)]
        reasons = [
            reason for reason, bad in (
                ("outside_study_limits", limits is not None and (first - HOUR < limits[0] or last > limits[1])),
                ("unknown_hour", None in storm["hourly_mm"]),
                ("incomplete_separation", any(hours.get(h) is None for h in around)),
                ("too_long", max_hours is not None and storm["duration_s"] > max_hours * 3600),
            ) if bad
        ]
        if reasons:
            result.rejected.append({**storm, "reasons": reasons})
        else:
            result.windows.append(storm)
    return result


def windows(series, dry_hours, wet_mm, max_hours=None, bounds=None):
    return scan(series, dry_hours, wet_mm, max_hours, bounds).windows


def _window_hours(c):
    start = _hr(c["start_utc"])
    return [start + (i + 1) * HOUR for i in range(c["duration_s"] // 3600)]


def _storm_id(c):
    return f"storm_{_hr(c['start_utc']):%Y%m%dT%H%MZ}"


def select(candidates, cfg):
    """Rank storms by total, peak, then UTC, dropping long, duplicate and overlapping windows."""
    s = screen(cfg)
    ranked, taken = [], set()
    for c in sorted(candidates, key=lambda c: (-c["total_mm"], -c["peak_mm_h"], c["start_utc"])):
        hours = _window_hours(c)
        if c["duration_s"] > s.max_storm_h * 3600 or taken.intersection(hours):
            continue
        taken.update(hours)
        ranked.append({**c, "storm_id": _storm_id(c), "intensity_class": intensity_class(c["peak_mm_h"], s), "rank": len(ranked) + 1})
    return ranked


# --- MRMS resolution -------------------------------------------------------------

def _gaps(rows):
    return "; ".join(f"{r['end_utc']} {r['status']}: {r.get('error')}" for r in rows if r["status"] != "ok")


def resolve_window(candidate, read, wet_mm):
    """MRMS over the candidate's hours, else the complete Stage IV window; read(source, end_utc) returns one hourly row."""
    start, ends = _hr(candidate["start_utc"]), _window_hours(candidate)
    mrms = [read("mrms", end) for end in ends]
    stage4, source, rows, reason = [], "mrms", mrms, None
    if any(r["status"] != "ok" for r in mrms):
        reason = f"mrms unavailable ({_gaps(mrms)})"
        stage4 = [read("stage4", end) for end in ends]
        source, rows = "stage4", stage4
        if any(r["status"] != "ok" for r in stage4):
            return {"outcome": "rejected", "reason": f"mrms and stage4 are both incomplete ({_gaps(stage4)})", "mrms_rows": mrms, "stage4_rows": stage4}
    mm = [r["mm"] for r in rows]
    wet = [i for i, v in enumerate(mm) if v >= wet_mm]
    if not wet:
        return {"outcome": "rejected", "reason": f"{source} is dry or below the wet threshold over the window", "mrms_rows": mrms, "stage4_rows": stage4}
    lo, hi = wet[0], wet[-1]
    return {
        "outcome": "accepted", "source": source, "start_utc": _stamp(start + lo * HOUR), "end_utc": _stamp(start + (hi + 1) * HOUR),
        "hourly_mm": mm[lo:hi + 1], "fallback_reason": reason, "mrms_rows": mrms, "stage4_rows": stage4,
    }


# --- Atlas 14 --------------------------------------------------------------------

def parse_pfds(text, durations=(1, 2, 3)):
    """Parse a PFDS mean-estimate CSV export into (metadata, [(duration_h, return_period_y, depth_mm)])."""
    lines = [ln.strip() for ln in text.splitlines()]
    if not lines or not lines[0].startswith("Point precipitation frequency estimates"):
        raise StageError("not a PFDS precipitation frequency export")
    unit = re.search(r"\((\w+)\)", lines[0])
    if not unit or unit[1] not in PFDS_UNITS:
        raise StageError(f"PFDS export units not understood: {lines[0]!r}")

    def field(prefix):
        return next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith(prefix)), None)

    try:
        meta = {
            "units": unit[1], "version": lines[1], "series": field("Time series type:"), "project_area": field("Project area:"),
            "latitude": float(field("Latitude:").split()[0]), "longitude": float(field("Longitude:").split()[0]),
        }
        header = next(ln for ln in lines if ln.startswith("by duration for ARI"))
        periods = [int(v) for v in header.split(":", 1)[1].split(",") if v.strip()]
    except (AttributeError, ValueError, StopIteration, IndexError) as exc:
        raise StageError(f"PFDS export lacks coordinates or the return-period header: {exc}") from exc
    minutes = {"min": 1, "hr": 60, "day": 1440}
    depth = {}
    for ln in lines:
        label, sep, rest = ln.partition(":,")
        m = re.fullmatch(r"(\d+)-(min|hr|day)", label)
        if sep and m:
            depth[Fraction(int(m[1]) * minutes[m[2]], 60)] = [float(v) for v in rest.split(",")]
    rows = []
    for d in durations:
        values = depth.get(d)
        if values is None or len(values) != len(periods):
            raise StageError(f"PFDS export lacks a complete {d}-hr duration row")
        rows += [(d, rp, v * PFDS_UNITS[unit[1]]) for rp, v in zip(periods, values)]
    return meta, rows


def _centroid(rain):
    point = rain.get("atlas14_centroid")
    if not isinstance(point, dict) or not all(isinstance(point.get(k), (int, float)) for k in ("lat", "lon")):
        raise ConfigError("rain.atlas14_centroid needs numeric lat and lon")
    return point


def fetch_pfds(cfg):
    rain = _rain(cfg)
    point = _centroid(rain)
    url = rain.get("atlas14_data_url", PFDS_URL).format(lat=point["lat"], lon=point["lon"])
    return precip._download(url, rain)


def _atlas_table(text, durations, periods):
    reader = csv.reader(io.StringIO(text))
    if next(reader, None) != ["duration_h", "return_period_y", "depth_mm"]:
        raise StageError("Atlas 14 table header must be duration_h,return_period_y,depth_mm")
    table = {}
    try:
        for d, rp, depth in reader:
            key, value = (int(d), int(rp)), float(depth)
            if key in table or not math.isfinite(value) or value <= 0:
                raise StageError(f"Atlas 14 table has a duplicate or non-positive row {key}")
            table[key] = value
    except ValueError as exc:
        raise StageError(f"Atlas 14 table has a malformed row: {exc}") from exc
    missing = [(d, rp) for d in durations for rp in periods if (d, rp) not in table]
    if missing:
        raise StageError(f"Atlas 14 table lacks rows {missing}")
    table = {k: table[k] for k in sorted(table) if k[0] in durations and k[1] in periods}
    rows = [(d, rp, table[d, rp]) for d in durations for rp in periods]
    if any(a[2] >= b[2] for a, b in zip(rows, rows[1:]) if a[0] == b[0]) or any(
        table[d, rp] >= table[e, rp] for d, e in zip(durations, durations[1:]) for rp in periods
    ):
        raise StageError("Atlas 14 depths must increase with return period and duration")
    return table


def read_atlas14(path, durations, periods):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StageError(f"Atlas 14 table {path} is missing or unreadable (run sr_events atlas14): {exc}") from exc
    return _atlas_table(text, tuple(sorted(durations)), tuple(sorted(periods)))


# --- events, BC files and splits ---------------------------------------------------

def _event(s, *, start, hourly_mm, source, storm_id, event_id=None, synthetic=False, return_period=None, fallback=None):
    mm = [round(float(v), MM_DIGITS) for v in hourly_mm]
    start = _hr(start)
    return {
        "id": safe_id(event_id or f"obs_{start:%Y%m%dT%H%MZ}"), "storm_id": safe_id(storm_id), "start_utc": _stamp(start),
        "end_utc": _stamp(start + len(mm) * HOUR), "duration_s": len(mm) * 3600, "hourly_mm": mm,
        "total_mm": round(math.fsum(mm), MM_DIGITS), "peak_mm_h": max(mm), "intensity_class": intensity_class(max(mm), s),
        "source": source, "synthetic": synthetic, "return_period_y": return_period, "fallback_reason": fallback,
    }


def _bc_text(event):
    mm = event["hourly_mm"]
    if not mm or event["duration_s"] != 3600 * len(mm) or not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in mm):
        raise StageError(f"event {event.get('id')!r} needs finite nonnegative hourly depths covering duration_s")
    start = _hr(event["start_utc"])
    midnight = start.replace(hour=0)
    t0 = int((start - midnight).total_seconds())
    rate = [f"{v * 24:.12g}" for v in mm]
    rows = [f"{t0} {rate[0]}", *(f"{t0 + 3600 * (i + 1)} {r}" for i, r in enumerate(rate))]
    head = [
        "# written by sr_events", "[General]", "fileVersion = 1.01", "fileType    = boundConds", "", "[Forcing]",
        "name              = global", "function          = timeseries", "timeInterpolation = block-To", "offset            = 0.0",
        "factor            = 1.0", "quantity          = time", f"unit              = seconds since {midnight:%Y-%m-%d} 00:00:00",
        "quantity          = rainfall", "unit              = mm day-1",
    ]
    return "\n".join([*head, *rows, ""])


def _bc_errors(text, event):
    forcing = [b for b in re.split(r"^\[", text, flags=re.M)[1:] if b.lower().startswith("forcing]")]
    if len(forcing) != 1:
        return [f"expected one [Forcing] block, found {len(forcing)}"]
    kv, rows = [], []
    for ln in forcing[0].splitlines()[1:]:
        ln = ln.split("#")[0].strip()
        if "=" in ln:
            k, v = ln.split("=", 1)
            kv.append((k.strip().lower(), v.strip()))
        elif ln:
            try:
                rows.append([float(x) for x in ln.split()])
            except ValueError:
                return [f"non-numeric BC row {ln!r}"]

    def get(key):
        return [v for k, v in kv if k == key]

    errs = []
    start = _hr(event["start_utc"])
    t0 = start.hour * 3600
    if get("name") != ["global"] or get("function") != ["timeseries"]:
        errs.append("BC must be name=global function=timeseries")
    if get("timeinterpolation") != ["block-To"]:
        errs.append("BC timeInterpolation must be block-To")
    if get("quantity") != ["time", "rainfall"] or get("unit") != [f"seconds since {start:%Y-%m-%d} 00:00:00", "mm day-1"]:
        errs.append("BC quantities or units are not seconds since event-day midnight and mm day-1")
    if any(len(r) != 2 for r in rows) or len(rows) != len(event["hourly_mm"]) + 1:
        return errs + ["BC needs one initial row and one row per hour"]
    t = [r[0] for r in rows]
    rate = [r[1] for r in rows]
    if any(b <= a for a, b in zip(t, t[1:])):
        errs.append("BC times are not strictly increasing")
    if t[0] != t0 or t[-1] != t0 + event["duration_s"]:
        errs.append(f"BC spans {t[0]:g}..{t[-1]:g} s, expected {t0}..{t0 + event['duration_s']}")
    integral = sum(rate[i] * (t[i] - t[i - 1]) / 86400 for i in range(1, len(rows)))
    if abs(integral - math.fsum(event["hourly_mm"])) > BC_TOLERANCE_MM:
        errs.append(f"BC integral {integral:.9g} mm != hourly total {math.fsum(event['hourly_mm']):.9g}")
    if rate[0] != rate[1]:
        errs.append("BC initial row must repeat the first hour's rate")
    return errs


def _write_bytes(path, data):
    path = Path(path)
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return True


def _write_text(path, text):
    return _write_bytes(path, text.encode("utf-8"))


def _write_json(path, data):
    data = json.loads(json.dumps(data))
    try:
        if json.loads(Path(path).read_text(encoding="utf-8")) == data:
            return False
    except (OSError, ValueError):
        pass
    atomic_json(path, data)
    return True


def write_bc(event, path):
    text = _bc_text(event)
    if errs := _bc_errors(text, event):
        raise StageError(f"event {event['id']!r} BC failed its own check: {'; '.join(errs)}")
    _write_text(path, text)


def _apportion(total, weights):
    """Largest-remainder shares of total over weights; ties go to the earlier key."""
    keys, wsum = list(weights), sum(weights.values())
    if not wsum:
        return dict.fromkeys(keys, 0)
    exact = {k: Fraction(total * weights[k], wsum) for k in keys}
    out = {k: math.floor(v) for k, v in exact.items()}
    for k in sorted(keys, key=lambda k: (-(exact[k] - out[k]), keys.index(k)))[: total - sum(out.values())]:
        out[k] += 1
    return out


def _plan(events, quota):
    ids = [e["id"] for e in events]
    if len(set(ids)) != len(ids):
        raise StageError("duplicate event ids")
    groups = {}
    for e in sorted(events, key=lambda e: e["id"]):
        groups.setdefault(e["storm_id"], []).append(e)
    n = len(events)
    targets = dict(quota) if n == sum(quota.values()) else _apportion(n, quota)
    order = sorted(targets, key=lambda s: (targets[s], s))
    kind = {g: min((e["intensity_class"] for e in es), key=CLASS_ORDER.index) for g, es in groups.items()}
    pool = Counter()
    for g, es in groups.items():
        pool[kind[g]] += len(es)
    wanted = {}
    for s in order[:-1]:
        wanted[s] = _apportion(targets[s], {c: pool[c] for c in CLASS_ORDER})
        pool.subtract(wanted[s])
    wanted[order[-1]] = {c: pool[c] for c in CLASS_ORDER}
    return groups, kind, targets, order, wanted


def _take(queue, room):
    for i, g in enumerate(queue):
        if len(g[1]) <= room:
            return queue.pop(i)
    return None


def split_events(events, seed, quotas):
    """Assign each storm group to one split, stratified by intensity, observed storms first into holdouts."""
    groups, kind, targets, order, wanted = _plan(events, quotas)
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    observed = {c: [(g, groups[g]) for g in names if kind[g] == c and not any(e["synthetic"] for e in groups[g])] for c in CLASS_ORDER}
    synthetic = [(g, groups[g]) for g in names if any(e["synthetic"] for e in groups[g])]
    assignment = {}

    def give(split, picked):
        for e in picked[1]:
            assignment[e["id"]] = split
        return len(picked[1])

    for s in order[:-1]:
        room = targets[s]
        for c in CLASS_ORDER:
            want = wanted[s][c]
            while want > 0 and room > 0 and (picked := _take(observed[c], min(want, room))):
                taken = give(s, picked)
                want, room = want - taken, room - taken
        while room > 0:
            pools = sorted((c for c in CLASS_ORDER if observed[c]), key=lambda c: -len(observed[c]))
            picked = next((p for c in pools if (p := _take(observed[c], room))), None) or _take(synthetic, room)
            if picked is None:
                break
            room -= give(s, picked)
    for _, es in [p for c in CLASS_ORDER for p in observed[c]] + synthetic:
        for e in es:
            assignment[e["id"]] = order[-1]
    return assignment


def split_report(events, assignment, quotas):
    _, kind, targets, order, wanted = _plan(events, quotas)
    got = Counter((assignment[e["id"]], kind[e["storm_id"]]) for e in events)
    return {
        "requested": dict(quotas), "targets": targets, "actual": {s: sum(assignment[e["id"]] == s for e in events) for s in quotas},
        "by_class": {s: {c: got[s, c] for c in CLASS_ORDER} for s in order},
        "infeasible": [
            {"split": s, "class": c, "wanted": wanted[s][c], "got": got[s, c]}
            for s in order for c in CLASS_ORDER if got[s, c] != wanted[s][c]
        ],
    }


# --- stage 4 input ---------------------------------------------------------------

def _rain_dir(cfg):
    return safe_join(cfg["sr_root"], "rain")


Series = namedtuple("Series", "mm rows by_source study buffer inputs")


def _obs(row, source):
    return {
        "end_utc": row["end_utc"], "mm": float(row["mm"]), "coverage": float(row["coverage"]), "status": "ok",
        "source": source, "source_url": row["source_url"], "sha256": row["sha256"], "error": None,
    }


def load_series(cfg):
    """Merge R/rain/<source>/YYYY-MM.csv per hour, first rain.sources entry winning; the one seam to replace with sr_precip's merge helper."""
    rain, base = _rain(cfg), _rain_dir(cfg)
    sources, report_path = tuple(rain.get("sources", SOURCES)), base / "coverage.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        key, buffer = report["fingerprint"], int(report["buffer_hours"])
        start, stop = _hr(report["requested_start_utc"]), _hr(report["requested_end_utc"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StageError(f"precipitation coverage report {report_path} is missing or unreadable (run sr_precip): {exc}") from exc
    first, last = start - (buffer - 1) * HOUR, stop + buffer * HOUR
    ends = [first + i * HOUR for i in range((last - first) // HOUR + 1)]
    by_source, months = {}, {}
    for source in sources:
        found = {}
        for path in sorted((base / source).glob("????-??.csv")):
            months[f"{source}/{path.name}"] = file_sha256(path)
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames == list(precip.CSV_COLUMNS):
                    found.update({_hr(r["end_utc"]): r for r in reader if r["row_sha256"] == precip._row_check(key, r)})
        by_source[source] = {e: _obs(found[e], source) for e in ends if e in found and found[e]["status"] == "ok" and found[e]["mm"] != ""}
    rows = {e: next((by_source[s][e] for s in sources if e in by_source[s]), None) for e in ends}
    inputs = {"fingerprint": key, "sources": list(sources), "coverage_sha256": file_sha256(report_path), "months": months}
    return Series({e: r and r["mm"] for e, r in rows.items()}, rows, by_source, (start, stop), buffer, inputs)


def _select(cfg, args):
    s, rain = screen(cfg), _rain(cfg)
    series = load_series(cfg)
    study, buffer, inputs = series.study, series.buffer, series.inputs
    total = len(series.mm)
    unknown = sum(v is None for v in series.mm.values())
    limit = float(rain.get("max_unknown_fraction", 0.02))
    if unknown / total > limit:
        raise StageError(
            f"{unknown} of {total} hourly precipitation values are unknown ({unknown / total:.1%} > {limit:.1%}): "
            "treat this as a data outage, retry sr_precip --resume instead of selecting"
        )
    found = scan(series.mm, s.dry_hours, s.wet_mm, s.max_storm_h, study)
    ranked = select(found.windows, cfg)
    for c in ranked:
        ends = _window_hours(c)
        c["sources"] = [series.rows[h]["source"] for h in ends]
        c["observations"] = {src: [rows.get(h) for h in ends] for src, rows in series.by_source.items()}
    sensitivity = [
        {
            "wet_mm_h": wet, "dry_hours": dry,
            "eligible": len(scan(series.mm, dry, wet, s.max_storm_h, study).windows),
        }
        for wet in (s.wet_mm / 2, s.wet_mm, s.wet_mm * 2) for dry in (s.dry_hours - 1, s.dry_hours, s.dry_hours + 1)
    ]
    selected = {
        "version": 1,
        "screening": {"dry_hours": s.dry_hours, "wet_mm_h": s.wet_mm, "heavy_mm_h": s.heavy_mm_h, "extreme_mm_h": s.extreme_mm_h, "max_storm_h": s.max_storm_h},
        "study": {"start_utc": _stamp(study[0]), "end_utc": _stamp(study[1]), "buffer_hours": buffer},
        "inputs": inputs,
        "counts": {
            "expected_hours": total, "unknown_hours": unknown, "storms": len(found.windows) + len(found.rejected),
            "eligible": len(ranked), "rejected": dict(Counter(r for x in found.rejected for r in x["reasons"])),
            "by_class": dict(Counter(c["intensity_class"] for c in ranked)),
        },
        "sensitivity": sensitivity,
        "ranked": ranked,
    }
    rows = [[c["rank"], c["storm_id"], c["start_utc"], c["end_utc"], c["duration_s"], c["total_mm"], c["peak_mm_h"], c["intensity_class"], "true", ""] for c in ranked]
    for x in found.rejected:
        rows.append(["", _storm_id(x), x["start_utc"], x["end_utc"], x["duration_s"], x["total_mm"], x["peak_mm_h"], intensity_class(x["peak_mm_h"], s), "false", ";".join(x["reasons"])])
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CANDIDATE_COLUMNS)
    writer.writerows(rows)
    rain_dir = _rain_dir(cfg)
    _write_text(rain_dir / "candidates.csv", out.getvalue())
    _write_json(rain_dir / "selected.json", selected)
    print(f"select: {len(ranked)} eligible storms, rejected {selected['counts']['rejected']}, {unknown} unknown hours")


# --- resolve -----------------------------------------------------------------------

def _roi(cfg):
    roi_file, sep, layer = cfg.get("roi_layer", "wob_regions.gpkg:white_oak_sub1").partition(":")
    if not sep or not layer:
        raise ConfigError("roi_layer must be a dataset-relative GPKG path followed by :layer")
    return precip.load_roi(safe_join(cfg["dataset"], roi_file), layer)


def _resolve_key(cfg, selected_path):
    rain = _rain(cfg)
    return fingerprint([selected_path], {
        "version": 1, "target": sum(quotas(cfg).values()), "wet_mm_h": screen(cfg).wet_mm,
        "coverage_min": rain.get("coverage_min", 0.99), "mrms_url": rain.get("mrms_url", precip.MRMS_URL),
        "stage4_url": rain.get("stage4_url", precip.STAGE4_URL),
    })


def _load_selected(cfg):
    path = _rain_dir(cfg) / "selected.json"
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageError(f"{path} is missing or unreadable (run sr_events select): {exc}") from exc


def _resolve(cfg, args):
    s, target = screen(cfg), sum(quotas(cfg).values())
    path, selected = _load_selected(cfg)
    root, key = _rain_dir(cfg) / "resolved", _resolve_key(cfg, path)
    if args.redo:
        with stage_lock(root.with_name(".resolved.redo.lock")):
            shutil.rmtree(root, ignore_errors=True)

    def build(stage):
        live = partial(precip.read_hour, cfg=cfg, polygon=_roi(cfg), weights={})
        outcomes, accepted = [], 0
        for cand in selected["ranked"]:
            if accepted >= target:
                break
            index = {end: i for i, end in enumerate(_window_hours(cand))}

            def read(source, end, cand=cand, index=index):
                return cand["observations"].get(source, [None] * len(index))[index[end]] or live(source, end)

            out = resolve_window(cand, read, s.wet_mm)
            outcomes.append({"rank": cand["rank"], "storm_id": cand["storm_id"], **out})
            accepted += out["outcome"] == "accepted"
        atomic_json(stage / "resolved.json", {"key": key, "target": target, "accepted": accepted, "outcomes": outcomes})
        ranks = [o["rank"] for o in outcomes]
        return {
            "ranked_order": ranks == sorted(set(ranks)),
            "target_met_or_candidates_exhausted": accepted == target or len(outcomes) == len(selected["ranked"]),
            "every_hour_read": all(len(o["mrms_rows"]) == len(selected["ranked"][o["rank"] - 1]["hourly_mm"]) for o in outcomes),
        }

    ran = run_stage(root, key, build)
    print("resolve: " + ("done" if ran else "unchanged (valid)"))


# --- publish -------------------------------------------------------------------------

def _atlas_paths(cfg):
    rain_dir = _rain_dir(cfg)
    return rain_dir / "atlas14.csv", rain_dir / "atlas14.json", rain_dir / "atlas14_source.csv"


def _synthetic(cfg, s, need):
    syn = _rain(cfg).get("synthetic", {})
    if need <= 0 or not syn.get("enabled", False):
        return []
    durations, periods = tuple(sorted(syn.get("durations_h", (1, 2, 3)))), tuple(sorted(syn.get("return_periods_y", (10, 25, 50, 100, 200, 500))))
    csv_path, meta_path, _ = _atlas_paths(cfg)
    table = read_atlas14(csv_path, durations, periods)
    epoch = _hr(syn.get("epoch_utc", SYNTHETIC_EPOCH))
    designs = [(i, d, rp) for i, (d, rp) in enumerate(sorted(table))]
    chosen = sorted(random.Random(cfg.get("seed", 0)).sample(designs, min(need, len(designs))))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    out = []
    for i, d, rp in chosen:
        name = f"{d}h_{rp}y"
        event = _event(
            s, start=epoch + i * DAY, hourly_mm=[table[d, rp] / d] * d, source="atlas14", storm_id=f"atlas14_{d}h",
            event_id=f"syn_atlas14_{name}", synthetic=True, return_period=rp,
        )
        prov = {
            "design": {"duration_h": d, "return_period_y": rp, "depth_mm": table[d, rp], "block": "uniform depth/duration", "epoch_utc": event["start_utc"], "sibling_group": event["storm_id"]},
            "atlas14": {**meta, "table_sha256": file_sha256(csv_path)},
        }
        out.append((event, prov))
    return out


def _observed(cfg, s, selected, resolved):
    by_rank = {c["rank"]: c for c in selected["ranked"]}
    out = []
    for o in resolved["outcomes"]:
        if o["outcome"] != "accepted":
            continue
        c = by_rank[o["rank"]]
        event = _event(
            s, start=o["start_utc"], hourly_mm=o["hourly_mm"], source=o["source"], storm_id=o["storm_id"], fallback=o["fallback_reason"],
        )
        prov = {
            "selection": {
                "rank": c["rank"], "candidate_start_utc": c["start_utc"], "candidate_end_utc": c["end_utc"],
                "catalogue_hourly_mm": c["hourly_mm"], "catalogue_sources": c["sources"], "screening": selected["screening"],
            },
            "observations": {"catalogue": c["observations"], "mrms": o["mrms_rows"], "stage4": o["stage4_rows"]},
        }
        out.append((event, prov))
    return out


def _landuse_calibrated(cfg):
    params = cfg.get("params")
    if isinstance(params, Path) and params.is_file():
        value = (yaml.safe_load(params.read_text(encoding="utf-8")) or {}).get("calibrated", False)
        if not isinstance(value, bool):
            raise ConfigError(f"{params} 'calibrated' must be true or false")
        return value
    return False


def _publish(cfg, args):
    s, quota = screen(cfg), quotas(cfg)
    target = sum(quota.values())
    rain_dir = _rain_dir(cfg)
    sel_path, selected = _load_selected(cfg)
    root = rain_dir / "resolved"
    if not valid_stage(root, _resolve_key(cfg, sel_path)):
        raise StageError(f"{root} is missing or stale for the current selection (run sr_events resolve)")
    resolved = json.loads((root / "resolved.json").read_text(encoding="utf-8"))
    pairs = _observed(cfg, s, selected, resolved)[:target]
    real = len(pairs)
    pairs += _synthetic(cfg, s, target - real)
    pairs.sort(key=lambda p: (p[0]["synthetic"], p[0]["start_utc"], p[0]["id"]))
    events = [e for e, _ in pairs]
    split = split_events(events, cfg.get("seed", 0), quota) if events else {}
    for e in events:
        e["split"] = split[e["id"]]
        e["bc"], e["provenance"] = f"rain/{e['id']}.bc", f"rain/provenance/{e['id']}.json"
        e["bc_sha256"] = hashlib.sha256(_bc_text(e).encode("utf-8")).hexdigest()
    counts = {name: sum(e["split"] == name for e in events) for name in quota}
    doc = {
        "version": 1, "domain": "sub1", "crs": precip.METRIC_CRS, "dt_s": int(cfg.get("dt_s", 900)), "seed": cfg.get("seed", 0),
        "split_counts": counts, "landuse_calibrated": _landuse_calibrated(cfg), "events": events,
    }
    events_text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120)
    events_path, state = rain_dir / "events.yaml", cfg["sr_root"] / "campaign_state.json"
    old = yaml.safe_load(events_path.read_text(encoding="utf-8")) if events_path.is_file() else {}
    if state.exists() and (not events_path.is_file() or events_path.read_text(encoding="utf-8") != events_text):
        raise StageError(f"{state} exists: the catalogue is frozen and publish would change it")
    atlas_csv = _atlas_paths(cfg)[0]
    report = {
        "split": split_report(events, split, quota) if events else {"requested": dict(quota), "actual": counts, "infeasible": []},
        "shortfall": {"target": target, "real": real, "synthetic": len(events) - real, "missing": target - len(events)},
        "by_source": dict(Counter(e["source"] for e in events)),
        "fallbacks": {e["id"]: e["fallback_reason"] for e in events if e["fallback_reason"]},
        "inputs": {"selected_sha256": file_sha256(sel_path), "atlas14_sha256": file_sha256(atlas_csv) if any(e["synthetic"] for e in events) else None},
        "events_yaml_sha256": hashlib.sha256(events_text.encode("utf-8")).hexdigest(),
    }
    with stage_lock(rain_dir / ".events.lock"):
        for (event, prov) in pairs:
            write_bc(event, safe_join(cfg["sr_root"], event["bc"]))
            _write_json(safe_join(cfg["sr_root"], event["provenance"]), {
                "id": event["id"], "source": event["source"], "synthetic": event["synthetic"], "storm_id": event["storm_id"],
                "fallback_reason": event["fallback_reason"], "window": {k: event[k] for k in ("start_utc", "end_utc", "duration_s", "hourly_mm")},
                "uncertainty": UNCERTAINTY[event["source"]], "bc_sha256": event["bc_sha256"], **prov,
            })
        for stale in {e["id"] for e in old.get("events", [])} - {e["id"] for e in events}:
            for rel in (f"rain/{stale}.bc", f"rain/provenance/{stale}.json"):
                safe_join(cfg["sr_root"], rel).unlink(missing_ok=True)
        _write_text(events_path, events_text)
        _write_json(rain_dir / "catalogue_report.json", report)
    print(f"publish: {len(events)} events ({real} observed, {len(events) - real} synthetic), splits {counts}, missing {target - len(events)}")


# --- verify --------------------------------------------------------------------------

def verify_catalogue(cfg):
    s, quota = screen(cfg), quotas(cfg)
    path = _rain_dir(cfg) / "events.yaml"
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        events = doc["events"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        raise StageError(f"cannot read catalogue {path}: {exc}") from exc
    errs = []
    for key, want in (("version", 1), ("domain", "sub1"), ("crs", precip.METRIC_CRS), ("dt_s", int(cfg.get("dt_s", 900))), ("seed", cfg.get("seed", 0))):
        if doc.get(key) != want:
            errs.append(f"{key} is {doc.get(key)!r}, expected {want!r}")
    if not isinstance(doc.get("landuse_calibrated"), bool):
        errs.append("landuse_calibrated must be a boolean")
    if not events or len(events) > sum(quota.values()):
        errs.append(f"expected 1..{sum(quota.values())} events, found {len(events)}")
    ids = [e.get("id") for e in events]
    if len(set(ids)) != len(ids):
        errs.append("duplicate event ids")
    max_s = min(s.max_storm_h * 3600, int(cfg.get("max_duration_s", 10**9)))
    seen = {}
    for e in events:
        eid = e.get("id")
        try:
            safe_id(eid)
            mm, dur = e["hourly_mm"], e["duration_s"]
            start = _hr(e["start_utc"])
            if dur != 3600 * len(mm) or dur > max_s or dur % int(doc["dt_s"]):
                errs.append(f"{eid}: duration_s {dur} is illegal for {len(mm)} hourly values")
            if e["end_utc"] != _stamp(start + dur * timedelta(seconds=1)):
                errs.append(f"{eid}: end_utc does not match start_utc + duration_s")
            if abs(e["total_mm"] - math.fsum(mm)) > BC_TOLERANCE_MM or e["peak_mm_h"] != max(mm) or e["intensity_class"] != intensity_class(max(mm), s):
                errs.append(f"{eid}: total, peak or intensity class disagrees with hourly_mm")
            if (e["source"], e["synthetic"]) not in {("mrms", False), ("stage4", False), ("atlas14", True)}:
                errs.append(f"{eid}: invalid source/synthetic combination {e['source']!r}/{e['synthetic']!r}")
            if (e["source"] == "atlas14") != (e["return_period_y"] is not None) or (e["source"] == "stage4") != bool(e["fallback_reason"]):
                errs.append(f"{eid}: return_period_y or fallback_reason is inconsistent with source {e['source']!r}")
            if e["split"] not in quota:
                errs.append(f"{eid}: unknown split {e['split']!r}")
            seen.setdefault(e["storm_id"], set()).add(e["split"])
            if e["bc"] != f"rain/{eid}.bc" or e["provenance"] != f"rain/provenance/{eid}.json":
                errs.append(f"{eid}: bc or provenance path is not the canonical one")
            bc = safe_join(cfg["sr_root"], e["bc"])
            if not bc.is_file() or file_sha256(bc) != e["bc_sha256"]:
                errs.append(f"{eid}: BC file is missing or does not match bc_sha256")
            else:
                errs += [f"{eid}: {m}" for m in _bc_errors(bc.read_text(encoding="utf-8"), e)]
            prov = safe_join(cfg["sr_root"], e["provenance"])
            record = json.loads(prov.read_text(encoding="utf-8")) if prov.is_file() else {}
            if record.get("id") != eid or record.get("bc_sha256") != e["bc_sha256"] or record.get("source") != e["source"]:
                errs.append(f"{eid}: provenance file is missing or does not match the event")
        except (KeyError, TypeError, ValueError, ConfigError, OSError) as exc:
            errs.append(f"{eid}: malformed event ({exc!r})")
    errs += [f"storm {g} appears in splits {sorted(v)}" for g, v in seen.items() if len(v) > 1]
    actual = {name: sum(e.get("split") == name for e in events) for name in quota}
    if doc.get("split_counts") != actual:
        errs.append(f"split_counts {doc.get('split_counts')} != actual {actual}")
    intended = dict(quota) if len(events) == sum(quota.values()) else _apportion(len(events), quota)
    if actual != intended:
        try:
            infeasible = json.loads((_rain_dir(cfg) / "catalogue_report.json").read_text(encoding="utf-8"))["split"]["infeasible"]
        except (OSError, ValueError, KeyError, TypeError):
            infeasible = []
        if not infeasible:
            errs.append(f"split counts {actual} differ from the intended {intended} with no documented infeasible stratum")
    if errs:
        raise StageError("catalogue verification failed:\n  " + "\n  ".join(errs))
    return {"events": len(events), "split_counts": actual}


def _verify(cfg, args):
    print(f"verify: ok {verify_catalogue(cfg)}")


# --- atlas14 command -------------------------------------------------------------------

def _atlas14(cfg, args):
    rain = _rain(cfg)
    syn = rain.get("synthetic", {})
    durations, periods = tuple(sorted(syn.get("durations_h", (1, 2, 3)))), tuple(sorted(syn.get("return_periods_y", (10, 25, 50, 100, 200, 500))))
    raw = Path(args.export).read_bytes() if args.export else fetch_pfds(cfg)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StageError(f"PFDS export is not UTF-8: {exc}") from exc
    meta, rows = parse_pfds(text, durations)
    point = _centroid(rain)
    if abs(meta["latitude"] - point["lat"]) > PFDS_POINT_TOLERANCE_DEG or abs(meta["longitude"] - point["lon"]) > PFDS_POINT_TOLERANCE_DEG:
        raise StageError(f"PFDS point {meta['latitude']}, {meta['longitude']} is not the configured sub1 centroid {point}")
    table_text = "duration_h,return_period_y,depth_mm\n" + "".join(f"{d},{rp},{v:.6g}\n" for d, rp, v in rows if rp in periods)
    _atlas_table(table_text, durations, periods)
    csv_path, meta_path, source_path = _atlas_paths(cfg)
    _write_bytes(source_path, raw)
    _write_text(csv_path, table_text)
    _write_json(meta_path, {
        **meta, "source": str(args.export) if args.export else rain.get("atlas14_data_url", PFDS_URL),
        "source_sha256": hashlib.sha256(raw).hexdigest(), "table_sha256": file_sha256(csv_path), "durations_h": list(durations), "return_periods_y": list(periods),
    })
    print(f"atlas14: wrote {csv_path}")


def main(argv=None):
    commands = {
        "select": (_select, None),
        "resolve": (_resolve, lambda p: p.add_argument("--redo", action="store_true", help="discard the resolved stage and re-read MRMS")),
        "publish": (_publish, None),
        "verify": (_verify, None),
        "atlas14": (_atlas14, lambda p: p.add_argument("--export", help="validated PFDS CSV export; fetch live when omitted")),
    }
    return cli(__doc__, commands, argv)


if __name__ == "__main__":
    raise SystemExit(main())
