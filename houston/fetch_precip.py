"""
Download gauge-corrected radar precipitation (raw GRIB2, CONUS grid) for a time window.

  mrms     NOAA MRMS MultiSensor QPE 1-hour Pass2, AWS open data bucket noaa-mrms-pds
           (archive starts 2020-10-14).  raw/precip/mrms_01h/YYYYMMDD/*.grib2.gz
  stage4   NCEP Stage IV 1-hour, NOMADS (rolling ~8 days).
           raw/precip/stage4_01h/YYYYMMDD/st4_conus.YYYYMMDDHH.01h.grb2
  stage4-archive  Stage IV hourly source tar per day from water.noaa.gov (long archive)
                  raw/precip/stage4_archive/ncep_stage_iv_source_files_YYYYMMDD.tar
  mrms-nowcast  MRMS ANC final forecast (nowcast, forecast source 1)
  hrrr     HRRR forecast, APCP only via idx byte ranges, AWS noaa-hrrr-bdp-pds
           (forecast source 2).  raw/precip/hrrr/YYYYMMDD/hrrr.tHHz.fNN.apcp.grib2

Files are CONUS-wide and kept as downloaded; clip to the model area when reading.
Existing files are skipped, so reruns resume.

Run:  python fetch_precip.py mrms --start 2026-09-20 --end 2026-10-20
      python fetch_precip.py stage4 --start 2026-10-14 --end 2026-10-20
"""
import argparse
import datetime as dt
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OUT = Path(__file__).parent / "raw" / "precip"
S3 = "https://noaa-mrms-pds.s3.amazonaws.com/"
NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/pcpanl/prod/"
RETRIES = 6
TIMEOUT = 60

PRODUCTS = {
    "mrms": "CONUS/MultiSensor_QPE_01H_Pass2_00.00/",
    "mrms-nowcast": "CONUS/ANC_FinalForecast_00.00/",
}

session = requests.Session()


def get(url, **kw):
    for i in range(RETRIES):
        try:
            r = session.get(url, timeout=TIMEOUT, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.exceptions.RequestException as e:
            time.sleep(3 * (i + 1))
            last = e
    print(f"  failed {url}: {str(last)[:80]}")
    return None


def days(start, end):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def list_s3(prefix):
    keys, token = [], None
    while True:
        p = {"list-type": 2, "prefix": prefix}
        if token:
            p["continuation-token"] = token
        r = get(S3, params=p)
        if r is None:
            break
        keys += re.findall(r"<Key>([^<]+)</Key>", r.text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
        if not m:
            break
        token = m.group(1)
    return keys


def download(job):
    url, dest = job
    if dest.exists():
        return 0
    r = get(url)
    if r is None:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return len(r.content)


def jobs_mrms(product, start, end):
    sub = OUT / ("mrms_01h" if product == "mrms" else "mrms_nowcast")
    for d in days(start, end):
        for k in list_s3(f"{PRODUCTS[product]}{d:%Y%m%d}/"):
            if k.endswith(".grib2.gz"):
                yield S3 + k, sub / f"{d:%Y%m%d}" / k.rsplit("/", 1)[1]


def jobs_stage4(start, end):
    for d in days(start, end):
        for h in range(24):
            name = f"st4_conus.{d:%Y%m%d}{h:02d}.01h.grb2"
            yield f"{NOMADS}pcpanl.{d:%Y%m%d}/{name}", OUT / "stage4_01h" / f"{d:%Y%m%d}" / name


def jobs_stage4_archive(start, end):
    for d in days(start, end):
        name = f"ncep_stage_iv_source_files_{d:%Y%m%d}.tar"
        yield (f"https://water.noaa.gov/resources/downloads/precip/stageIV/{d:%Y/%m/%d}/{name}",
               OUT / "stage4_archive" / name)


HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"


def download_hrrr(job):
    """Fetch only the total-accumulation APCP message of one HRRR forecast hour."""
    d, cyc, fh, dest = job
    if dest.exists():
        return 0
    base = f"{HRRR}hrrr.{d:%Y%m%d}/conus/hrrr.t{cyc:02d}z.wrfsfcf{fh:02d}.grib2"
    idx = get(base + ".idx")
    if idx is None:
        return 0
    lines = idx.text.splitlines()
    for n, l in enumerate(lines):
        if ":APCP:surface:0-" in l and "acc fcst" in l or (fh == 1 and ":APCP:surface:" in l and "0-1 hour" in l):
            start = int(l.split(":")[1])
            end = int(lines[n + 1].split(":")[1]) - 1 if n + 1 < len(lines) else ""
            r = get(base, headers={"Range": f"bytes={start}-{end}"})
            if r is None:
                return 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return len(r.content)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["mrms", "stage4", "stage4-archive", "mrms-nowcast", "hrrr"])
    today = dt.date.today()
    ap.add_argument("--start", type=dt.date.fromisoformat, default=today - dt.timedelta(days=30))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=today)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.source == "hrrr":
        jobs = [(d, c, fh, OUT / "hrrr" / f"{d:%Y%m%d}" / f"hrrr.t{c:02d}z.f{fh:02d}.apcp.grib2")
                for d in days(args.start, args.end) for c in (0, 6, 12, 18)
                for fh in range(1, 49 if c in (0, 6, 12, 18) else 19)]
        fn = download_hrrr
    elif args.source == "stage4-archive":
        jobs, fn = list(jobs_stage4_archive(args.start, args.end)), download
    elif args.source == "stage4":
        jobs = list(jobs_stage4(args.start, args.end))
    else:
        jobs = list(jobs_mrms(args.source, args.start, args.end))
    if args.source not in ("hrrr", "stage4-archive"):
        fn = download
    print(f"{len(jobs)} files for {args.source} {args.start}..{args.end}")
    total = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for n, size in enumerate(ex.map(fn, jobs), 1):
            total += size
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
