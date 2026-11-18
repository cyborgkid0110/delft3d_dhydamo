"""
Download USGS discharge (00060) and gage height (00065) for monitoring
locations inside the Houston model area from the new USGS Water Data OGC API
(https://api.waterdata.usgs.gov/ogcapi/v0), last 365 days by default.

Outputs under raw/usgs/:
  stations.gpkg              monitoring locations with Q and/or stage series
  continuous/<site>.csv      15-min values (long format)
  daily/<site>.csv           daily mean/min/max values (long format)

An API key lifts the hourly rate limit:  set USGS_API_KEY (api.waterdata.usgs.gov/signup)

Run:  python fetch_usgs.py [--days 365] [--no-continuous] [--buffer 0.05]
"""
import argparse
import datetime as dt
import os
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

BASE = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
HERE = Path(__file__).parent
OUT_DIR = HERE / "raw" / "usgs"
EXTENT_SHPS = [
    HERE / "houston_white_oak_bayou_v4_cleaned" / "output" / "2D_extent.shp",
    HERE / "region.shp",
]
PARAMS = ["00060", "00065"]
PAGE_LIMIT = 50000  # fewer requests: unauthenticated quota is only ~50/hour
TIMEOUT = 90
RETRIES = 6

API_KEY = "7KkGzBKTJWJdjd8bKLLL9JCjjNGmBtLnQKMmjGq6"  # paste your key here (do not commit it); falls back to env USGS_API_KEY

session = requests.Session()
if API_KEY or os.environ.get("USGS_API_KEY"):
    session.headers["X-Api-Key"] = API_KEY or os.environ["USGS_API_KEY"]


def get(url, params=None):
    """GET json with retry on DNS/connection errors and 429 rate limits."""
    for i in range(RETRIES):
        try:
            r = session.get(url, params=params, timeout=TIMEOUT)
        except requests.exceptions.RequestException as e:
            wait = 5 * (i + 1)
            print(f"  retry {i + 1}/{RETRIES} in {wait}s ({str(e)[:60]})")
            time.sleep(wait)
            continue
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 60))
            print(f"  rate limited, sleeping {wait}s")
            time.sleep(wait)
            continue
        if r.status_code >= 500:
            time.sleep(5 * (i + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on {url}")


def fetch_items(collection, **params):
    """Follow rel=next links; return list of GeoJSON features."""
    params = {"f": "json", "limit": PAGE_LIMIT, **params}
    data = get(f"{BASE}/{collection}/items", params)
    feats = list(data.get("features", []))
    while True:
        nxt = next((l["href"] for l in data.get("links", []) if l.get("rel") == "next"), None)
        if not nxt or not data.get("features"):
            break
        data = get(nxt)
        feats += data.get("features", [])
    return feats


def study_bbox(buffer):
    gs = [gpd.read_file(p).to_crs(4326) for p in EXTENT_SHPS if p.exists()]
    b = pd.DataFrame([g.total_bounds for g in gs])
    return (b[0].min() - buffer, b[1].min() - buffer, b[2].max() + buffer, b[3].max() + buffer)


def find_stations(bbox):
    """Monitoring locations in bbox that have discharge or gage height series."""
    feats = fetch_items("monitoring-locations", bbox=",".join(f"{x:.5f}" for x in bbox))
    sites = gpd.GeoDataFrame.from_features(feats, crs=4326)
    print(f"{len(sites)} monitoring locations in bbox")
    ids = set()
    for pc in PARAMS:
        meta = fetch_items("time-series-metadata", parameter_code=pc,
                           bbox=",".join(f"{x:.5f}" for x in bbox))
        for f in meta:
            ids.add((f["properties"]["monitoring_location_id"], pc))
    have = pd.DataFrame(sorted(ids), columns=["id", "parameter_code"])
    summary = have.groupby("id")["parameter_code"].agg(",".join).rename("parameters")
    sites = sites.merge(summary, left_on="id", right_index=True, how="inner")
    print(f"{len(sites)} with discharge/gage height")
    return sites


def props_df(feats):
    return pd.DataFrame([f["properties"] for f in feats])


def fmt(d):
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--buffer", type=float, default=0.05, help="bbox buffer in degrees")
    ap.add_argument("--no-continuous", action="store_true")
    args = ap.parse_args()

    end = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    start = end - dt.timedelta(days=args.days)
    for sub in ("continuous", "daily"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    sites = find_stations(study_bbox(args.buffer))
    sites.to_file(OUT_DIR / "stations.gpkg", driver="GPKG")
    sites.drop(columns="geometry").to_csv(OUT_DIR / "stations.csv", index=False)

    for _, s in sites.iterrows():
        sid = s["id"]
        print(f"{sid} {s.get('monitoring_location_name')} [{s['parameters']}]")
        fd = OUT_DIR / "daily" / f"{sid}.csv"
        fc = OUT_DIR / "continuous" / f"{sid}.csv"
        if not fd.exists():
            daily = fetch_items("daily", monitoring_location_id=sid,
                                parameter_code=",".join(PARAMS),
                                time=f"{start.date()}/{end.date()}")
            props_df(daily).to_csv(fd, index=False)
        if args.no_continuous or fc.exists():
            continue
        feats = fetch_items("continuous", monitoring_location_id=sid,
                            parameter_code=",".join(PARAMS), time=f"{fmt(start)}/{fmt(end)}")
        df = props_df(feats)
        if len(df):
            df = df.drop_duplicates(subset=["time_series_id", "time"])
        df.to_csv(fc, index=False)  # written even if empty, so reruns resume
        print(f"  continuous: {len(df)} rows")


if __name__ == "__main__":
    main()
