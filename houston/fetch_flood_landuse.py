"""
Download FEMA flood-hazard layers and HCAD parcel land-use classification
from the Houston/Harris County ArcGIS REST services, clipped to the model's
2D_extent.shp, into raw/flood_landuse/.

This is a companion to fetch_hw_gis.py (already run) -- it does NOT touch
raw/hw_gis/, it only fetches the additional flood-extent and land-use data.

Run:  python fetch_flood_landuse.py
      python fetch_flood_landuse.py DIR/LandbaseAndRoads   # only re-run one service
"""
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point, LineString, MultiLineString, Polygon, MultiPolygon
from shapely.ops import unary_union

BASE = "https://geogimstest.houstontx.gov/arcgis/rest/services"
EXTENT_SHP = Path(__file__).parent / "datasets" / "2D_extent.shp"
OUT_DIR = Path(__file__).parent / "raw" / "flood_landuse"
OUT_SR = 32140  # NAD83 / Texas South Central (metres) - matches project datasets
PAGE_SIZE = 1000
TIMEOUT = 60
RETRIES = 8

# service path (folder/service) -> {layer_id: (output_layer_name, outFields)}
# outFields="*" fetches everything; a comma list restricts to just what's needed.
SERVICES = {
    "HPC/FloodManagement": {
        12: ("flood_hazard_area", "*"),      # FEMA NFHL Special Flood Hazard Area (the flood extent map)
        11: ("firms_panel", "*"),            # FEMA FIRM panel index
        10: ("lomrs", "*"),                  # Letters of Map Revision
        0: ("bfe_100yr", "*"),               # 100-year Base Flood Elevation lines
        3: ("hcfcd_contours", "*"),          # HCFCD topographic contours
    },
    "DIR/Topography": {
        4: ("watersheds", "*"),              # HCFCD watershed / sub-basin boundaries
    },
    "DIR/LandbaseAndRoads": {
        6: ("parcels_landuse",
            "HCAD_NUM,Acreage,State_Class,landuse_cd,landuse_dscr,group_cd,"
            "group_dscr,Total_Land_Area,Total_Building_Area,Yr_Impr"),
    },
}


def esri_point(g):
    return Point(g["x"], g["y"])


def esri_polyline(g):
    lines = [LineString(p) for p in g["paths"] if len(p) >= 2]
    if not lines:
        return None
    return lines[0] if len(lines) == 1 else MultiLineString(lines)


def _ring_signed_area(ring):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        s += x1 * y2 - x2 * y1
    return s / 2.0


def esri_polygon(g):
    rings = [r for r in g["rings"] if len(r) >= 4]
    if not rings:
        return None
    outers = [r for r in rings if _ring_signed_area(r) < 0]
    holes = [r for r in rings if _ring_signed_area(r) >= 0]
    if not outers:
        outers, holes = rings, []
    polys = [Polygon(o) for o in outers]
    geom = unary_union(polys) if len(polys) > 1 else polys[0]
    if holes:
        geom = geom.difference(unary_union([Polygon(h) for h in holes]))
    return geom


CONVERTERS = {
    "esriGeometryPoint": esri_point,
    "esriGeometryPolyline": esri_polyline,
    "esriGeometryPolygon": esri_polygon,
}


def fetch_layer(session, service_path, layer_id, out_fields, bbox):
    url = f"{BASE}/{service_path}/MapServer/{layer_id}/query"
    offset = 0
    fields_meta = None
    features = []
    geom_type = None
    while True:
        params = {
            "where": "1=1",
            "outFields": out_fields,
            "geometry": bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": OUT_SR,
            "spatialRel": "esriSpatialRelIntersects",
            "outSR": OUT_SR,
            "returnGeometry": "true",
            "f": "json",
            "resultOffset": offset,
            "resultRecordCount": PAGE_SIZE,
        }
        for attempt in range(RETRIES):
            try:
                r = session.get(url, params=params, timeout=TIMEOUT)
                data = r.json()
                if "error" in data:
                    raise RuntimeError(data["error"])
                break
            except Exception as e:
                if attempt == RETRIES - 1:
                    raise
                wait = min(2 ** attempt, 20)
                print(f"    {service_path}/{layer_id}: retry {attempt+1}/{RETRIES} "
                      f"after error ({e}); sleeping {wait}s", flush=True)
                time.sleep(wait)
        if fields_meta is None:
            fields_meta = data.get("fields", [])
            geom_type = data.get("geometryType")
        feats = data.get("features", [])
        if not feats:
            break
        conv = CONVERTERS[geom_type]
        for f in feats:
            attrs = f["attributes"]
            geom = conv(f["geometry"]) if f.get("geometry") else None
            features.append((attrs, geom))
        offset += len(feats)
        print(f"    {service_path}/{layer_id}: {offset} features fetched", flush=True)
        if len(feats) < PAGE_SIZE:
            break
    return features, fields_meta


def build_gdf(features, fields_meta):
    date_fields = {f["name"] for f in fields_meta if f["type"] == "esriFieldTypeDate"}
    rows = [attrs for attrs, _ in features]
    geoms = [geom for _, geom in features]
    df = pd.DataFrame(rows)
    for c in date_fields & set(df.columns):
        df[c] = pd.to_datetime(df[c], unit="ms", errors="coerce")
    return gpd.GeoDataFrame(df, geometry=geoms, crs=f"EPSG:{OUT_SR}")


def main():
    services = SERVICES
    if len(sys.argv) > 1:
        only = sys.argv[1]
        services = {k: v for k, v in SERVICES.items() if k == only}
        if not services:
            print(f"No service matches {only!r}. Choices: {list(SERVICES)}")
            return

    gdf_extent = gpd.read_file(EXTENT_SHP)
    minx, miny, maxx, maxy = gdf_extent.to_crs(OUT_SR).total_bounds
    bbox = f"{minx},{miny},{maxx},{maxy}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for service_path, layers in services.items():
        service_name = service_path.split("/")[-1]
        out_gpkg = OUT_DIR / f"{service_name}.gpkg"
        print(f"== {service_path} -> {out_gpkg}")
        for layer_id, (layer_name, out_fields) in layers.items():
            t0 = time.time()
            try:
                features, fields_meta = fetch_layer(session, service_path, layer_id, out_fields, bbox)
            except Exception as e:
                print(f"  ! FAILED {service_path}/{layer_id} ({layer_name}): {e}", flush=True)
                continue
            if not features:
                print(f"  - {layer_name}: 0 features, skipping")
                continue
            gdf = build_gdf(features, fields_meta)
            gdf.to_file(out_gpkg, layer=layer_name, driver="GPKG")
            print(f"  + {layer_name}: {len(gdf)} features written "
                  f"({time.time()-t0:.1f}s)", flush=True)

    print("DONE")


if __name__ == "__main__":
    main()
