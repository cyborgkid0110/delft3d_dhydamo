"""
Download storm drain / wastewater / water network layers from the Houston
HW ArcGIS REST services, clipped to the model's 2D_extent.shp, into one
GeoPackage per service under houstan/raw/hw_gis/.

Run:  python fetch_hw_gis.py
"""
import time
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point, LineString, MultiLineString, Polygon, MultiPolygon
from shapely.ops import unary_union

BASE = "https://geogimstest.houstontx.gov/arcgis/rest/services/HW"
EXTENT_SHP = Path(__file__).parent / "datasets" / "2D_extent.shp"
OUT_DIR = Path(__file__).parent / "raw" / "hw_gis"
OUT_SR = 32140  # NAD83 / Texas South Central (metres) - matches project datasets
PAGE_SIZE = 1000
TIMEOUT = 60
RETRIES = 4

SERVICES = {
    "Stormdrain": {
        2: "network_structures", 5: "fittings", 6: "discharge_points",
        7: "inlets", 9: "manholes", 12: "gravity_mains", 17: "open_drains",
        22: "detention_ponds", 23: "new_drainage_areas", 24: "drainage_areas_cdp",
    },
    "WastewaterUtilities": {
        14: "fitting", 15: "system_valve", 16: "control_valve",
        17: "network_structure", 18: "manhole", 19: "clean_out",
        21: "force_main_24in_plus", 22: "gravity_main_24in_plus",
        23: "service_lead", 24: "force_main", 25: "gravity_main", 26: "casing",
    },
    "WaterUtilities_noSysValve": {
        1: "pump_pressure_main", 4: "casing", 6: "lateral_service",
        11: "control_valve", 14: "manhole", 15: "network_structure",
        17: "fitting", 22: "transmission_lines_24in_plus",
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


def fetch_layer(session, service, layer_id, bbox):
    url = f"{BASE}/{service}/MapServer/{layer_id}/query"
    offset = 0
    fields_meta = None
    features = []
    geom_type = None
    while True:
        params = {
            "where": "1=1",
            "outFields": "*",
            "geometry": bbox,
            "geometryType": "esriGeometryEnvelope",
            "inSR": 32140,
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
                time.sleep(2 ** attempt)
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
        print(f"    {service}/{layer_id}: {offset} features fetched", flush=True)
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
    gdf_extent = gpd.read_file(EXTENT_SHP)
    minx, miny, maxx, maxy = gdf_extent.to_crs(32140).total_bounds
    bbox = f"{minx},{miny},{maxx},{maxy}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for service, layers in SERVICES.items():
        out_gpkg = OUT_DIR / f"{service}.gpkg"
        print(f"== {service} -> {out_gpkg}")
        for layer_id, layer_name in layers.items():
            t0 = time.time()
            try:
                features, fields_meta = fetch_layer(session, service, layer_id, bbox)
            except Exception as e:
                print(f"  ! FAILED {service}/{layer_id} ({layer_name}): {e}", flush=True)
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
