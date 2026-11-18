"""
Download FEMA National Flood Hazard Layer (NFHL / FIRM) layers for the Houston
model area from ArcGIS REST services into raw/fema_nfhl/nfhl.gpkg.

Primary source : https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer
Fallback       : Esri Living Atlas copy of the NFHL (flood hazard zones only), used
                 when the FEMA host is unreachable (it resets connections from some networks).

Layers (FEMA MapServer ids): 28 S_Fld_Haz_Ar (flood zones, floodway), 16 S_BFE
(base flood elevations), 14 S_XS (cross-sections), 15 S_Gen_Struct, 3 S_FIRM_Pan,
27 S_LOMR.  Layer ids are resolved by name at run time.

Run:  python fetch_fema_nfhl.py [--buffer 0.01]
"""
import argparse
import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / "raw" / "fema_nfhl" / "nfhl.gpkg"
EXTENT_SHPS = [
    HERE / "houston_white_oak_bayou_v4_cleaned" / "output" / "2D_extent.shp",
    HERE / "region.shp",
]
FEMA = [
    "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer",
    "https://hazards.fema.gov/gis/nfhl/rest/services/public/NFHL/MapServer",
]
ESRI_FALLBACK = {
    "S_Fld_Haz_Ar": "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/"
                    "USA_Flood_Hazard_Reduced_Set_gdb/FeatureServer/0",
}
WANT = ["S_Fld_Haz_Ar", "S_BFE", "S_XS", "S_Gen_Struct", "S_FIRM_Pan", "S_LOMR", "S_Pol_Ar"]
OUT_SR = 32140  # NAD83 / Texas South Central, matches project datasets
PAGE = 200  # geojson output hits the server transfer limit above ~750 polygons
TIMEOUT = 90
RETRIES = 6


def get(url, params, method="get"):
    for i in range(RETRIES):
        try:
            r = requests.request(method, url, params=params if method == "get" else None,
                                 data=params if method == "post" else None, timeout=TIMEOUT)
            r.raise_for_status()
            j = r.json()
            if "error" in j:
                raise RuntimeError(j["error"])
            return j
        except (requests.exceptions.RequestException, RuntimeError, ValueError) as e:
            wait = 4 * (i + 1)
            print(f"  retry {i + 1}/{RETRIES} in {wait}s ({str(e)[:70]})")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def query_layer(url, env):
    """Page through a layer for features intersecting env (xmin,ymin,xmax,ymax in 4326)."""
    base = {"f": "geojson", "where": "1=1", "geometry": ",".join(f"{v:.6f}" for v in env),
            "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
            "spatialRel": "esriSpatialRelIntersects", "outFields": "*",
            "returnGeometry": "true"}
    ids = get(url + "/query", {**base, "f": "json", "returnIdsOnly": "true"}, "post")
    oids = sorted(ids.get("objectIds") or [])
    print(f"  {len(oids)} features")
    rows = []
    for i in range(0, len(oids), PAGE):
        chunk = oids[i:i + PAGE]
        j = get(url + "/query", {**base, "objectIds": ",".join(map(str, chunk))}, "post")
        rows += [f for f in j.get("features", []) if f.get("geometry")]
    return gpd.GeoDataFrame.from_features(rows, crs=4326) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", type=float, default=0.01, help="extent buffer in degrees")
    args = ap.parse_args()

    gs = [gpd.read_file(p).to_crs(4326) for p in EXTENT_SHPS if p.exists()]
    b = unary_union([g.union_all() for g in gs]).bounds
    env = (b[0] - args.buffer, b[1] - args.buffer, b[2] + args.buffer, b[3] + args.buffer)
    print("envelope (lon/lat):", env)

    layers = {}
    for base in FEMA:
        try:
            meta = get(base, {"f": "json"})
            layers = {l["name"]: f"{base}/{l['id']}" for l in meta["layers"]}
            print(f"FEMA service OK: {base}")
            break
        except RuntimeError:
            print(f"FEMA service unreachable: {base}")
    if not layers:
        print("falling back to Esri-hosted NFHL copy (flood zones only)")
        layers = ESRI_FALLBACK

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    for name in WANT:
        if name not in layers:
            continue
        print(name)
        gdf = query_layer(layers[name], env)
        if gdf is None:
            continue
        gdf = gdf.to_crs(OUT_SR)
        gdf.to_file(OUT, layer=name, driver="GPKG")
    print("written", OUT)


if __name__ == "__main__":
    main()
