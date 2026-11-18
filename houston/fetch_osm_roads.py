"""Download all OSM roads (highway=*) within region.shp via Overpass and save as GeoPackage.

Usage: python fetch_osm_roads.py [region.shp] [out.gpkg]
"""
import sys, json, time
import requests, geopandas as gpd
from shapely.geometry import LineString

D = "houston_white_oak_bayou_v3_cleaned/"
region_fp = sys.argv[1] if len(sys.argv) > 1 else D + "region.shp"
out_fp = sys.argv[2] if len(sys.argv) > 2 else D + "OSM_Roads.gpkg"
SERVERS = ["https://overpass-api.de/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter"]

reg = gpd.read_file(region_fp)
crs = reg.crs
geom = reg.to_crs(4326).union_all()
w, s, e, n = geom.bounds
q = f'[out:json][timeout:300];way["highway"]({s},{w},{n},{e});out tags geom;'

data = None
for url in SERVERS * 2:
    try:
        r = requests.post(url, data={"data": q}, headers={"User-Agent": "delft3d-dhydamo-houston/1.0"}, timeout=400)
        r.raise_for_status()
        data = r.json(); break
    except Exception as ex:
        print("retry", url, ex); time.sleep(10)
if data is None:
    sys.exit("Overpass failed")

rows = []
for el in data["elements"]:
    if el["type"] != "way" or len(el.get("geometry", [])) < 2:
        continue
    t = el.get("tags", {})
    rows.append({"osm_id": el["id"], "highway": t.get("highway"), "name": t.get("name"),
                 "ref": t.get("ref"), "oneway": t.get("oneway"), "lanes": t.get("lanes"),
                 "surface": t.get("surface"), "maxspeed": t.get("maxspeed"),
                 "bridge": t.get("bridge"), "tunnel": t.get("tunnel"),
                 "geometry": LineString([(p["lon"], p["lat"]) for p in el["geometry"]])})
g = gpd.GeoDataFrame(rows, crs=4326)
print("ways in bbox:", len(g))
g = g[g.intersects(geom)].copy()
g["geometry"] = g.geometry.intersection(geom)   # clip to region
g = g[~g.geometry.is_empty].explode(index_parts=False)
g = g[g.geom_type == "LineString"].to_crs(crs)
g.to_file(out_fp, layer="roads", driver="GPKG")
print("saved", len(g), "segments ->", out_fp)
print(g.highway.value_counts().to_string())
