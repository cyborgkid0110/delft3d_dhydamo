"""USGS gauges inside the WOB region -> D-HyDAMO ObservationPoints.shp (code, locType; EPSG:32140)."""
import geopandas as gpd

DS = "houston_white_oak_bayou_v5_cleaned"
region = gpd.read_file(f"{DS}/region.shp")
st = gpd.read_file("raw/usgs/stations.gpkg").to_crs(region.crs)
st = st[st.within(region.union_all())]  # locType "1d": add_points snaps to the nearest branch
obs = gpd.GeoDataFrame({"code": st["id"], "locType": "1d"}, geometry=st.geometry, crs=region.crs)
obs.to_file(f"{DS}/output/ObservationPoints.shp", engine="pyogrio")
print(f"{len(obs)} observation points written")
