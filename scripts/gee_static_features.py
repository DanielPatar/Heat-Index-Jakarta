"""Fase 5 — Fitur statis per titik dari Google Earth Engine (butuh akun GEE + `earthengine authenticate`).

Untuk setiap titik di data/grid_points.csv (buffer 1 km):
- LST siang & malam rata-rata 2023–2025 (MODIS MOD11A2, °C)
- Fraksi tutupan lahan ESA WorldCover 2021: terbangun, pohon, air, rumput/semak
- NDVI rata-rata 2023–2025 (MODIS MOD13Q1)
- Elevasi (SRTM 30 m)
Output: data/grid_static.csv

    pip install earthengine-api
    earthengine authenticate
    python scripts/gee_static_features.py --project <id-proyek-gcp-anda>
"""
import argparse
import pandas as pd
import ee

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--project", required=True)
    ap.add_argument("--points", default="data/grid_points.csv"); ap.add_argument("--out", default="data/grid_static.csv")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    pts = pd.read_csv(a.points)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]).buffer(1000), {"point_id": r.point_id}) for r in pts.itertuples()])
    lst = ee.ImageCollection("MODIS/061/MOD11A2").filterDate("2023-01-01", "2026-01-01")
    lst_day = lst.select("LST_Day_1km").mean().multiply(0.02).subtract(273.15).rename("lst_day_c")
    lst_night = lst.select("LST_Night_1km").mean().multiply(0.02).subtract(273.15).rename("lst_night_c")
    ndvi = ee.ImageCollection("MODIS/061/MOD13Q1").filterDate("2023-01-01", "2026-01-01").select("NDVI").mean().multiply(0.0001).rename("ndvi")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first()
    frac = lambda cls, name: wc.eq(cls).rename(name)
    lc = ee.Image.cat([frac(50, "frac_builtup"), frac(10, "frac_tree"), frac(80, "frac_water"), frac(30, "frac_grass")])
    elev = ee.Image("USGS/SRTMGL1_003").rename("elev_m")
    img = ee.Image.cat([lst_day, lst_night, ndvi, lc, elev])
    res = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=100).getInfo()
    out = pd.DataFrame([f["properties"] for f in res["features"]])
    out.to_csv(a.out, index=False); print(out)
