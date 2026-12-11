"""Fase 5 — Tarik data per jam untuk grid titik di Jakarta (2023–2025) dari Open-Meteo.

Grid default: 5 x 5 titik, lat -6.37..-6.09, lon 106.69..106.97 (jarak ~0.07° ≈ 8 km, setara resolusi ECMWF IFS 9 km),
plus 5 titik pusat kota administratif. Output:
    data/grid/<point_id>.csv  dan  data/grid_points.csv
Catatan: resolusi sumber (IFS 9 km / ERA5-Land 11 km) membatasi variasi intra-kota. Untuk UHI skala kecamatan,
gabungkan dengan fitur statis dari scripts/gee_static_features.py (LST, tutupan lahan, NDVI).
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from fetch_openmeteo_history import fetch

CITY_POINTS = {  # perkiraan pusat wilayah (lat, lon)
    "jakpus": (-6.1805, 106.8284), "jakut": (-6.1384, 106.8630), "jakbar": (-6.1683, 106.7588),
    "jaksel": (-6.2615, 106.8106), "jaktim": (-6.2250, 106.9004),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01"); ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--model", default="")
    ap.add_argument("--outdir", default="data/grid")
    a = ap.parse_args()
    pts = {f"g{i}{j}": (round(lat, 4), round(lon, 4))
           for i, lat in enumerate(np.linspace(-6.37, -6.09, a.n)) for j, lon in enumerate(np.linspace(106.69, 106.97, a.n))}
    pts.update(CITY_POINTS)
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    meta = []
    for pid, (lat, lon) in pts.items():
        f = Path(a.outdir) / f"{pid}.csv"
        if not f.exists():
            fetch(lat, lon, a.start, a.end, a.model or None).to_csv(f, index=False); time.sleep(20)
        meta.append({"point_id": pid, "lat": lat, "lon": lon})
        print(pid, "ok")
    pd.DataFrame(meta).to_csv(Path(a.outdir).parent / "grid_points.csv", index=False)
