"""Fase 4/5 — Tarik riwayat per jam Open-Meteo (Historical Weather API) untuk satu titik, 1990–2025.

Contoh:
    python scripts/fetch_openmeteo_history.py --start 1990 --end 2025 --out data/jakarta_1990_2025.csv
Gratis untuk penggunaan non-komersial (batas ~10.000 panggilan/hari). Ditarik per tahun.
"""
import argparse, time
from pathlib import Path
import pandas as pd, requests

VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure", "cloud_cover", "shortwave_radiation"]
NAMES = {"temperature_2m": "temperature_2m (°C)", "relative_humidity_2m": "relative_humidity_2m (%)",
         "wind_speed_10m": "wind_speed_10m (km/h)", "surface_pressure": "surface_pressure (hPa)",
         "cloud_cover": "cloud_cover (%)", "shortwave_radiation": "shortwave_radiation (W/m²)"}


def fetch(lat, lon, start, end, model=None):
    p = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
         "hourly": ",".join(VARS), "timezone": "Asia/Jakarta"}
    if model:
        p["models"] = model  # mis. "era5" atau "era5_land" untuk sumber konsisten sepanjang 1990–2025
    wait = 60
    for attempt in range(10):
        try:
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=p, timeout=120)
        except requests.exceptions.RequestException as e:  # koneksi diputus server (biasanya batas akses)
            print(f"  koneksi gagal ({e.__class__.__name__}), coba lagi dalam {wait} dtk...")
            time.sleep(wait); wait = min(wait * 2, 900); continue
        if r.status_code == 429:
            print(f"  batas akses tercapai (429), menunggu {wait} dtk...")
            time.sleep(wait); wait = min(wait * 2, 900); continue
        r.raise_for_status()
        d = pd.DataFrame(r.json()["hourly"]).rename(columns=NAMES)
        return d
    raise RuntimeError("Gagal setelah 10 percobaan. Kemungkinan kuota harian Open-Meteo habis; jalankan lagi besok (file yang sudah ada tidak diunduh ulang).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=-6.2214)
    ap.add_argument("--lon", type=float, default=106.7809)
    ap.add_argument("--start", type=int, default=1990)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--model", default="era5", help="era5 (default, konsisten untuk tren), era5_land, atau kosong = best_match")
    ap.add_argument("--out", default="data/jakarta_1990_2025.csv")
    a = ap.parse_args()
    parts = []
    cache = Path(a.out).parent / "_history_parts"; cache.mkdir(parents=True, exist_ok=True)
    for y in range(a.start, a.end + 1):
        f = cache / f"{y}.csv"
        if not f.exists():  # bisa dilanjutkan bila terputus
            fetch(a.lat, a.lon, f"{y}-01-01", f"{y}-12-31", a.model or None).to_csv(f, index=False)
            time.sleep(10)
        parts.append(pd.read_csv(f)); print(y, len(parts[-1]))
    out = pd.concat(parts, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print("Tersimpan:", a.out, out.shape)
