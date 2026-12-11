"""Langkah lanjutan yang paling menjanjikan — tarik ARSIP PRAKIRAAN NWP (bukan reanalisis) sebagai fitur.

Fase 2–4 menunjukkan bahwa di atas ~24 jam, riwayat lokal hampir tidak menambah informasi di luar klimatologi.
Prakiraan model cuaca numerik (mis. ECMWF IFS) yang diterbitkan saat t untuk t+h adalah fitur sah (diketahui saat t)
dan biasanya menaikkan skill secara besar. Open-Meteo menyimpan arsip prakiraan ini; rentang tanggal yang tersedia berbeda per model (cek dokumentasi Previous Runs API sebelum menjalankan, dan sesuaikan --start).

    python scripts/fetch_historical_forecast.py --start 2023-01-01 --end 2025-12-31 --model ecmwf_ifs025
Output: data/nwp_<model>.csv  (kolom: time + variabel dengan sufiks _nwp)
Catatan: arsip ini menyimpan prakiraan jangka pendek yang dirangkai menjadi deret waktu kontinu (bukan semua lead
time per terbitan). Untuk fitur per lead time yang ketat, gunakan juga `previous_day` (Previous Runs API:
https://open-meteo.com/en/docs/previous-runs-api), mis. temperature_2m_previous_day1..day3.
"""
import argparse
from pathlib import Path
import pandas as pd, requests

VARS = ["temperature_2m", "relative_humidity_2m", "cloud_cover", "shortwave_radiation", "precipitation", "wind_speed_10m"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=-6.2214); ap.add_argument("--lon", type=float, default=106.7809)
    ap.add_argument("--start", default="2023-01-01"); ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--model", default="ecmwf_ifs025")
    ap.add_argument("--previous-days", type=int, default=3, help="ambil juga prakiraan yang diterbitkan 1..N hari sebelumnya")
    a = ap.parse_args()
    hourly = VARS + [f"{v}_previous_day{d}" for v in ("temperature_2m", "relative_humidity_2m", "cloud_cover", "precipitation") for d in range(1, a.previous_days + 1)]
    parts = []
    for s, e in zip(pd.date_range(a.start, a.end, freq="YS"), pd.date_range(a.start, a.end, freq="YE")):
        r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=120, params={
            "latitude": a.lat, "longitude": a.lon, "start_date": s.date().isoformat(), "end_date": e.date().isoformat(),
            "hourly": ",".join(hourly), "models": a.model, "timezone": "Asia/Jakarta"})
        r.raise_for_status(); parts.append(pd.DataFrame(r.json()["hourly"])); print(s.year, "ok")
    out = pd.concat(parts, ignore_index=True)
    out.columns = ["time"] + [c + "_nwp" for c in out.columns[1:]]
    Path("data").mkdir(exist_ok=True); f = f"data/nwp_{a.model}.csv"; out.to_csv(f, index=False); print("Tersimpan:", f, out.shape)
