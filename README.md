# Prediksi Heat Index Jakarta — Versi Lanjutan (Fase 0–6)

Kelanjutan proyek UTS ML: dari "regresi 1 jam ke depan" menjadi **sistem prakiraan Heat Index multi-horizon (1–72 jam), probabilistik, dan dapat dijelaskan**, lengkap dengan API dan dashboard.
Roadmap: https://claude.ai/artifact/FyeLJ4fTnoEchzC7wADvaK

## Struktur

```
src/hi_lib.py                 rumus HI NWS lengkap, fitur bebas kebocoran, split waktu, metrik, uji Diebold-Mariano
src/forecast_service.py       inti layanan prakiraan (latih bundle produksi, tarik data Open-Meteo, prakiraan 72 jam)
notebooks/00_…07_*.ipynb      satu notebook per fase (06 = fitur NWP, 07 = tren 1990–2025) (sudah dieksekusi, output tersimpan); versi .py = sumber jupytext
results/                      tabel hasil (CSV) tiap fase
figures/                      figur siap paper
models/                       model terlatih (LightGBM per horizon, kuantil, LSTM/TCN, bundle produksi)
scripts/                      unduh data (riwayat 1990–2025, grid spasial, Earth Engine), latih produksi, pipeline harian
app/api.py, app/dashboard.py  FastAPI dan Streamlit
tests/                        tes unit (rumus HI vs tabel NWS, fitur tidak memakai masa depan, split tanpa tumpang tindih)
.github/workflows/            jadwal prakiraan harian 07.00 WIB
```

## Menjalankan

```bash
pip install -r requirements.txt
python -m pytest tests                       # 13 tes
cd notebooks && jupyter lab                  # jalankan 00 → 05 berurutan (01 menyimpan parameter yang dipakai 02–04)
python scripts/train_production.py --nwp data/nwp_ecmwf_ifs025.csv --out models/hi_bundle_nwp.joblib   # model terbaik (pakai NWP)
uvicorn app.api:app --reload                 # http://127.0.0.1:8000/docs
streamlit run app/dashboard.py               # mode "Uji mundur" bisa tanpa internet
python scripts/daily_pipeline.py             # butuh internet (Open-Meteo)
```

## Protokol evaluasi (berlaku untuk semua fase)
- Target: Heat Index **algoritma NWS lengkap** (°F; °C juga tersedia). Rumus UTS (Rothfusz saja) salah untuk ~46% jam.
- Latih/validasi 2023–2024, **uji hold-out seluruh 2025**. Tuning hanya memakai CV *rolling-origin* di 2023–2024 dengan jeda 24 jam.
- Semua model dibandingkan dengan persistensi, seasonal naive 24 j, dan klimatologi bulan×jam; skill score dan uji Diebold-Mariano dilaporkan.

## Hasil utama (uji 2025)

| | UTS (SVR, fitur jam t) | Versi lanjutan |
|---|---|---|
| RMSE 1 jam | 2,84 °F (skill 0,03 vs persistensi) | **1,87 °F** (LightGBM, skill 0,36) |
| RMSE 24 jam | – | 3,44 °F (skill 0,10 vs baseline terbaik) |
| RMSE 72 jam | – | 3,69–3,74 °F (skill ~0,02–0,04) |
| Interval 95% | – | coverage 0,93–0,95 (CQR), 0,95 (ACI) |
| Peringatan hari panas H+1 | – | BSS 0,12, ROC-AUC 0,74 (lemah) |

Rincian dan interpretasi ada di sel "Kesimpulan" tiap notebook dan di `RINGKASAN_HASIL.md`.

## Keterbatasan
Data adalah keluaran model/reanalisis Open-Meteo pada satu titik grid, bukan observasi stasiun. Akurasi berarti meniru sumber tersebut. Fase 5 menyiapkan validasi BMKG dan perluasan spasial.
