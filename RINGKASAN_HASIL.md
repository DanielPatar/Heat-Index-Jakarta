# Ringkasan Hasil Eksekusi Roadmap (Fase 0–6)

Semua angka dari uji hold-out **seluruh 2025** (8.700-an jam), model dilatih hanya pada 2023–2024. Target: Heat Index algoritma NWS lengkap (°F).

## Fase 0 — Fondasi
- Rumus UTS (Rothfusz saja) salah untuk **45,5% jam**. Selisih maksimum terhadap algoritma NWS 8,2 °F.
- Model UTS (SVR, fitur jam t) memberi RMSE 2,84 °F, **hampir sama dengan persistensi (2,94 °F)**, skill 0,03. CV rolling-origin 5 lipatan konsisten (3,15 ± 0,31 vs 3,24 ± 0,23).
- Kebocoran skaler di UTS ternyata tidak mengubah angka, tetapi sudah dihilangkan lewat Pipeline.
- 2025 lebih "dingin": hanya 6 hari Danger (≥103 °F) vs 47 di 2024. Ini pergeseran distribusi yang nyata, jadi uji 2025 sekaligus uji ketahanan.

## Fase 1 — Fitur + model tabular (h = 1 jam)
| Model | RMSE (°F) | R² | Skill vs persistensi |
|---|---|---|---|
| LightGBM (Optuna, 73 fitur) | **1,87** | 0,935 | 0,36 |
| HistGradientBoosting | 1,88 | 0,935 | 0,36 |
| Random Forest (fitur lengkap) | 1,91 | 0,932 | 0,35 |
| SVR RBF (fitur lengkap) | 1,96 | 0,929 | 0,33 |
| Ridge (fitur lengkap) | 2,07 | 0,920 | 0,29 |
| SVR RBF (fitur UTS) | 2,84 | 0,851 | 0,03 |
| Persistensi | 2,94 | 0,840 | 0 |

- Lonjakan datang dari **fitur**, bukan algoritma: semua model dengan fitur baru jauh lebih baik dari UTS.
- Diebold-Mariano: LightGBM-Optuna signifikan lebih baik dari semua pesaing (p < 0,05).
- Ablasi: variabel cuaca berlag paling penting (+0,09 °F bila dihapus); lag HI dan fitur kalender redundan.

## Fase 2 — Multi-horizon (RMSE °F)
| Model | 1 j | 3 j | 6 j | 12 j | 24 j | 48 j | 72 j |
|---|---|---|---|---|---|---|---|
| LightGBM direct | **1,86** | **2,86** | **3,22** | **3,42** | **3,44** | **3,62** | 3,74 |
| SARIMA(2,0,1)(1,1,1)₂₄ | 1,96 | 2,90 | 3,27 | 3,46 | 3,49 | 3,62 | **3,69** |
| LightGBM fisika (T,RH→HI) | 1,90 | 2,96 | 3,37 | 3,53 | 3,54 | 3,73 | 3,84 |
| LSTM (residual) | 2,07 | 3,13 | 3,62 | 3,91 | 3,45 | 3,63 | 3,77 |
| TCN (residual) | 2,12 | 3,12 | 3,39 | 3,65 | 3,59 | 3,72 | 3,83 |
| LightGBM recursive | 1,95 | 2,96 | 3,39 | 3,56 | 3,63 | 3,88 | 4,10 |
| Klimatologi | 3,82 | 3,82 | 3,82 | 3,82 | 3,81 | 3,81 | 3,82 |
| Persistensi | 2,94 | 6,56 | 10,25 | 12,80 | 4,18 | 4,52 | 4,84 |

- Selain di h=1, selisih LightGBM vs SARIMA **tidak signifikan** (DM p > 0,2).
- Deep learning tidak mengalahkan boosting pada data satu titik (hasil negatif yang layak dilaporkan).
- Skill turun dari 0,37 (1 j) ke 0,02–0,04 (72 j). **Di atas ~1 hari, riwayat lokal hampir tidak menambah informasi di luar klimatologi.**

## Fase 3 — Ketidakpastian dan peringatan
- Kuantil mentah terlalu sempit (coverage 80% hanya 58–74%). **CQR**: 77–81% (nominal 80) dan 93–95% (nominal 95). **ACI**: tepat 95% di semua horizon, dan coverage bulan terburuk naik (h=12: 0,87 → 0,93).
- CRPSS vs klimatologi: 0,58 (1 j), 0,12 (24 j), 0,01 (72 j).
- Peringatan hari panas (HI maks ≥ 100 °F, 85 kejadian di 2025): terbaik logistic regression H+1, BSS 0,12, ROC-AUC 0,74, CSI 0,30. **Skill lemah.** Danger ≥103 °F hanya 6 kejadian, sehingga angkanya tidak stabil.

## Fase 4 — Explainability
- h=1 didominasi riwayat HI (46% |SHAP|); h=24–72 didominasi jam target (29–40%) dan radiasi (32–34%).
- Galat terbesar saat siang **mendung total** (MAE 24 j 3,6 vs 1,8 °F saat cerah). Hujan/awan konvektif adalah sumber kegagalan utama.
- Model **meremehkan kondisi terpanas** (bias −4,2 °F pada jam Danger, h=24).

## Fase 5 — Spasial (notebook 05, data grid 30 titik 2023–2025)
- 30 titik jatuh ke **24 sel grid unik** (resolusi sumber ~9–11 km).
- Gradien utara–selatan: selatan paling sejuk (HI rata-rata ~83,5–84 °F), tengah/utara/timur paling panas (~85,7–86 °F).
- Jam Danger terbanyak di sabuk tengah-timur (140–160 jam dalam 3 tahun), bukan di pesisir (4–35 jam), sesuai efek angin laut.
- Model global lintas titik memprakirakan sel yang tidak pernah dilihat (h=24) dengan RMSE 3,34 °F (skill 0,18 vs persistensi).
- Belum: fitur Earth Engine (LST, tutupan lahan) dan validasi BMKG.

## Tren 1990–2025 (notebook 07, ERA5)
- Suhu rata-rata +0,31 °C/dekade; HI maks harian +0,76 °F/dekade (Mann-Kendall p < 0,001).
- Hari HI maks ≥100 °F: rata-rata 34/tahun (1991–2000) → 96/tahun (2016–2025). Hari Danger ≥103 °F: 6 → 19 per tahun.
- Hari di atas persentil-90 iklim 1991–2020: 25 → 85 per tahun. Semua bulan memanas, 11 dari 12 signifikan.
- ERA5 berbeda dari data best match (bias +1,7 °F), jadi jangan dicampur.

## Skrip data eksternal
- `scripts/fetch_openmeteo_grid.py` (30 titik), `scripts/gee_static_features.py` (LST, WorldCover, NDVI, elevasi), `scripts/fetch_openmeteo_history.py` (1990–2025), `scripts/fetch_historical_forecast.py` (arsip prakiraan NWP).

## Fase 6 — Deployment
- `models/hi_bundle_nwp.joblib` (utama, pakai NWP) dan `models/hi_bundle.joblib` (tanpa NWP): 40 horizon × (median + q10 + q90) + offset CQR + model peringatan.
- Dashboard kini memakai model NWP dan menampilkan peta risiko antarwilayah.
- `app/api.py` (FastAPI: GET/POST `/forecast`, `/health`), `app/dashboard.py` (Streamlit, mode uji mundur tanpa internet), `scripts/daily_pipeline.py` (prakiraan + verifikasi berjalan), GitHub Actions 07.00 WIB, Dockerfile.
- Diuji: API (TestClient, termasuk validasi input), dashboard (Streamlit AppTest), 13 tes unit.
- Catatan: bundle produksi dilatih pada 2023–2025, jadi mode uji mundur 2025 di dashboard bersifat in-sample (untuk demo, bukan evaluasi).

## Tambahan: fitur prakiraan NWP (notebook 06, data ECMWF IFS dari Open-Meteo)
Arsip NWP baru tersedia mulai Mar 2024, jadi model dilatih hanya Mar–Des 2024 dan diuji pada 2025. Hanya prakiraan yang terbit ≤ waktu terbit yang dipakai (anti-kebocoran).

| RMSE (°F) | 1 j | 3 j | 6 j | 12 j | 24 j | 48 j | 72 j |
|---|---|---|---|---|---|---|---|
| LightGBM lokal (Fase 2) | 1,86 | 2,86 | 3,22 | 3,42 | 3,44 | 3,62 | 3,74 |
| NWP mentah | 3,48 | 3,48 | 3,48 | 3,48 | 3,48 | 3,73 | 3,89 |
| **LightGBM lokal + NWP** | 1,87 | **2,68** | **2,89** | **2,93** | **2,90** | **3,22** | **3,40** |

- Peningkatan signifikan di semua horizon ≥ 3 jam (DM p < 0,001), −16% di 24 jam.
- Peringatan hari panas ≥100 °F: BSS 0,12 → **0,35** (H+1), ROC-AUC 0,74 → 0,85, CSI 0,30 → 0,43, FAR 0,69 → 0,43.
- Catatan: target dan NWP sama-sama dari keluarga model ECMWF, jadi validasi BMKG tetap diperlukan.

## Rekomendasi langkah berikutnya (berdasarkan temuan)
1. ~~Tambahkan prakiraan NWP sebagai fitur~~ **Sudah dikerjakan (notebook 06).** Langkah lanjutnya: masukkan fitur NWP ke bundle produksi/API (Open-Meteo Forecast API menyediakan prakiraan yang sama secara live).
2. Jalankan Fase 5 dengan data grid + Earth Engine + BMKG.
3. Untuk paper 1: kerangka "benchmark jujur" (Fase 0–2) sudah lengkap. Pesannya: fitur > algoritma, SARIMA adalah baseline kuat, DL tidak unggul, dan batas prediktabilitas ~1 hari tanpa NWP.
4. Untuk paper 2: CQR + ACI di bawah pergeseran distribusi (2025) adalah sudut kebaruan yang kuat. Sistem peringatannya perlu NWP dulu.
