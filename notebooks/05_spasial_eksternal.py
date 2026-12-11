# %% [markdown]
# # Fase 5 — Perluasan Spasial dan Data Eksternal
# **Status:** notebook ini siap jalan, tetapi butuh data yang harus diunduh dari mesin Anda (server kerja saya tidak diizinkan mengakses Open-Meteo/Earth Engine):
# 1. `python scripts/fetch_openmeteo_grid.py` → `data/grid/*.csv` + `data/grid_points.csv` (30 titik, 2023–2025)
# 2. `python scripts/gee_static_features.py --project <gcp-project>` → `data/grid_static.csv` (LST, tutupan lahan, NDVI, elevasi)
# 3. (Opsional) observasi BMKG per jam/harian → `data/bmkg/<stasiun>.csv` dengan kolom `time, temp_c, rh`
#
# Analisis:
# - **Model global lintas titik**: satu LightGBM untuk semua titik + fitur statis lokasi (bukan satu model per titik).
# - **Leave-location-out CV**: apakah model bisa memprakirakan titik yang tidak pernah dilihat? (inti klaim spasial)
# - **Peta risiko**: jumlah jam Danger/Extreme Caution per titik, dan korelasinya dengan LST/fraksi terbangun.
# - **Validasi & koreksi bias terhadap BMKG** (bila data tersedia).

# %%
import sys, warnings, json
from pathlib import Path
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb
from hi_lib import *

GRID = Path("../data/grid"); PTS = Path("../data/grid_points.csv"); STATIC = Path("../data/grid_static.csv")
if not PTS.exists():
    raise SystemExit("Data grid belum ada. Jalankan dulu: python scripts/fetch_openmeteo_grid.py (dari folder akar proyek).")
pts = pd.read_csv(PTS)
static = pd.read_csv(STATIC) if STATIC.exists() else pts[["point_id"]].copy()
frames = []
for r in pts.itertuples():
    d = load_data(str(GRID / f"{r.point_id}.csv"))
    d["point_id"], d["lat"], d["lon"] = r.point_id, r.lat, r.lon
    frames.append(d)
G = pd.concat(frames)
print(G.groupby("point_id").size().describe())
# Titik yang jatuh di sel grid model yang sama punya T/RH identik (hanya tekanan yang dikoreksi elevasi).
sig = G.groupby("point_id").apply(lambda d: hash(tuple(np.round(d.temp_c.values, 1)) + tuple(d.rh.values)))
cell_of = sig.map({v: f"sel{i:02d}" for i, v in enumerate(sig.unique())})
print(f"{len(cell_of)} titik → {cell_of.nunique()} sel grid unik")
print("Titik kembar:", [list(g.index) for _, g in cell_of.groupby(cell_of) if len(g) > 1])

# %% [markdown]
# ## 1. Variasi spasial HI

# %%
summ = G.groupby("point_id").agg(lat=("lat", "first"), lon=("lon", "first"), hi_mean=("hi_f", "mean"),
                                 hi_p95=("hi_f", lambda s: s.quantile(.95)),
                                 jam_EC_plus=("hi_f", lambda s: (s >= 90).sum()), jam_danger=("hi_f", lambda s: (s >= 103).sum()))
summ = summ.join(static.set_index("point_id"), how="left")
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sc = ax[0].scatter(summ.lon, summ.lat, c=summ.hi_p95, s=250, cmap="inferno"); plt.colorbar(sc, ax=ax[0], label="HI persentil 95 (°F)")
for pid, r in summ.iterrows(): ax[0].annotate(pid, (r.lon, r.lat), fontsize=7, ha="center", va="center", color="w")
ax[0].set(title="HI persentil-95 per titik (2023–2025)", xlabel="Bujur", ylabel="Lintang")
if "frac_builtup" in summ:
    ax[1].scatter(summ.frac_builtup, summ.hi_mean); ax[1].set(xlabel="Fraksi terbangun (WorldCover)", ylabel="HI rata-rata (°F)", title="Urbanisasi vs HI")
    print(summ[["hi_mean", "hi_p95", "jam_danger"]].corrwith(summ.frac_builtup).round(2))
plt.tight_layout(); plt.savefig("../figures/f5_spatial_map.png", dpi=120); plt.show()
summ.to_csv("../results/phase5_spatial_summary.csv")

# %% [markdown]
# ## 2. Model global lintas titik + leave-location-out CV (horizon 24 jam)

# %%
H = 24
static_cols = [c for c in static.columns if c != "point_id"]
parts = []
for pid, d in G.groupby("point_id"):
    d = d.drop(columns=["point_id"])
    X, y = build_xy(d, h=H)
    X["lat"], X["lon"] = d.lat.iloc[0], d.lon.iloc[0]
    for c in static_cols: X[c] = static.set_index("point_id").loc[pid, c]
    X["point_id"], X["y"] = pid, y
    parts.append(X)
D = pd.concat(parts)
feat = [c for c in D.columns if c not in ("point_id", "y")]
params = json.load(open("../models/lgbm_best_params.json")); params["n_estimators"] = 500; params["learning_rate"] = 0.03
tr_t = D.index <= pd.Timestamp(TRAIN_END) - pd.Timedelta(hours=H); te_t = D.index >= pd.Timestamp(TEST_START)

rows = []
# Lipatan dibentuk per SEL GRID (bukan per titik) agar titik kembar tidak bocor ke data latih.
cells = cell_of.unique()
rng = np.random.default_rng(0); cfolds = np.array_split(rng.permutation(cells), min(5, len(cells)))
folds = [list(cell_of[cell_of.isin(cf)].index) for cf in cfolds]
for k, hold in enumerate(folds):
    trm = tr_t & ~D.point_id.isin(hold); tem = te_t & D.point_id.isin(hold)
    m = lgb.LGBMRegressor(**params, verbose=-1, n_jobs=4).fit(D.loc[trm, feat], D.loc[trm, "y"])
    p = m.predict(D.loc[tem, feat])
    for pid in hold:
        s = (D.loc[tem, "point_id"] == pid).values
        yt = D.loc[tem, "y"].values[s]
        rows.append({"point_id": pid, "skema": "titik tak terlihat (LOLO)", **metrics(yt, p[s]),
                     "RMSE persistensi": metrics(yt, D.loc[tem, "hi_f_lag0"].values[s])["RMSE"]})
LOLO = pd.DataFrame(rows).drop_duplicates("RMSE"); LOLO["Skill"] = 1 - LOLO.RMSE / LOLO["RMSE persistensi"]
LOLO.to_csv("../results/phase5_lolo.csv", index=False)
LOLO[["RMSE", "RMSE persistensi", "Skill"]].describe().round(3)

# %% [markdown]
# ## 3. Validasi dan koreksi bias terhadap BMKG (opsional)
# Letakkan CSV per stasiun di `data/bmkg/` (kolom `time, temp_c, rh`) dan isi koordinat stasiun di bawah.

# %%
BMKG = Path("../data/bmkg")
STATIONS = {}  # contoh: {"kemayoran": (-6.155, 106.840)} — isi koordinat resmi dari metadata BMKG
if BMKG.exists() and STATIONS:
    for name, (la, lo) in STATIONS.items():
        obs = pd.read_csv(BMKG / f"{name}.csv", parse_dates=["time"]).set_index("time")
        obs["hi_f"] = heat_index_nws(obs.temp_c, obs.rh)
        near = summ.assign(d=(summ.lat - la) ** 2 + (summ.lon - lo) ** 2).d.idxmin()
        mod = G[G.point_id == near].hi_f.reindex(obs.index)
        ok = mod.notna() & obs.hi_f.notna()
        print(name, "vs grid", near, metrics(obs.hi_f[ok], mod[ok]))
        # koreksi bias sederhana per jam (quantile mapping bisa jadi langkah lanjut)
        bias = (mod[ok] - obs.hi_f[ok]).groupby(obs.index[ok].hour).mean()
        print("Bias rata-rata per jam (model − observasi):", bias.round(2).to_dict())
else:
    print("Data BMKG belum tersedia — bagian ini dilewati.")

# %% [markdown]
# ## Kesimpulan Fase 5 (tanpa data satelit dan BMKG)
# - Dari 30 titik, hanya ada **24 sel grid unik**: resolusi sumber (~9–11 km) membatasi detail intra-kota. Titik kembar dibuang dari evaluasi.
# - **Gradien utara–selatan yang jelas:** bagian selatan (lintang −6,37, dataran lebih tinggi) paling sejuk (HI rata-rata ~83,5–84 °F), sedangkan Jakarta tengah/utara/timur paling panas (~85,7–86 °F).
# - **Jam Danger (≥103 °F) terbanyak bukan di pesisir**, tetapi di sabuk tengah-timur (lintang −6,23 s.d. −6,30; 140–160 jam dalam 3 tahun) dibanding pesisir utara (4–35 jam). Ini konsisten dengan angin laut yang meredam puncak siang di pesisir, walaupun rata-ratanya tinggi.
# - **Model global lintas titik** memprakirakan sel yang tidak pernah dilihat saat latih (h=24) dengan RMSE ~3,3 °F, setara model satu titik, sehingga satu model bisa dipakai untuk seluruh Jakarta.
# - Langkah berikutnya: fitur statis Earth Engine (LST, fraksi terbangun) untuk menjelaskan perbedaan antarwilayah, dan observasi BMKG untuk validasi.
