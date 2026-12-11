# %% [markdown]
# # Fase 4 — Explainability dan Analisis Ilmiah
# 1. **SHAP (TreeSHAP)** untuk model LightGBM direct pada horizon 1, 24, dan 72 jam: variabel apa yang menggerakkan prakiraan, dan bagaimana bergeser dengan horizon.
# 2. **Partial dependence** interaksi suhu × kelembapan dan efek awan/radiasi.
# 3. **Analisis kesalahan**: per bulan, per jam, per rezim awan, per kategori NWS, dan hari-hari dengan galat terbesar.

# %%
import sys, warnings, json
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import joblib, shap
from sklearn.inspection import PartialDependenceDisplay
from hi_lib import *

df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
Fall = make_features(df)
def test_xy(h):
    Xh = Fall.join(target_time_features(df.index, h)); yh = df.hi_f.shift(-h)
    ok = Xh.notna().all(axis=1) & yh.notna() & (df.index >= pd.Timestamp(TEST_START))
    return Xh[ok], yh[ok]

# %% [markdown]
# ## 1. SHAP per horizon

# %%
GROUP = lambda c: ("Riwayat HI" if c.startswith("hi_f") else
                   "Kalender/jam target" if c.startswith(("hour", "doy", "season", "tgt", "solar")) else
                   c.split("_lag")[0].split("_d1")[0].split("_rsum")[0].replace("cloud_rmean6", "cloud_pct"))
imp_rows, shap_cache = [], {}
for h in (1, 24, 72):
    m = joblib.load(f"../models/lgbm_direct_h{h}.joblib")
    Xt, yt = test_xy(h)
    Xs = Xt.sample(3000, random_state=0)
    sv = shap.TreeExplainer(m).shap_values(Xs)
    shap_cache[h] = (sv, Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns)
    g = imp.groupby(GROUP).sum(); g = g / g.sum()
    imp_rows.append(g.rename(f"h={h}"))
    print(f"h={h} — 10 fitur teratas (mean |SHAP|, °F):"); print(imp.sort_values(ascending=False).head(10).round(3).to_string()); print()
G = pd.concat(imp_rows, axis=1).fillna(0).sort_values("h=1", ascending=False)
G.to_csv("../results/phase4_shap_group_share.csv"); (G * 100).round(1)

# %%
ax = (G.T * 100).plot(kind="bar", stacked=True, figsize=(9, 5), rot=0, colormap="tab20")
ax.set(title="Porsi kontribusi |SHAP| per kelompok variabel", ylabel="% dari total |SHAP|")
ax.legend(bbox_to_anchor=(1, 1), fontsize=8)
plt.tight_layout(); plt.savefig("../figures/f4_shap_groups_by_horizon.png", dpi=120); plt.show()

# %%
for h in (1, 24):
    sv, Xs = shap_cache[h]
    shap.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(9, 6))
    plt.title(f"SHAP summary — horizon {h} jam"); plt.tight_layout()
    plt.savefig(f"../figures/f4_shap_summary_h{h}.png", dpi=120); plt.show()

# %% [markdown]
# ## 2. Partial dependence (horizon 24 jam)

# %%
m24 = joblib.load("../models/lgbm_direct_h24.joblib")
Xt24, yt24 = test_xy(24)
Xs = Xt24.sample(2000, random_state=1)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
PartialDependenceDisplay.from_estimator(m24, Xs, [("temp_c_lag0", "rh_lag0")], ax=ax[0], kind="average", grid_resolution=20)
PartialDependenceDisplay.from_estimator(m24, Xs, ["cloud_rmean6", "sw_rad_rsum24"], ax=ax[1:], kind="average", grid_resolution=20)
plt.suptitle("Partial dependence — prakiraan HI 24 jam ke depan"); plt.tight_layout()
plt.savefig("../figures/f4_pdp_h24.png", dpi=120); plt.show()

# %% [markdown]
# ## 3. Analisis kesalahan (horizon 1 dan 24 jam)

# %%
ea = {}
for h in (1, 24):
    m = joblib.load(f"../models/lgbm_direct_h{h}.joblib")
    Xt, yt = test_xy(h)
    p = m.predict(Xt)
    tt = Xt.index + pd.Timedelta(hours=h)
    ea[h] = pd.DataFrame({"y": yt.values, "pred": p, "err": p - yt.values,
                          "persist": Xt["hi_f_lag0"].values,
                          "cloud_tgt": df.cloud_pct.reindex(tt).values,
                          "rad_tgt": df.sw_rad.reindex(tt).values,
                          "hour_tgt": tt.hour, "month_tgt": tt.month}, index=tt)
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
for h, e in ea.items():
    e.err.abs().groupby(e.month_tgt).mean().plot(ax=ax[0], marker="o", label=f"h={h}")
    e.err.abs().groupby(e.hour_tgt).mean().plot(ax=ax[1], marker="o", label=f"h={h}")
ax[0].set(title="MAE per bulan (2025)", xlabel="Bulan", ylabel="MAE (°F)"); ax[0].legend()
ax[1].set(title="MAE per jam target", xlabel="Jam (WIB)", ylabel="MAE (°F)"); ax[1].legend()
plt.tight_layout(); plt.savefig("../figures/f4_error_month_hour.png", dpi=120); plt.show()

# %%
# rezim awan pada jam siang (10–16 WIB) di waktu target
rows = []
for h, e in ea.items():
    d = e[(e.hour_tgt >= 10) & (e.hour_tgt <= 16)].copy()
    d["Rezim awan target"] = pd.cut(d.cloud_tgt, [-1, 30, 70, 95, 101], labels=["Cerah (≤30%)", "Sebagian (30–70%)", "Berawan (70–95%)", "Mendung total (>95%)"])
    g = d.groupby("Rezim awan target").agg(n=("err", "size"), MAE=("err", lambda x: x.abs().mean()), Bias=("err", "mean"))
    g["h"] = h; rows.append(g.reset_index())
CL = pd.concat(rows); CL.to_csv("../results/phase4_error_by_cloud.csv", index=False); CL.round(2)

# %%
rows = []
for h, e in ea.items():
    c = nws_category(pd.Series(e.y.values))
    g = e.assign(cat=c.values).groupby("cat", observed=True).agg(n=("err", "size"), MAE=("err", lambda x: x.abs().mean()), Bias=("err", "mean"))
    g["h"] = h; rows.append(g.reset_index())
CAT = pd.concat(rows); CAT.to_csv("../results/phase4_error_by_category.csv", index=False)
print("Galat per kategori NWS aktual (bias negatif = model meremehkan panas):"); CAT.round(2)

# %%
e = ea[24]
daily = e.err.abs().resample("D").mean().sort_values(ascending=False).head(10)
worst = pd.DataFrame({"MAE harian (°F)": daily.round(2),
                      "HI maks aktual": e.y.resample("D").max().reindex(daily.index).round(1),
                      "HI maks prediksi": e.pred.resample("D").max().reindex(daily.index).round(1),
                      "Awan rata-rata siang (%)": e[(e.hour_tgt >= 10) & (e.hour_tgt <= 16)].cloud_tgt.resample("D").mean().reindex(daily.index).round(0)})
print("10 hari dengan galat prakiraan 24 jam terbesar di 2025:"); worst

# %% [markdown]
# ## Catatan untuk analisis tren jangka panjang
# Tren jumlah hari berbahaya per tahun (1990–2025) membutuhkan riwayat yang lebih panjang. Skrip `scripts/fetch_openmeteo_history.py` menarik data titik yang sama sejak 1990; setelah diunduh, jalankan sel di bawah dengan `LONG = True`.

# %%
LONG = False
if LONG:
    dl = load_data("../data/jakarta_1990_2025.csv")
    dm = dl.hi_f.resample("D").max()
    yearly = pd.DataFrame({"Hari ≥100°F": (dm >= 100).groupby(dm.index.year).sum(), "Hari ≥103°F": (dm >= 103).groupby(dm.index.year).sum()})
    yearly.plot(marker="o", figsize=(12, 4), title="Jumlah hari panas per tahun, Jakarta")
    from scipy.stats import kendalltau
    print("Uji tren Mann-Kendall (Kendall tau vs tahun):", kendalltau(yearly.index, yearly["Hari ≥100°F"]))

# %% [markdown]
# ## Kesimpulan Fase 4
# - Porsi |SHAP| bergeser dengan horizon: **riwayat HI** dominan di h=1 (46%), lalu di h=24–72 didominasi **kalender/jam target** (29–40%) dan **radiasi** (32–34%). Untuk prakiraan jauh, model pada dasarnya mempelajari siklus harian + "seberapa cerah hari-hari terakhir".
# - Galat paling besar saat **mendung total** di jam siang (MAE h=24: 3,6 °F vs 1,8 °F saat cerah), dengan bias positif: model mengira siang akan panas padahal tertutup awan/hujan. Hujan konvektif sore adalah sumber kegagalan utama, sehingga data presipitasi/NWP adalah tambahan yang paling menjanjikan.
# - Model **meremehkan kondisi paling panas** (bias −1,5 °F pada Extreme Caution dan −4,2 °F pada Danger di h=24), efek *regression to the mean* yang umum pada loss kuadrat. Kandidat perbaikan: loss kuantil atas, pembobotan sampel ekstrem, atau model khusus ekor distribusi.
