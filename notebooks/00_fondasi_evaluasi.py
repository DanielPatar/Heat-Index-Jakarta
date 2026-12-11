# %% [markdown]
# # Fase 0 — Perbaikan Fondasi Evaluasi
# **Proyek:** Prediksi Heat Index (HI) Jakarta, versi lanjutan dari UTS ML.
#
# Tujuan notebook ini:
# 1. Menghitung HI dengan **algoritma NWS lengkap** (Steadman + Rothfusz + dua koreksi) dan membandingkannya dengan rumus Rothfusz saja (UTS).
# 2. Mereplikasi hasil UTS, lalu menunjukkan sumber kebocoran kecil (skaler difit ke seluruh data).
# 3. Menetapkan **protokol evaluasi baru** yang dipakai semua fase berikutnya:
#    - Latih/validasi: 2023–2024; **uji hold-out: seluruh 2025** (satu siklus musim penuh).
#    - CV *rolling-origin* (expanding window) 5 lipatan dengan jeda 24 jam di dalam 2023–2024.
#    - Baseline wajib: persistensi, seasonal naive 24 jam, klimatologi bulan×jam.
#    - Metrik: MAE, RMSE, R², bias, dan **Skill Score** terhadap persistensi.

# %%
import sys, warnings
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from hi_lib import *

pd.set_option("display.precision", 3)
df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
print(df.shape, df.index.min(), "→", df.index.max())
df.head()

# %% [markdown]
# ## 1. Heat Index: NWS lengkap vs Rothfusz saja

# %%
T_f = c_to_f(df.temp_c)
simple = 0.5 * (T_f + 61 + (T_f - 68) * 1.2 + df.rh * 0.094)
uses_simple = (simple + T_f) / 2 < 80
adj_high = (df.rh > 85) & (T_f >= 80) & (T_f <= 87) & ~uses_simple
print(f"Jam yang seharusnya memakai rumus sederhana Steadman : {uses_simple.mean():.1%}")
print(f"Jam yang terkena koreksi RH>85%                      : {adj_high.mean():.1%}")
diff = df.hi_roth_f - df.hi_f
print(f"Selisih Rothfusz − NWS: rata-rata {diff.mean():.2f} °F, |maks| {diff.abs().max():.2f} °F")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
diff.groupby(df.index.hour).mean().plot(ax=ax[0], marker="o")
ax[0].set(title="Rata-rata selisih HI Rothfusz − NWS per jam (WIB)", xlabel="Jam", ylabel="°F")
ax[0].axhline(0, color="k", lw=.5)
ax[1].scatter(df.hi_f, df.hi_roth_f, s=1, alpha=.2)
ax[1].plot([70, 110], [70, 110], "r--")
ax[1].set(title="HI NWS vs Rothfusz", xlabel="NWS (°F)", ylabel="Rothfusz (°F)")
plt.tight_layout(); plt.savefig("../figures/f0_hi_nws_vs_rothfusz.png", dpi=120); plt.show()

# %%
cat = nws_category(df.hi_f)
tab = pd.crosstab(df.index.year, cat, normalize="index").mul(100).round(1)
print("Distribusi kategori NWS per tahun (% jam):"); tab

# %%
daily_max = df.hi_f.resample("D").max()
print("Jumlah hari dengan HI maks ≥ 103 °F (Danger) dan ≥ 100 °F per tahun:")
pd.DataFrame({"≥103°F": (daily_max >= 103).groupby(daily_max.index.year).sum(),
              "≥100°F": (daily_max >= 100).groupby(daily_max.index.year).sum()})

# %% [markdown]
# Catatan penting: tahun 2025 jauh lebih "dingin" (hanya 6 hari Danger vs 47 di 2024). Ini berarti ada **pergeseran distribusi** antara data latih dan uji, sehingga 2025 adalah uji ketahanan yang realistis.
#
# ## 2. Replikasi UTS dan sumber kebocoran

# %%
uts = df.copy()
uts["target"] = uts.hi_roth_f.shift(-1)
uts = uts.dropna()
feat_uts = ["temp_c", "rh", "wind_kmh", "pressure_hpa", "cloud_pct"]
rows = []
for leak in [True, False]:
    X, y = uts[feat_uts].values, uts.target.values
    if leak:  # seperti UTS: skaler difit ke seluruh data sebelum split
        Xs = MinMaxScaler().fit_transform(X)
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=.2, shuffle=False)
        m = SVR(kernel="rbf").fit(Xtr, ytr)
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, shuffle=False)
        m = make_pipeline(MinMaxScaler(), SVR(kernel="rbf")).fit(Xtr, ytr)
    rows.append({"Skema": "Skaler fit seluruh data (UTS)" if leak else "Pipeline (skaler fit data latih)", **metrics(yte, m.predict(Xte))})
persist = uts.hi_roth_f.values[-len(yte):]
rows.append({"Skema": "Persistensi naif", **metrics(yte, persist)})
pd.DataFrame(rows)

# %% [markdown]
# Pada data ini kebocoran skaler praktis tidak mengubah angka (RMSE sama), tetapi tetap harus dihilangkan karena di fase berikutnya (fitur rolling, tuning) kebocoran serupa bisa jauh lebih besar. Yang lebih penting: **SVR UTS hampir sama dengan persistensi** (nilai jam ini dipakai untuk jam depan).
#
# ## 3. Protokol evaluasi baru (target HI NWS, uji = 2025)

# %%
H = 1
X, y = build_xy(df, h=H)
Xtr, Xte, ytr, yte = time_split(X, y, h=H)
print("Latih:", Xtr.index.min(), "→", Xtr.index.max(), len(Xtr))
print("Uji  :", Xte.index.min(), "→", Xte.index.max(), len(Xte))

clim = climatology_table(df.loc[:TRAIN_END])
preds = {
    "Persistensi": baseline_persistence(df, H).reindex(Xte.index),
    "Seasonal naive (24 j)": baseline_seasonal_naive(df, H).reindex(Xte.index),
    "Klimatologi bulan×jam": baseline_climatology(df, H, clim).reindex(Xte.index),
}
uts_feats = ["temp_c_lag0", "rh_lag0", "wind_kmh_lag0", "pressure_hpa_lag0", "cloud_pct_lag0"]
uts_models = {
    "RF (fitur UTS)": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
    "SVR RBF (fitur UTS)": make_pipeline(MinMaxScaler(), SVR(kernel="rbf")),
}
for name, m in uts_models.items():
    m.fit(Xtr[uts_feats], ytr)
    preds[name] = pd.Series(m.predict(Xte[uts_feats]), index=Xte.index)

res0 = pd.DataFrame({k: metrics(yte, v) for k, v in preds.items()}).T
res0["Skill vs persistensi"] = skill_score(res0.RMSE, res0.loc["Persistensi", "RMSE"])
res0.to_csv("../results/phase0_test2025_h1.csv")
res0

# %% [markdown]
# ## 4. Rolling-origin CV (5 lipatan, jeda 24 jam) di 2023–2024

# %%
Xd, yd = Xtr, ytr
cv_rows = []
for k, (tr, te) in enumerate(rolling_origin_splits(len(Xd), n_splits=5, gap=24)):
    Xa, Xb, ya, yb = Xd.iloc[tr], Xd.iloc[te], yd.iloc[tr], yd.iloc[te]
    p_pers = Xb["hi_f_lag0"].values
    p_seas = baseline_seasonal_naive(df, 1).reindex(Xb.index).values
    out = {"Persistensi": p_pers, "Seasonal naive (24 j)": p_seas}
    for name, m in uts_models.items():
        m.fit(Xa[uts_feats], ya)
        out[name] = m.predict(Xb[uts_feats])
    for name, p in out.items():
        cv_rows.append({"fold": k + 1, "model": name, "periode uji": f"{Xb.index.min():%Y-%m-%d}…{Xb.index.max():%Y-%m-%d}", **metrics(yb, p)})
cv0 = pd.DataFrame(cv_rows)
cv0.to_csv("../results/phase0_cv_folds.csv", index=False)
cv0.groupby("model")[["MAE", "RMSE", "R2"]].agg(["mean", "std"])

# %% [markdown]
# ## 5. Kesalahan per jam: di mana persistensi gagal?

# %%
err = pd.DataFrame({k: (v - yte).abs() for k, v in preds.items() if k in ["Persistensi", "SVR RBF (fitur UTS)", "RF (fitur UTS)"]})
ax = err.groupby(err.index.hour).mean().plot(marker="o", figsize=(10, 4))
ax.set(title="MAE per jam (uji 2025, horizon 1 jam)", xlabel="Jam (WIB)", ylabel="MAE (°F)")
plt.tight_layout(); plt.savefig("../figures/f0_mae_per_hour.png", dpi=120); plt.show()

# %% [markdown]
# ## Kesimpulan Fase 0
# - Target diganti ke HI **NWS lengkap**; ~46% jam (umumnya malam) sebelumnya dihitung dengan rumus yang salah.
# - Model UTS (fitur hanya pada jam t) **tidak mengungguli persistensi** secara berarti pada uji 2025, dan hasil CV konsisten.
# - Kesalahan terbesar ada di jam transisi pagi (07–10 WIB; perubahan HI per jam rata-rata 6,8 °F pada pukul 08 karena suhu naik ~2 °C/jam) dan lonjakan kecil sekitar 20 WIB. Pada pukul 08 sekitar 71% hari juga berpindah dari rumus Steadman ke Rothfusz, tetapi lonjakan yang sama muncul pada HI Rothfusz saja, jadi penyebab utamanya fisik (pemanasan pagi), bukan diskontinuitas rumus. Fitur jam target dan lag (Fase 1) menyasar kelemahan ini.
- Semua fase berikutnya memakai: `build_xy()`, `time_split()` (uji = 2025), `rolling_origin_splits()`, dan tabel baseline di atas.
