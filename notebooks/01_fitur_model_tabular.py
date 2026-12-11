# %% [markdown]
# # Fase 1 — Rekayasa Fitur dan Model Tabular Kuat (horizon 1 jam)
# - Fitur: lag HI 0–48 jam, rolling mean/max/std (3, 6, 24 j), delta, lag variabel cuaca, radiasi, titik embun, sin/cos jam & hari, indikator musim, jam target.
# - Model: Ridge, Random Forest, SVR (fitur baru, agar adil terhadap UTS), HistGradientBoosting, LightGBM (default dan hasil tuning Optuna di dalam CV waktu).
# - Studi ablasi kelompok fitur, dan uji signifikansi **Diebold-Mariano**.
# - Protokol dari Fase 0: latih 2023–2024, uji 2025, CV rolling-origin.

# %%
import sys, warnings, json, time
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb, optuna, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from hi_lib import *
optuna.logging.set_verbosity(optuna.logging.WARNING)

df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
H = 1
X, y = build_xy(df, h=H)
Xtr, Xte, ytr, yte = time_split(X, y, h=H)
print("Jumlah fitur:", X.shape[1]); print(list(X.columns))

# %% [markdown]
# ## 1. Tuning LightGBM dengan Optuna (hanya di data 2023–2024, CV rolling-origin 3 lipatan)

# %%
folds = list(rolling_origin_splits(len(Xtr), n_splits=3, gap=24, min_train_frac=0.5))

def cv_rmse(params):
    s = []
    for tr, va in folds:
        m = lgb.LGBMRegressor(**params, n_estimators=2000, verbose=-1, n_jobs=4)
        m.fit(Xtr.iloc[tr], ytr.iloc[tr], eval_set=[(Xtr.iloc[va], ytr.iloc[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        s.append(metrics(ytr.iloc[va], m.predict(Xtr.iloc[va]))["RMSE"])
    return np.mean(s)

def objective(trial):
    p = dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
             min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
             subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
             colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
             reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
    return cv_rmse(p)

t0 = time.time()
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=30)
best_params = {**study.best_params, "subsample_freq": 1}
print(f"Selesai {time.time()-t0:.0f} dtk. CV RMSE terbaik {study.best_value:.3f}"); best_params

# %%
# jumlah pohon: rata-rata best_iteration di CV
iters = []
for tr, va in folds:
    m = lgb.LGBMRegressor(**best_params, n_estimators=3000, verbose=-1, n_jobs=4)
    m.fit(Xtr.iloc[tr], ytr.iloc[tr], eval_set=[(Xtr.iloc[va], ytr.iloc[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    iters.append(m.best_iteration_)
best_params["n_estimators"] = int(np.mean(iters) * 1.1)
json.dump(best_params, open("../models/lgbm_best_params.json", "w"), indent=2)
best_params

# %% [markdown]
# ## 2. Perbandingan model pada uji 2025

# %%
uts_feats = ["temp_c_lag0", "rh_lag0", "wind_kmh_lag0", "pressure_hpa_lag0", "cloud_pct_lag0"]
models = {
    "Ridge (fitur lengkap)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest (fitur lengkap)": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=4, random_state=42),
    "SVR RBF (fitur lengkap)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1)),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=42),
    "LightGBM (default)": lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, verbose=-1, n_jobs=4),
    "LightGBM (Optuna)": lgb.LGBMRegressor(**best_params, verbose=-1, n_jobs=4),
}
preds = {"Persistensi": Xte["hi_f_lag0"]}
m_uts = make_pipeline(MinMaxScaler(), SVR(kernel="rbf")).fit(Xtr[uts_feats], ytr)
preds["SVR RBF (fitur UTS)"] = pd.Series(m_uts.predict(Xte[uts_feats]), index=Xte.index)
fit_time = {}
for name, m in models.items():
    t0 = time.time(); m.fit(Xtr, ytr); fit_time[name] = time.time() - t0
    preds[name] = pd.Series(m.predict(Xte), index=Xte.index)

res1 = pd.DataFrame({k: metrics(yte, v) for k, v in preds.items()}).T
res1["Skill vs persistensi"] = skill_score(res1.RMSE, res1.loc["Persistensi", "RMSE"])
res1["Waktu latih (dtk)"] = pd.Series(fit_time)
res1 = res1.sort_values("RMSE")
res1.to_csv("../results/phase1_test2025_h1.csv")
joblib.dump(models["LightGBM (Optuna)"], "../models/lgbm_h1.joblib")
pd.DataFrame(preds).assign(y=yte).to_parquet("../results/phase1_preds_h1.parquet")
res1

# %% [markdown]
# ## 3. Uji Diebold-Mariano (kuadrat galat, H0: akurasi sama)

# %%
best = res1.index[0]
dm_rows = []
for other in res1.index[1:]:
    dm, p = diebold_mariano(yte, preds[best], preds[other], h=H)
    dm_rows.append({"A": best, "B": other, "DM": dm, "p-value": p, "A lebih baik (p<0,05)": (dm < 0) and (p < 0.05)})
dm_svr, p_svr = diebold_mariano(yte, preds["SVR RBF (fitur UTS)"], preds["Persistensi"], h=H)
dm_rows.append({"A": "SVR RBF (fitur UTS)", "B": "Persistensi", "DM": dm_svr, "p-value": p_svr, "A lebih baik (p<0,05)": (dm_svr < 0) and (p_svr < 0.05)})
dm1 = pd.DataFrame(dm_rows); dm1.to_csv("../results/phase1_diebold_mariano.csv", index=False); dm1

# %% [markdown]
# ## 4. Studi ablasi (LightGBM Optuna, hapus satu kelompok fitur)

# %%
cols = X.columns
groups = {
    "Lag & rolling HI": [c for c in cols if c.startswith("hi_f_") and c != "hi_f_lag0"],
    "Variabel cuaca (semua lag)": [c for c in cols if c.split("_lag")[0].split("_d1")[0] in BASE_VARS or c in ("sw_rad_rsum24", "cloud_rmean6")],
    "Radiasi gelombang pendek": [c for c in cols if c.startswith("sw_rad")],
    "Awan": [c for c in cols if c.startswith("cloud")],
    "Fitur waktu (jam/hari/musim)": ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "season_wet", "season_dry", "season_trans", "solar_proxy"],
    "Jam target (t+h)": ["tgt_hour_sin", "tgt_hour_cos"],
}
abl = [{"Dihapus": "— (model penuh)", "n fitur": len(cols), **metrics(yte, preds["LightGBM (Optuna)"])}]
for g, gc in groups.items():
    keep = [c for c in cols if c not in gc]
    m = lgb.LGBMRegressor(**best_params, verbose=-1, n_jobs=4).fit(Xtr[keep], ytr)
    abl.append({"Dihapus": g, "n fitur": len(keep), **metrics(yte, m.predict(Xte[keep]))})
# model minimal: hanya HI saat ini + waktu
mini = ["hi_f_lag0", "hi_f_lag1", "hi_f_lag24", "hour_sin", "hour_cos", "tgt_hour_sin", "tgt_hour_cos", "doy_sin", "doy_cos"]
m = lgb.LGBMRegressor(**best_params, verbose=-1, n_jobs=4).fit(Xtr[mini], ytr)
abl.append({"Dihapus": "Model minimal (HI lag 0/1/24 + waktu saja)", "n fitur": len(mini), **metrics(yte, m.predict(Xte[mini]))})
abl1 = pd.DataFrame(abl)
abl1["ΔRMSE vs penuh"] = abl1.RMSE - abl1.RMSE.iloc[0]
abl1.to_csv("../results/phase1_ablation.csv", index=False); abl1

# %% [markdown]
# ## 5. Visualisasi

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
r = res1.sort_values("RMSE", ascending=False)
ax[0].barh(r.index, r.RMSE, color=["tab:red" if "Persist" in i else ("tab:gray" if "UTS" in i else "tab:blue") for i in r.index])
ax[0].set(title="RMSE uji 2025, horizon 1 jam", xlabel="RMSE (°F)")
week = slice("2025-10-06", "2025-10-12")
ax[1].plot(yte[week], "k", lw=2, label="Aktual")
ax[1].plot(preds["Persistensi"][week], "--", label="Persistensi")
ax[1].plot(preds["LightGBM (Optuna)"][week], label="LightGBM (Optuna)")
ax[1].legend(); ax[1].set(title="Contoh 1 minggu (Okt 2025)", ylabel="HI (°F)")
plt.tight_layout(); plt.savefig("../figures/f1_model_comparison.png", dpi=120); plt.show()

# %%
err = pd.DataFrame({k: (preds[k] - yte).abs() for k in ["Persistensi", "SVR RBF (fitur UTS)", "LightGBM (Optuna)"]})
ax = err.groupby(err.index.hour).mean().plot(marker="o", figsize=(10, 4))
ax.set(title="MAE per jam — uji 2025", xlabel="Jam (WIB)", ylabel="MAE (°F)")
plt.tight_layout(); plt.savefig("../figures/f1_mae_per_hour.png", dpi=120); plt.show()

# %% [markdown]
# ## Kesimpulan Fase 1 (uji 2025, horizon 1 jam)
# - **LightGBM (Optuna)**: RMSE 1,87 °F, R² 0,935, **skill 0,36 terhadap persistensi** (UTS: 0,03). Semua model dengan fitur lengkap (RF, SVR, HistGB, Ridge) melonjak ke RMSE 1,9–2,1 °F: **lonjakan terbesar datang dari fitur, bukan algoritma.**
# - Diebold-Mariano: LightGBM-Optuna lebih baik secara signifikan dari semua pesaing (p < 0,05), termasuk HistGB (p = 0,011) meski selisihnya hanya 0,013 °F. Perbedaan yang signifikan secara statistik belum tentu berarti secara praktis; laporkan keduanya.
# - Ablasi: menghapus **variabel cuaca** paling merugikan (+0,09 °F), disusul awan (+0,03) dan radiasi (+0,02). Menghapus lag/rolling HI atau fitur kalender **tidak** merugikan, karena informasinya redundan dengan T/RH berlag dan radiasi. Model minimal 9 fitur (HI lag + waktu) tetap jauh di atas UTS (RMSE 2,00).
