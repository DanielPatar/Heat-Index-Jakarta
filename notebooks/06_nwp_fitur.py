# %% [markdown]
# # Fase 2b/3b — Menambahkan Prakiraan Cuaca Numerik (NWP, ECMWF IFS 0,25°)
# Temuan Fase 2–3: di atas ~24 jam, riwayat lokal hampir tidak memberi informasi di luar klimatologi. Notebook ini menguji apakah **prakiraan NWP** (arsip Open-Meteo Previous Runs API) menaikkan skill.
#
# **Aturan anti-kebocoran yang dipakai.** Kolom `*_previous_dayK` berisi prakiraan untuk waktu valid v yang diterbitkan paling lambat v − 24·K jam. Untuk prakiraan yang diterbitkan pada waktu t dengan horizon h (v = t + h), hanya kolom dengan **K = ceil(h/24)** yang boleh dipakai, sehingga terbitannya ≤ t. Fitur tambahan hanya memakai v, v−1, v−2, v−3 (bukan sesudah v). Ini konservatif: data NWP yang benar-benar tersedia saat t bisa lebih segar.
#
# **Batasan data.** Arsip NWP baru tersedia mulai **Feb–Mar 2024**, jadi model ber-NWP hanya punya ~9,5 bulan data latih (Mar–Des 2024). Uji tetap seluruh 2025, dengan titik terbit yang sama seperti Fase 2. Prakiraan H+3 tidak bisa dibuat karena butuh `previous_day4`.

# %%
import sys, warnings, json
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from hi_lib import *

df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
nwp = pd.read_csv("../data/nwp_ecmwf_ifs025.csv", parse_dates=["time"]).set_index("time").reindex(df.index)
params = json.load(open("../models/lgbm_best_params.json"))
HORIZONS = [1, 3, 6, 12, 24, 48, 72]; HMAX = 72
NWP_START = "2024-03-15"  # semua kolom previous_day1..3 (termasuk RH) sudah lengkap
print("Kelengkapan NWP per kuartal (T previous_day1):")
print(nwp["temperature_2m_previous_day1_nwp"].notna().groupby(nwp.index.to_period("Q")).mean().round(2).to_dict())

origins = df.loc["2025-01-01":].index
origins = origins[origins + pd.Timedelta(hours=HMAX) <= df.index.max()]
Y = pd.DataFrame({h: df.hi_f.shift(-h).reindex(origins) for h in HORIZONS})

# %% [markdown]
# ## 1. Kualitas NWP: prakiraan T/RH vs data reanalisis (target)

# %%
rows = []
for k in (1, 2, 3):
    T, R = nwp[f"temperature_2m_previous_day{k}_nwp"], nwp[f"relative_humidity_2m_previous_day{k}_nwp"]
    hi_n = pd.Series(heat_index_nws(T.values, np.clip(R.values, 0, 100)), index=df.index)
    m = hi_n.notna() & (df.index >= "2025-01-01")
    rows.append({"Prakiraan": f"previous_day{k} (terbit ≥ {24*k} j sebelum waktu valid)", "Bias T (°C)": (T - df.temp_c)[m].mean(),
                 "Bias RH (%)": (R - df.rh)[m].mean(), **{f"HI {a}": b for a, b in metrics(df.hi_f[m], hi_n[m]).items()}})
pd.DataFrame(rows).round(3)

# %% [markdown]
# ## 2. Fitur NWP untuk horizon h

# %%
NV = {"T": "temperature_2m", "RH": "relative_humidity_2m", "CC": "cloud_cover", "PR": "precipitation"}

def nwp_features(h, index):
    k = int(np.ceil(h / 24))
    v = index + pd.Timedelta(hours=h)
    out = {}
    for short, var in NV.items():
        s = nwp[f"{var}_previous_day{k}_nwp"]
        for lag in (0, 1, 2, 3):
            out[f"nwp_{short}_v-{lag}"] = s.reindex(v - pd.Timedelta(hours=lag)).values
    f = pd.DataFrame(out, index=index)
    f["nwp_HI_v"] = heat_index_nws(f["nwp_T_v-0"].values, np.clip(f["nwp_RH_v-0"].values, 0, 100))
    f["nwp_PR_sum4"] = f[[f"nwp_PR_v-{l}" for l in range(4)]].sum(axis=1, min_count=4)
    f["nwp_CC_mean4"] = f[[f"nwp_CC_v-{l}" for l in range(4)]].mean(axis=1)
    f["nwp_lead_k"] = k
    return f

Fall = make_features(df)
P = {}

# %% [markdown]
# ## 3. Model per horizon
# - **NWP mentah**: HI dihitung langsung dari T & RH prakiraan.
# - **NWP + koreksi bias**: dikurangi bias rata-rata per jam-valid (dihitung pada Mar–Des 2024).
# - **LightGBM lokal (periode sama)**: tanpa NWP, dilatih hanya Mar–Des 2024, pembanding yang adil.
# - **LightGBM lokal + NWP**: fitur Fase 1 + fitur NWP (pendekatan *model output statistics* / MOS).
# - Pembanding dari Fase 2: LightGBM lokal dilatih penuh 2023–2024, dan SARIMA.

# %%
for h in HORIZONS:
    Xl = Fall.join(target_time_features(df.index, h))
    Xn = Xl.join(nwp_features(h, df.index))
    y = df.hi_f.shift(-h)
    tr = (df.index >= pd.Timestamp(NWP_START)) & (df.index <= pd.Timestamp(TRAIN_END) - pd.Timedelta(hours=h))
    okn = Xn.notna().all(axis=1) & y.notna()
    okl = Xl.notna().all(axis=1) & y.notna()
    raw = Xn["nwp_HI_v"]
    vh = (df.index + pd.Timedelta(hours=h)).hour
    bias = (raw - y)[tr & okn].groupby(vh[tr & okn]).mean()
    P.setdefault("NWP mentah", {})[h] = raw.reindex(origins).values
    P.setdefault("NWP + koreksi bias per jam", {})[h] = (raw - bias.reindex(vh).values).reindex(origins).values
    p_short = {**params, "n_estimators": 600, "learning_rate": 0.02}  # data latih lebih sedikit
    m_l = lgb.LGBMRegressor(**p_short, verbose=-1, n_jobs=4).fit(Xl[tr & okl], y[tr & okl])
    P.setdefault("LightGBM lokal (Mar–Des 2024)", {})[h] = m_l.predict(Xl.reindex(origins))
    m_n = lgb.LGBMRegressor(**p_short, verbose=-1, n_jobs=4).fit(Xn[tr & okn], y[tr & okn])
    P.setdefault("LightGBM lokal + NWP (Mar–Des 2024)", {})[h] = m_n.predict(Xn.reindex(origins))
    if h == 24:
        imp24 = pd.Series(m_n.booster_.feature_importance("gain"), index=Xn.columns).sort_values(ascending=False)
    print(f"h={h}: latih {int((tr & okn).sum())} baris")
P = {k: pd.DataFrame(v, index=origins) for k, v in P.items()}
prev = pd.read_parquet("../results/phase2_predictions.parquet")
for name in ["LightGBM direct", "SARIMA", "Klimatologi", "Persistensi"]:
    P[f"{name} (Fase 2)"] = pd.DataFrame({h: prev[f"{name}|{h}"].reindex(origins).values for h in HORIZONS}, index=origins)

# %%
rows = []
for name, Pm in P.items():
    for h in HORIZONS:
        ok = Pm[h].notna() & Y[h].notna()
        rows.append({"Model": name, "h": h, **metrics(Y[h][ok], Pm[h][ok])})
R6 = pd.DataFrame(rows); R6.to_csv("../results/phase6_nwp_metrics_by_horizon.csv", index=False)
rmse = R6.pivot(index="Model", columns="h", values="RMSE")
print("RMSE (°F), uji 2025:"); display(rmse.sort_values(24).round(2))
ref = rmse.loc[["Klimatologi (Fase 2)", "Persistensi (Fase 2)"]].min()
print("Skill vs baseline naif terbaik:"); display((1 - rmse / ref).sort_values(24, ascending=False).round(3))

# %%
dm_rows = []
for h in HORIZONS:
    a, b = P["LightGBM lokal + NWP (Mar–Des 2024)"][h], P["LightGBM direct (Fase 2)"][h]
    ok = a.notna() & b.notna()
    dm, p = diebold_mariano(Y[h][ok], a[ok], b[ok], h=h)
    dm_rows.append({"h": h, "RMSE +NWP": metrics(Y[h][ok], a[ok])["RMSE"], "RMSE Fase 2": metrics(Y[h][ok], b[ok])["RMSE"], "DM": dm, "p-value": p})
DM6 = pd.DataFrame(dm_rows); DM6.to_csv("../results/phase6_dm_nwp_vs_phase2.csv", index=False); DM6.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
show = ["Persistensi (Fase 2)", "Klimatologi (Fase 2)", "SARIMA (Fase 2)", "LightGBM direct (Fase 2)", "NWP mentah",
        "NWP + koreksi bias per jam", "LightGBM lokal (Mar–Des 2024)", "LightGBM lokal + NWP (Mar–Des 2024)"]
sty = {"Persistensi (Fase 2)": "k--", "Klimatologi (Fase 2)": "k-."}
for n in show:
    ax[0].plot(HORIZONS, rmse.loc[n], sty.get(n, "-o"), label=n, ms=4, lw=2.5 if "+ NWP" in n else 1.5)
ax[0].set(xscale="log", xticks=HORIZONS, xticklabels=HORIZONS, ylim=(1.5, 6), xlabel="Horizon (jam)", ylabel="RMSE (°F)", title="Dampak fitur NWP — uji 2025")
ax[0].legend(fontsize=8)
imp24.head(15)[::-1].plot(kind="barh", ax=ax[1]); ax[1].set(title="Fitur terpenting (gain), LightGBM + NWP, h=24")
plt.tight_layout(); plt.savefig("../figures/f6_nwp_error_vs_horizon.png", dpi=130); plt.show()

# %% [markdown]
# ## 4. Sistem peringatan hari panas dengan NWP (terbit 07.00 WIB)
# Untuk hari target D+L, seluruh jam 00–23 harus memakai prakiraan yang terbit ≤ 07.00 hari D → K = L + 1. Jadi H+1 memakai `previous_day2` dan H+2 memakai `previous_day3`.

# %%
dmax = df.hi_f.resample("D").max()
issue = df.index[df.index.hour == 7]
tr_d = dmax.loc[:TRAIN_END]; clim_p = (tr_d >= 100).groupby(tr_d.index.month).mean()
prev_d = dmax.shift(1)

def warn_table(L):
    K = L + 1
    T, Rh = nwp[f"temperature_2m_previous_day{K}_nwp"], nwp[f"relative_humidity_2m_previous_day{K}_nwp"]
    hi_n = pd.Series(heat_index_nws(T.values, np.clip(Rh.values, 0, 100)), index=df.index)
    day = hi_n.resample("D")
    nd = pd.DataFrame({"nwp_HImax": day.max(), "nwp_HImean": day.mean(),
                       "nwp_Tmax": T.resample("D").max(), "nwp_RHmin": Rh.resample("D").min(),
                       "nwp_PRsum": nwp[f"precipitation_previous_day{K}_nwp"].resample("D").sum(min_count=20),
                       "nwp_CCmean": nwp[f"cloud_cover_previous_day{K}_nwp"].resample("D").mean()})
    tday = issue.normalize() + pd.Timedelta(days=L)
    X = pd.DataFrame(index=tday)
    X[nd.columns] = nd.reindex(tday).values
    X["hi_now"] = df.hi_f.reindex(issue).values
    X["dmax_yday"] = prev_d.reindex(issue.normalize()).values
    X["dmax_mean7"] = prev_d.rolling(7).mean().reindex(issue.normalize()).values
    X["clim_freq"] = clim_p.reindex(tday.month).values
    y = dmax.reindex(tday)
    ok = X.notna().all(axis=1).values & y.notna().values
    return X[ok], (y[ok] >= 100).astype(int), y[ok]

wrows = []
old = pd.read_csv("../results/phase3_warning_eval.csv")
for L in (1, 2):
    X, yb, ymax = warn_table(L)
    tr = (X.index >= pd.Timestamp(NWP_START)) & (X.index <= pd.Timestamp("2024-12-31")); te = X.index >= pd.Timestamp("2025-01-01")
    bs_clim = brier_score_loss(yb[te], X.loc[te, "clim_freq"])
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(X[tr], yb[tr])
    p_lr = lr.predict_proba(X[te])[:, 1]
    # ambang dipilih pada data latih (CSI maksimum)
    p_tr = lr.predict_proba(X[tr])[:, 1]
    def csi(yv, p, t):
        yh = p >= t; tp = (yh & (yv == 1)).sum(); fp = (yh & (yv == 0)).sum(); fn = (~yh & (yv == 1)).sum()
        return tp / max(tp + fn, 1), fp / max(tp + fp, 1), tp / max(tp + fp + fn, 1)
    grid = np.linspace(0.05, 0.8, 31); thr = grid[np.argmax([csi(yb[tr].values, p_tr, g)[2] for g in grid])]
    pod, far, c = csi(yb[te].values, p_lr, thr)
    # NWP mentah: P = 1 bila HI maks prakiraan ≥ 100
    raw = (X.loc[te, "nwp_HImax"] >= 100).astype(float).values
    pod_r, far_r, c_r = csi(yb[te].values, raw, 0.5)
    o = old[(old.Ambang == "≥100°F") & (old.Lead == f"H+{L}") & (old.Model == "Logistic regression")].iloc[0]
    wrows += [
        {"Lead": f"H+{L}", "Model": "Logistic regression tanpa NWP (Fase 3)", "BSS vs klim": o["BSS vs klim"], "ROC-AUC": o["ROC-AUC"], "PR-AUC": o["PR-AUC"], "POD": o.POD, "FAR": o.FAR, "CSI": o.CSI},
        {"Lead": f"H+{L}", "Model": "NWP mentah (HI maks ≥ 100)", "BSS vs klim": 1 - brier_score_loss(yb[te], raw) / bs_clim, "ROC-AUC": roc_auc_score(yb[te], X.loc[te, "nwp_HImax"]), "PR-AUC": average_precision_score(yb[te], X.loc[te, "nwp_HImax"]), "POD": pod_r, "FAR": far_r, "CSI": c_r},
        {"Lead": f"H+{L}", "Model": "Logistic regression + NWP", "BSS vs klim": 1 - brier_score_loss(yb[te], p_lr) / bs_clim, "ROC-AUC": roc_auc_score(yb[te], p_lr), "PR-AUC": average_precision_score(yb[te], p_lr), "POD": pod, "FAR": far, "CSI": c},
    ]
    print(f"H+{L}: latih {tr.sum()} hari, uji {te.sum()} hari, kejadian uji {int(yb[te].sum())}; MAE HI maks NWP mentah {np.mean(np.abs(X.loc[te,'nwp_HImax']-ymax[te])):.2f} °F")
W6 = pd.DataFrame(wrows); W6.to_csv("../results/phase6_nwp_warning.csv", index=False); W6.round(3)

# %% [markdown]
# ## Kesimpulan
# - NWP mentah sendiri **lebih buruk** dari model lokal (RMSE HI 3,5 °F; T terlalu dingin ~0,6 °C dan RH terlalu tinggi ~2,5–3%). Koreksi bias per jam saja menurunkannya ke 3,05 °F.
# - **LightGBM lokal + NWP** (pendekatan MOS) menurunkan RMSE secara signifikan di semua horizon ≥ 3 jam: h=24 **3,44 → 2,90 °F (−16%)**, h=72 3,74 → 3,40 °F; uji DM p < 0,001. Padahal data latihnya hanya ~9,5 bulan (vs 2 tahun di Fase 2). Di h=1 tidak ada beda (riwayat lokal sudah cukup).
# - Model lokal yang dilatih pada periode pendek yang sama (tanpa NWP) justru lebih buruk dari Fase 2, jadi **peningkatan berasal dari NWP, bukan dari periode latih.**
# - **Peringatan hari panas ≥100 °F**: BSS naik dari 0,12 ke **0,35** (H+1) dan 0,28 (H+2), ROC-AUC 0,74 → 0,85, CSI 0,30 → 0,43, dengan FAR turun dari 0,69 ke 0,43.
# - Catatan kejujuran untuk paper: target (Open-Meteo "best match") juga berasal dari keluarga model ECMWF, jadi sebagian kecocokan bisa karena sumber yang sama. Validasi terhadap observasi BMKG tetap diperlukan sebelum mengklaim akurasi "dunia nyata".
