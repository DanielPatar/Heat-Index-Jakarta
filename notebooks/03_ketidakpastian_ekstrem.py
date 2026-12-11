# %% [markdown]
# # Fase 3 — Ketidakpastian dan Peringatan Hari Panas
# **Bagian A — Prakiraan probabilistik.** LightGBM *quantile regression* per horizon, lalu dikalibrasi dengan **Conformalized Quantile Regression (CQR)** dan versi *online* **Adaptive Conformal Inference (ACI)** yang menyesuaikan diri saat distribusi bergeser (2025 lebih "dingin" dari 2023–2024).
#
# **Bagian B — Sistem peringatan.** Setiap pukul 07.00 WIB, keluarkan **probabilitas hari panas** untuk H+1, H+2, H+3. Definisi kejadian:
# - *Hari panas*: HI maksimum harian ≥ 100 °F (≈ 37,8 °C) — ~23% hari 2025, cukup kejadian untuk evaluasi.
# - *Hari Danger NWS*: HI maks ≥ 103 °F — hanya 6 hari di 2025, dilaporkan sebagai pelengkap.
#
# Metrik: coverage & lebar interval, pinball loss, CRPS (aproksimasi kuantil); Brier score, Brier Skill Score vs klimatologi, ROC-AUC, PR-AUC, POD, FAR, CSI, diagram reliabilitas.

# %%
import sys, warnings, json
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.calibration import calibration_curve
from hi_lib import *

df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
params = json.load(open("../models/lgbm_best_params.json"))
qparams = {**params, "n_estimators": 600, "learning_rate": 0.03}
HORIZONS = [1, 3, 6, 12, 24, 48, 72]
QS = [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]
FIT_END, CAL_START = "2024-08-31 23:00", "2024-09-01 00:00"  # latih Jan23–Agu24, kalibrasi Sep–Des24, uji 2025
Fall = make_features(df)

# %% [markdown]
# ## A1. Quantile LightGBM + CQR per horizon

# %%
qrows, store = [], {}
for h in HORIZONS:
    Xh = Fall.join(target_time_features(df.index, h)); yh = df.hi_f.shift(-h)
    ok = Xh.notna().all(axis=1) & yh.notna()
    fit = ok & (df.index <= pd.Timestamp(FIT_END) - pd.Timedelta(hours=h))
    cal = ok & (df.index >= pd.Timestamp(CAL_START)) & (df.index <= pd.Timestamp(TRAIN_END) - pd.Timedelta(hours=h))
    te = ok & (df.index >= pd.Timestamp(TEST_START))
    Qc, Qt = {}, {}
    for q in QS:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, **qparams, verbose=-1, n_jobs=4).fit(Xh[fit], yh[fit])
        Qc[q], Qt[q] = m.predict(Xh[cal]), m.predict(Xh[te])
        if h in (1, 24, 72): joblib.dump(m, f"../models/lgbm_q{int(q*1000):03d}_h{h}.joblib")
    Qc, Qt = pd.DataFrame(Qc), pd.DataFrame(Qt)
    Qt_sorted = np.sort(Qt.values, axis=1)  # cegah quantile crossing
    yc, yt = yh[cal].values, yh[te].values
    out = {"h": h}
    for nom, lo, hi_ in [(80, 0.1, 0.9), (95, 0.025, 0.975)]:
        # CQR: skor konformal = max(lo - y, y - hi) di set kalibrasi
        s = np.maximum(Qc[lo].values - yc, yc - Qc[hi_].values)
        n = len(s); qhat = np.quantile(s, min(1, np.ceil((n + 1) * nom / 100) / n))
        L_raw, U_raw = Qt[lo].values, Qt[hi_].values
        L_cqr, U_cqr = L_raw - qhat, U_raw + qhat
        out[f"Coverage {nom}% mentah"] = np.mean((yt >= L_raw) & (yt <= U_raw))
        out[f"Coverage {nom}% CQR"] = np.mean((yt >= L_cqr) & (yt <= U_cqr))
        out[f"Lebar {nom}% CQR (°F)"] = np.mean(U_cqr - L_cqr)
        store[(h, nom)] = (Xh[te].index, yt, L_cqr, U_cqr, s, Qt[lo].values, Qt[hi_].values)
    out["Pinball rata-rata"] = np.mean([pinball(yt, Qt_sorted[:, i], q) for i, q in enumerate(QS)])
    out["CRPS (aprox)"] = crps_from_quantiles(yt, Qt_sorted, QS)
    out["MAE median"] = np.mean(np.abs(yt - Qt[0.5].values))
    # CRPS baseline klimatologi: kuantil empiris HI per bulan×jam target dari data latih
    tt = Xh[te].index + pd.Timedelta(hours=h)
    tr_df = df.loc[:TRAIN_END]
    cq = tr_df.groupby([tr_df.index.month, tr_df.index.hour]).hi_f.quantile(QS).unstack()
    Qclim = cq.reindex(list(zip(tt.month, tt.hour))).values
    out["CRPS klimatologi"] = crps_from_quantiles(yt, Qclim, QS)
    out["CRPSS vs klimatologi"] = 1 - out["CRPS (aprox)"] / out["CRPS klimatologi"]
    qrows.append(out)
    print(f"h={h} selesai")
QR = pd.DataFrame(qrows).set_index("h")
QR.to_csv("../results/phase3_quantile_cqr.csv"); QR.round(3)

# %% [markdown]
# ## A2. Adaptive Conformal Inference (ACI) — interval yang menyesuaikan diri secara online
# Pada operasi nyata, galat jam t baru diketahui h jam kemudian. ACI (Gibbs & Candès, 2021) memperbarui level α setiap kali hasil diketahui: α ← α + γ(α* − err). Ini menjaga coverage jangka panjang meski 2025 bergeser.

# %%
def aci(idx, y, Llo, Uhi, cal_scores, alpha=0.05, gamma=0.005, h=1):
    n = len(y); a_t = alpha; cover = np.zeros(n, bool); width = np.zeros(n); errs = []
    scores = list(cal_scores)
    for i in range(n):
        lvl = np.clip(1 - a_t, 0, 1)
        qhat = np.quantile(scores, lvl) if lvl < 1 else np.max(scores) * 1.5
        lo, up = Llo[i] - qhat, Uhi[i] + qhat
        cover[i] = (y[i] >= lo) & (y[i] <= up); width[i] = up - lo
        errs.append(not cover[i])
        # umpan balik terlambat h jam: perbarui dengan kejadian yang sudah diketahui
        j = i - h + 1
        if j >= 0:
            a_t = a_t + gamma * (alpha - errs[j])
            scores.append(max(Llo[j] - y[j], y[j] - Uhi[j]))
    return cover, width

aci_rows = []
for h in HORIZONS:
    idx, yt, L_cqr, U_cqr, s, Lraw, Uraw = store[(h, 95)]
    cov, wid = aci(idx, yt, Lraw, Uraw, s, alpha=0.05, gamma=0.005, h=h)
    stat_cov = np.mean((yt >= L_cqr) & (yt <= U_cqr))
    monthly = pd.Series(cov, index=idx).groupby(idx.month).mean()
    stat_month = pd.Series((yt >= L_cqr) & (yt <= U_cqr), index=idx).groupby(idx.month).mean()
    aci_rows.append({"h": h, "Coverage 95% CQR statis": stat_cov, "Coverage 95% ACI": cov.mean(),
                     "Lebar ACI (°F)": wid.mean(), "Coverage bulanan terburuk CQR": stat_month.min(),
                     "Coverage bulanan terburuk ACI": monthly.min()})
ACI = pd.DataFrame(aci_rows).set_index("h"); ACI.to_csv("../results/phase3_aci.csv"); ACI.round(3)

# %%
idx, yt, L, U, *_ = store[(24, 95)]
_, _, L8, U8, *_ = store[(24, 80)]
w = slice("2025-04-01", "2025-04-14")
s_ = pd.DataFrame({"y": yt, "L": L, "U": U, "L8": L8, "U8": U8}, index=idx).loc[w]
fig, ax = plt.subplots(figsize=(14, 4))
ax.fill_between(s_.index, s_.L, s_.U, alpha=.2, label="Interval 95% (CQR)")
ax.fill_between(s_.index, s_.L8, s_.U8, alpha=.35, label="Interval 80% (CQR)")
ax.plot(s_.index, s_.y, "k", lw=1.2, label="Aktual")
ax.set(title="Prakiraan HI 24 jam ke depan dengan interval terkalibrasi (April 2025)", ylabel="HI (°F)"); ax.legend()
plt.tight_layout(); plt.savefig("../figures/f3_interval_h24.png", dpi=120); plt.show()

# %% [markdown]
# ## B1. Data peringatan: terbit 07.00 WIB, target H+1..H+3

# %%
ISSUE_HOUR = 7
dmax = df.hi_f.resample("D").max()
issue = df.index[df.index.hour == ISSUE_HOUR]
Fi = Fall.reindex(issue)
# fitur tambahan tingkat harian (hanya data <= waktu terbit)
dmax_prev = dmax.shift(1)  # maks kemarin (sudah lengkap saat 07.00)
Fi["dmax_yday"] = dmax_prev.reindex(issue.normalize()).values
Fi["dmax_mean7"] = dmax_prev.rolling(7).mean().reindex(issue.normalize()).values
Fi["hot_days7"] = (dmax_prev >= 100).rolling(7).sum().reindex(issue.normalize()).values
tr_d = dmax.loc[:TRAIN_END]
clim_p100 = (tr_d >= 100).groupby(tr_d.index.month).mean()
clim_p103 = (tr_d >= 103).groupby(tr_d.index.month).mean()

def event_table(k, thr):
    tday = issue.normalize() + pd.Timedelta(days=k)
    X = Fi.copy()
    X["tgt_doy_sin"] = np.sin(2*np.pi*tday.dayofyear/365.25); X["tgt_doy_cos"] = np.cos(2*np.pi*tday.dayofyear/365.25)
    X["clim_freq"] = (clim_p100 if thr == 100 else clim_p103).reindex(tday.month).values
    y = (dmax.reindex(tday).values >= thr).astype(float)
    y[np.isnan(dmax.reindex(tday).values)] = np.nan
    X.index = tday; X = X[~np.isnan(y)]; y = pd.Series(y[~np.isnan(y)], index=X.index)
    ok = X.notna().all(axis=1)
    return X[ok], y[ok]

def csi_stats(y, p, thr):
    yhat = p >= thr; tp = np.sum(yhat & (y == 1)); fp = np.sum(yhat & (y == 0)); fn = np.sum(~yhat & (y == 1))
    pod = tp / max(tp + fn, 1); far = fp / max(tp + fp, 1); csi = tp / max(tp + fp + fn, 1)
    return pod, far, csi

# %% [markdown]
# ## B2. Model peringatan dan evaluasi pada 2025

# %%
cparams = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, verbose=-1, n_jobs=4)
ev_rows, rel_store = [], {}
for thr in (100, 103):
    for k in (1, 2, 3):
        X, y = event_table(k, thr)
        tr = X.index <= pd.Timestamp("2024-12-31"); te = X.index >= pd.Timestamp("2025-01-01")
        Xtr_, ytr_, Xte_, yte_ = X[tr], y[tr], X[te], y[te]
        # ambang keputusan: dipilih untuk CSI maksimum pada prediksi out-of-fold 2023–2024
        oof = np.full(len(Xtr_), np.nan)
        for a, b in rolling_origin_splits(len(Xtr_), n_splits=4, gap=3, min_train_frac=0.4):
            mm = lgb.LGBMClassifier(**cparams).fit(Xtr_.iloc[a], ytr_.iloc[a]); oof[b] = mm.predict_proba(Xtr_.iloc[b])[:, 1]
        msk = ~np.isnan(oof)
        grid = np.linspace(0.05, 0.8, 31)
        best_thr = grid[np.argmax([csi_stats(ytr_.values[msk], oof[msk], g)[2] for g in grid])]
        models = {
            "Klimatologi bulanan": Xte_["clim_freq"].values,
            "Persistensi (kemarin panas → 1)": (Xte_["dmax_yday"].values >= thr).astype(float),
            "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xtr_, ytr_).predict_proba(Xte_)[:, 1],
            "LightGBM classifier": lgb.LGBMClassifier(**cparams).fit(Xtr_, ytr_).predict_proba(Xte_)[:, 1],
        }
        bs_clim = brier_score_loss(yte_, models["Klimatologi bulanan"])
        for name, p in models.items():
            t_use = 0.5 if name.startswith("Persistensi") else best_thr
            pod, far, csi = csi_stats(yte_.values, p, t_use)
            ev_rows.append({"Ambang": f"≥{thr}°F", "Lead": f"H+{k}", "Model": name, "Kejadian uji": int(yte_.sum()), "Hari uji": len(yte_),
                            "Brier": brier_score_loss(yte_, p), "BSS vs klim": 1 - brier_score_loss(yte_, p) / bs_clim,
                            "ROC-AUC": roc_auc_score(yte_, p) if yte_.nunique() > 1 else np.nan,
                            "PR-AUC": average_precision_score(yte_, p) if yte_.sum() > 0 else np.nan,
                            "Ambang prob": t_use, "POD": pod, "FAR": far, "CSI": csi})
            if name == "LightGBM classifier": rel_store[(thr, k)] = (yte_.values, p)
        if thr == 100 and k == 1:
            joblib.dump({"model": lgb.LGBMClassifier(**cparams).fit(X, y), "features": list(X.columns), "threshold": best_thr},
                        "../models/warning_hot100_h1.joblib")
EV = pd.DataFrame(ev_rows); EV.to_csv("../results/phase3_warning_eval.csv", index=False)
EV[EV.Ambang == "≥100°F"].round(3)

# %%
EV[EV.Ambang == "≥103°F"].round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for k in (1, 2, 3):
    yv, p = rel_store[(100, k)]
    fr, mp = calibration_curve(yv, p, n_bins=8, strategy="quantile")
    ax[0].plot(mp, fr, "o-", label=f"H+{k}")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set(title="Diagram reliabilitas (hari panas ≥100 °F, LightGBM)", xlabel="Probabilitas prakiraan", ylabel="Frekuensi teramati"); ax[0].legend()
e = EV[(EV.Ambang == "≥100°F")].pivot(index="Lead", columns="Model", values="BSS vs klim")
e.plot(kind="bar", ax=ax[1], rot=0); ax[1].axhline(0, color="k", lw=.7)
ax[1].set(title="Brier Skill Score vs klimatologi (uji 2025)", ylabel="BSS"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("../figures/f3_warning_reliability.png", dpi=120); plt.show()

# %% [markdown]
# ## Kesimpulan Fase 3
# - **Kuantil mentah LightGBM terlalu sempit** (coverage 80% nominal hanya 58–74%). **CQR** memperbaikinya menjadi 77–81% (80%) dan 93–95% (95%) di semua horizon, walau 2025 bergeser dari data latih.
# - **ACI** menjaga coverage 95% tepat 0,95 di semua horizon dan menaikkan coverage bulan terburuk (mis. h=12: 0,87 → 0,93), dengan biaya interval yang lebih lebar. Ini kontribusi metodologis yang jarang dibahas untuk iklim tropis lembap.
# - Skill probabilistik (CRPSS vs klimatologi) tinggi di jam-jam awal (0,58 di h=1) dan **hampir nol di h=72 (0,01)**: riwayat lokal saja tidak cukup untuk 3 hari ke depan.
# - **Peringatan hari panas (≥100 °F)**: logistic regression terbaik (BSS 0,12, ROC-AUC 0,74 untuk H+1; CSI 0,30). Skill-nya **lemah**. Untuk Danger (≥103 °F) hanya ada 6 kejadian di 2025, sehingga angkanya tidak stabil.
# - Implikasi: lompatan berikutnya butuh **prakiraan NWP sebagai fitur** (Open-Meteo Historical Forecast API / ECMWF), bukan model yang lebih rumit. Lihat Fase 5.
