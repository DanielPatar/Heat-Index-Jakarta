# %% [markdown]
# # Fase 2 — Peramalan Multi-Horizon (1–72 jam) dan Deep Learning
# Pertanyaan: seberapa jauh ke depan HI Jakarta bisa diprediksi lebih baik dari baseline naif, dan model mana yang paling baik di tiap horizon?
#
# Model yang dibandingkan (semua dilatih 2023–2024, diuji pada **titik terbit yang sama** di 2025):
# | Kelompok | Model |
# |---|---|
# | Baseline | Persistensi, seasonal naive 24 j, klimatologi bulan×jam |
# | Statistik | SARIMA(2,0,1)(1,1,1)₂₄ |
# | ML — *direct* | LightGBM, satu model per horizon (parameter Optuna Fase 1) |
# | ML — *recursive* | LightGBM 1 jam (fitur HI + waktu), diiterasi 72 kali |
# | Berbasis fisika | LightGBM direct memprediksi **T dan RH**, lalu HI dihitung dengan rumus NWS |
# | Deep learning — *multi-output* | LSTM dan TCN (jendela 168 j → 72 j sekaligus) |

# %%
import sys, warnings, json, time
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb, joblib
import statsmodels.api as sm
import torch, torch.nn as nn
from hi_lib import *
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)

df = load_data("../data/DataHeatIndex_Jakarta_2023-2025.xlsx")
HORIZONS = [1, 3, 6, 12, 24, 48, 72]
HMAX = max(HORIZONS)
params = json.load(open("../models/lgbm_best_params.json"))
# titik terbit uji bersama: semua jam 2025 yang targetnya (t+72) masih di 2025
origins = df.loc["2025-01-01":].index
origins = origins[origins + pd.Timedelta(hours=HMAX) <= df.index.max()]
Y = pd.DataFrame({h: df.hi_f.shift(-h).reindex(origins) for h in HORIZONS})
print("Titik terbit uji:", len(origins), origins.min(), "→", origins.max())
P = {}  # P[model] = DataFrame(origins × horizons)

# %% [markdown]
# ## 1. Baseline

# %%
clim = climatology_table(df.loc[:TRAIN_END])
P["Persistensi"] = pd.DataFrame({h: baseline_persistence(df, h).reindex(origins) for h in HORIZONS})
P["Seasonal naive 24 j"] = pd.DataFrame({h: baseline_seasonal_naive(df, h).reindex(origins) for h in HORIZONS})
P["Klimatologi"] = pd.DataFrame({h: baseline_climatology(df, h, clim).reindex(origins) for h in HORIZONS})

# %% [markdown]
# ## 2. LightGBM direct (HI langsung) dan berbasis fisika (T & RH → HI)

# %%
t0 = time.time()
direct, phys = {}, {}
Fall = make_features(df)
for h in HORIZONS:
    Xh = Fall.join(target_time_features(df.index, h))
    ok = Xh.notna().all(axis=1)
    tr = ok & (df.index <= pd.Timestamp(TRAIN_END) - pd.Timedelta(hours=h))
    Xo = Xh.reindex(origins)
    # HI langsung
    yh = df.hi_f.shift(-h)
    m = lgb.LGBMRegressor(**params, verbose=-1, n_jobs=4).fit(Xh[tr], yh[tr])
    direct[h] = m.predict(Xo)
    joblib.dump(m, f"../models/lgbm_direct_h{h}.joblib")
    # fisika: T dan RH terpisah
    mt = lgb.LGBMRegressor(**params, verbose=-1, n_jobs=4).fit(Xh[tr], df.temp_c.shift(-h)[tr])
    mr = lgb.LGBMRegressor(**params, verbose=-1, n_jobs=4).fit(Xh[tr], df.rh.shift(-h)[tr])
    phys[h] = heat_index_nws(mt.predict(Xo), np.clip(mr.predict(Xo), 0, 100))
    print(f"h={h:>2} selesai ({time.time()-t0:.0f} dtk)")
P["LightGBM direct"] = pd.DataFrame(direct, index=origins)
P["LightGBM fisika (T,RH→HI)"] = pd.DataFrame(phys, index=origins)

# %% [markdown]
# ## 3. LightGBM recursive
# Model 1 jam yang hanya memakai riwayat HI + kalender, sehingga bisa diumpankan prediksinya sendiri. (Variabel cuaca tidak bisa ikut karena nilainya di masa depan tidak diketahui.)

# %%
REC_LAGS = [0, 1, 2, 3, 6, 12, 23, 24, 47, 48]
def rec_features(hist, t_issue):
    """hist: array (n, L) riwayat HI, kolom terakhir = nilai saat t_issue. t_issue: DatetimeIndex (n)."""
    f = {f"lag{l}": hist[:, -1 - l] for l in REC_LAGS}
    for w in (3, 6, 24):
        f[f"rmean{w}"] = hist[:, -w:].mean(1)
    tt = t_issue + pd.Timedelta(hours=1)
    f["tgt_hs"], f["tgt_hc"] = np.sin(2*np.pi*tt.hour/24), np.cos(2*np.pi*tt.hour/24)
    f["doy_s"], f["doy_c"] = np.sin(2*np.pi*tt.dayofyear/365.25), np.cos(2*np.pi*tt.dayofyear/365.25)
    return pd.DataFrame(f)

L = 49
hi = df.hi_f.values
idx_all = np.arange(L - 1, len(df) - 1)
hist_all = np.stack([hi[i - L + 1:i + 1] for i in idx_all])
Xr = rec_features(hist_all, df.index[idx_all]); yr = hi[idx_all + 1]
tr = df.index[idx_all] <= pd.Timestamp(TRAIN_END) - pd.Timedelta(hours=1)
m_rec = lgb.LGBMRegressor(**params, verbose=-1, n_jobs=4).fit(Xr[tr], yr[tr])

pos = df.index.get_indexer(origins)
hist = np.stack([hi[i - L + 1:i + 1] for i in pos]).astype(float)
t_cur = origins
rec = np.zeros((len(origins), HMAX))
for s in range(HMAX):
    p = m_rec.predict(rec_features(hist, t_cur))
    rec[:, s] = p
    hist = np.column_stack([hist[:, 1:], p]); t_cur = t_cur + pd.Timedelta(hours=1)
P["LightGBM recursive"] = pd.DataFrame({h: rec[:, h - 1] for h in HORIZONS}, index=origins)

# %% [markdown]
# ## 4. SARIMA(2,0,1)(1,1,1)₂₄
# Difit pada Jul–Des 2024 (SARIMA per jam pada 2 tahun penuh sangat lambat), lalu parameter dibekukan dan filter Kalman dijalankan ke 2025 untuk prakiraan dinamis dari tiap titik terbit.

# %%
t0 = time.time()
y_s = df.hi_f.asfreq("h")
sar = sm.tsa.SARIMAX(y_s["2024-07-01":TRAIN_END], order=(2, 0, 1), seasonal_order=(1, 1, 1, 24)).fit(disp=False)
full = sar.apply(y_s["2024-07-01":])
base = y_s["2024-07-01":].index
sar_pred = np.zeros((len(origins), len(HORIZONS)))
for i, o in enumerate(origins):
    p0 = base.get_loc(o)
    fc = full.get_prediction(start=p0 + 1, end=p0 + HMAX, dynamic=0).predicted_mean.values
    sar_pred[i] = fc[np.array(HORIZONS) - 1]
P["SARIMA"] = pd.DataFrame(sar_pred, index=origins, columns=HORIZONS)
print(sar.summary().tables[1]); print(f"{time.time()-t0:.0f} dtk")

# %% [markdown]
# ## 5. Deep learning multi-output: LSTM dan TCN
# Input: jendela 168 jam × 13 variabel (HI, T, RH, angin, tekanan, awan, radiasi, titik embun, sin/cos jam & hari, proksi matahari), distandardisasi dengan statistik data latih. Output: 72 nilai sekaligus.
# **Target residual:** jaringan memprediksi *perubahan* HI terhadap nilai saat ini, y(t+k) − y(t). Pada percobaan awal dengan target absolut, RMSE horizon 1 jam LSTM 3,78 °F dan TCN 2,71 °F (lebih buruk dari persistensi); target residual menurunkannya menjadi ~2,1 °F.
# Validasi untuk *early stopping*: Nov–Des 2024 (tetap di dalam periode latih; 2025 tidak disentuh).

# %%
WIN = 168
feat_cols = ["hi_f", "temp_c", "rh", "wind_kmh", "pressure_hpa", "cloud_pct", "sw_rad", "dewpoint_c"]
F = df[feat_cols].copy()
F = F.join(add_time_features(df)[["hour_sin", "hour_cos", "doy_sin", "doy_cos", "solar_proxy"]])
mu, sd = F.loc[:TRAIN_END].mean(), F.loc[:TRAIN_END].std()
Fz = ((F - mu) / sd).values.astype(np.float32)
hz = Fz[:, 0]
hi_mu, hi_sd = mu["hi_f"], sd["hi_f"]

def windows(end_positions):
    Xw = np.stack([Fz[p - WIN + 1:p + 1] for p in end_positions])
    Yw = np.stack([hz[p + 1:p + 1 + HMAX] - hz[p] for p in end_positions])  # residual
    return torch.tensor(Xw), torch.tensor(Yw)

all_pos = np.arange(WIN - 1, len(df) - HMAX)
t_pos = df.index[all_pos]
tr_pos = all_pos[t_pos + pd.Timedelta(hours=HMAX) < pd.Timestamp("2024-11-01")]
va_pos = all_pos[(t_pos >= pd.Timestamp("2024-11-01") + pd.Timedelta(hours=WIN)) & (t_pos + pd.Timedelta(hours=HMAX) <= pd.Timestamp(TRAIN_END))]
Xtr_t, Ytr_t = windows(tr_pos); Xva_t, Yva_t = windows(va_pos); Xte_t, _ = windows(pos)
print(Xtr_t.shape, Xva_t.shape, Xte_t.shape)

class LSTMNet(nn.Module):
    def __init__(self, n_in, hidden=64, out=HMAX):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.ReLU(), nn.Linear(128, out))
    def forward(self, x):
        o, _ = self.lstm(x); return self.head(o[:, -1])

class TCNBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.pad = 2 * d
        self.c1 = nn.Conv1d(c, c, 3, dilation=d); self.c2 = nn.Conv1d(c, c, 3, dilation=d)
        self.act = nn.ReLU(); self.drop = nn.Dropout(0.1)
    def forward(self, x):
        y = self.act(self.c1(nn.functional.pad(x, (self.pad, 0))))
        y = self.drop(self.act(self.c2(nn.functional.pad(y, (self.pad, 0)))))
        return x + y

class TCNNet(nn.Module):
    def __init__(self, n_in, c=48, out=HMAX):
        super().__init__()
        self.inp = nn.Conv1d(n_in, c, 1)
        self.blocks = nn.Sequential(*[TCNBlock(c, d) for d in (1, 2, 4, 8, 16, 32)])  # medan reseptif > 168
        self.head = nn.Sequential(nn.Linear(c, 128), nn.ReLU(), nn.Linear(128, out))
    def forward(self, x):
        z = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(z[:, :, -1])

def train(net, epochs=30, bs=256, lr=1e-3, patience=6):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = nn.functional.mse_loss(net(Xtr_t[b]), Ytr_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(net(Xva_t), Yva_t).item()
        sched.step(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0; best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state)
    print(f"{net.__class__.__name__}: {ep+1} epoch, val RMSE {np.sqrt(best)*hi_sd:.3f} °F (rata-rata 72 horizon)")
    return net

def predict(net):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), 1024):
            out.append(net(Xte_t[i:i + 1024]).numpy())
    return (np.concatenate(out) + hz[pos][:, None]) * hi_sd + hi_mu

for name, cls in [("LSTM", LSTMNet), ("TCN", TCNNet)]:
    t0 = time.time(); torch.manual_seed(0)
    net = train(cls(Fz.shape[1]))
    full_pred = predict(net)
    P[name] = pd.DataFrame({h: full_pred[:, h - 1] for h in HORIZONS}, index=origins)
    torch.save(net.state_dict(), f"../models/{name.lower()}_72h.pt")
    print(f"  {time.time()-t0:.0f} dtk")

# %% [markdown]
# ## 6. Hasil: galat vs horizon (figur inti paper)

# %%
rows = []
for name, Pm in P.items():
    for h in HORIZONS:
        rows.append({"Model": name, "h": h, **metrics(Y[h], Pm[h])})
R = pd.DataFrame(rows)
R.to_csv("../results/phase2_metrics_by_horizon.csv", index=False)
rmse = R.pivot(index="Model", columns="h", values="RMSE")
ref = rmse.loc[["Persistensi", "Seasonal naive 24 j", "Klimatologi"]].min()
skill = 1 - rmse / ref
print("RMSE (°F) per horizon (jam):"); display(rmse.sort_values(24).round(2))
print("Skill score terhadap baseline terbaik di tiap horizon:"); display(skill.sort_values(24, ascending=False).round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
style = {"Persistensi": "k--", "Seasonal naive 24 j": "k:", "Klimatologi": "k-."}
for name in rmse.index:
    ax[0].plot(HORIZONS, rmse.loc[name], style.get(name, "-o"), label=name, ms=4)
ax[0].set(xscale="log", xticks=HORIZONS, xticklabels=HORIZONS, xlabel="Horizon (jam)", ylabel="RMSE (°F)", title="RMSE vs horizon — uji 2025")
ax[0].legend(fontsize=8)
for name in skill.index:
    if name in style: continue
    ax[1].plot(HORIZONS, skill.loc[name], "-o", label=name, ms=4)
ax[1].axhline(0, color="k", lw=.7)
ax[1].set(xscale="log", xticks=HORIZONS, xticklabels=HORIZONS, xlabel="Horizon (jam)", ylabel="Skill score", title="Skill vs baseline naif terbaik")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("../figures/f2_error_vs_horizon.png", dpi=130); plt.show()

# %% [markdown]
# ### Uji Diebold-Mariano: model terbaik vs pesaing terdekat di tiap horizon

# %%
dm_rows = []
for h in HORIZONS:
    order = rmse[h].sort_values().index
    a, b = order[0], order[1]
    dm, p = diebold_mariano(Y[h], P[a][h], P[b][h], h=h)
    dm_rows.append({"h": h, "Terbaik": a, "Runner-up": b, "RMSE terbaik": rmse.loc[a, h], "RMSE runner-up": rmse.loc[b, h], "DM": dm, "p-value": p})
dm2 = pd.DataFrame(dm_rows); dm2.to_csv("../results/phase2_dm_best_vs_runnerup.csv", index=False); dm2

# %%
# simpan prediksi untuk fase berikutnya
allp = pd.concat({k: v for k, v in P.items()}, axis=1)
allp.columns = [f"{m}|{h}" for m, h in allp.columns]
allp.to_parquet("../results/phase2_predictions.parquet")
Y.rename(columns=str).to_parquet("../results/phase2_truth.parquet")

# %% [markdown]
# ## Kesimpulan Fase 2
# - **LightGBM direct** terbaik di h=1–48 (RMSE 1,86 → 3,62 °F); **SARIMA** sangat dekat dan unggul tipis di h=72. Uji DM: selain h=1, selisih model teratas **tidak signifikan** (p > 0,2). Baseline statistik yang kuat wajib ada di paper.
# - **Deep learning (LSTM/TCN)** tidak mengalahkan boosting pada data satu titik ini; dengan target residual mereka setara di h=24–72, tetapi tertinggal di h=3–12. Ini hasil negatif yang tetap layak dilaporkan.
# - **Pendekatan fisika (prediksi T & RH → HI)** sedikit lebih buruk dari prediksi HI langsung di semua horizon (1,90 vs 1,86 °F di h=1).
# - **Direct > recursive**, dengan selisih makin besar pada horizon panjang (3,74 vs 4,10 °F di h=72) akibat akumulasi galat.
# - Skill terhadap baseline terbaik turun dari 0,37 (h=1) menjadi 0,02–0,04 (h=72): **di atas ~1 hari, riwayat lokal hampir tidak memberi informasi di luar klimatologi.** Peningkatan berikutnya harus datang dari input prakiraan cuaca numerik (NWP).
