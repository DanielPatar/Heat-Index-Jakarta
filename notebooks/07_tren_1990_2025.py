# %% [markdown]
# # Analisis Tren Heat Index Jakarta 1990–2025
# Data: Open-Meteo Historical API, model **ERA5** (satu sumber yang konsisten sepanjang 36 tahun, ~25 km), titik yang sama dengan proyek utama.
#
# **Catatan penting:** ERA5 berbeda dari data "best match" yang dipakai di Fase 0–4 (pada 2023–2025 HI ERA5 rata-rata 1,7 °F lebih tinggi; RMSE 3,7 °F antar keduanya). Karena itu:
# - Analisis tren memakai ERA5 saja (jangan dicampur dengan data best match).
# - Selain ambang NWS absolut (≥100 °F, ≥103 °F), dipakai juga **ambang relatif**: hari dengan HI maks > persentil-90 periode acuan 1991–2020. Ambang relatif tidak terpengaruh bias sistematis.
# - Uji tren: **Mann-Kendall** dan kemiringan **Theil-Sen** (robust terhadap pencilan), praktik standar untuk tren iklim.

# %%
import sys, warnings
sys.path.insert(0, "../src")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import kendalltau, theilslopes
from hi_lib import *

d = load_data("../data/jakarta_1990_2025.csv")
print(d.shape, d.index.min(), "→", d.index.max())
dmax = d.hi_f.resample("D").max()
tmax = d.temp_c.resample("D").max()
base = dmax.loc["1991":"2020"]
p90 = base.groupby(base.index.month).quantile(0.9)  # persentil 90 per bulan (menghilangkan efek musim)
hot_rel = dmax > p90.reindex(dmax.index.month).values

# %%
Y = pd.DataFrame({
    "HI rata-rata (°F)": d.hi_f.resample("YE").mean().values,
    "HI maks harian rata-rata (°F)": dmax.resample("YE").mean().values,
    "T rata-rata (°C)": d.temp_c.resample("YE").mean().values,
    "RH rata-rata (%)": d.rh.resample("YE").mean().values,
    "Hari HI maks ≥100°F": (dmax >= 100).resample("YE").sum().values,
    "Hari HI maks ≥103°F (Danger)": (dmax >= 103).resample("YE").sum().values,
    "Hari > P90 1991–2020": pd.Series(hot_rel, index=dmax.index).resample("YE").sum().values,
    "Jam HI ≥90°F (Extreme Caution+)": (d.hi_f >= 90).resample("YE").sum().values,
}, index=range(1990, 2026))
Y.to_csv("../results/phase7_yearly.csv"); Y.round(2).tail(8)

# %%
rows = []
for c in Y.columns:
    tau, p = kendalltau(Y.index, Y[c])
    slope, icpt, lo, hi = theilslopes(Y[c], Y.index)
    first, last = Y[c].loc[1991:2000].mean(), Y[c].loc[2016:2025].mean()
    rows.append({"Variabel": c, "Theil-Sen per dekade": slope * 10, "CI95 bawah": lo * 10, "CI95 atas": hi * 10,
                 "Kendall tau": tau, "p-value": p, "Rata-rata 1991–2000": first, "Rata-rata 2016–2025": last})
TR = pd.DataFrame(rows).set_index("Variabel"); TR.to_csv("../results/phase7_trends.csv"); TR.round(3)

# %%
fig, ax = plt.subplots(2, 2, figsize=(15, 8))
for a, c in zip(ax.flat, ["HI maks harian rata-rata (°F)", "T rata-rata (°C)", "Hari > P90 1991–2020", "Hari HI maks ≥100°F"]):
    a.bar(Y.index, Y[c], color="tab:orange" if "Hari" in c else "tab:red", alpha=.6) if "Hari" in c else a.plot(Y.index, Y[c], "o-", color="tab:red")
    s, i, *_ = theilslopes(Y[c], Y.index)
    a.plot(Y.index, i + s * Y.index, "k--", lw=1.2, label=f"Theil-Sen: {s*10:+.2f}/dekade (p={TR.loc[c,'p-value']:.3f})")
    a.set_title(c); a.legend(fontsize=8)
plt.suptitle("Tren panas Jakarta 1990–2025 (ERA5, satu titik grid)"); plt.tight_layout()
plt.savefig("../figures/f7_trend_1990_2025.png", dpi=130); plt.show()

# %% [markdown]
# ### Musim: bulan apa yang paling memanas?

# %%
mon = dmax.groupby([dmax.index.year, dmax.index.month]).mean().unstack()
mt = []
for m in range(1, 13):
    s, i, lo, hi = theilslopes(mon[m], mon.index); tau, p = kendalltau(mon.index, mon[m])
    mt.append({"Bulan": m, "Tren HI maks (°F/dekade)": s * 10, "p-value": p})
MT = pd.DataFrame(mt).set_index("Bulan"); MT.to_csv("../results/phase7_monthly_trend.csv")
ax = MT["Tren HI maks (°F/dekade)"].plot(kind="bar", figsize=(10, 4), color=["tab:red" if p < 0.05 else "tab:gray" for p in MT["p-value"]], rot=0)
ax.set(title="Tren HI maks harian per bulan, 1990–2025 (merah = signifikan p<0,05)", ylabel="°F per dekade")
plt.tight_layout(); plt.savefig("../figures/f7_trend_by_month.png", dpi=120); plt.show(); MT.round(3)

# %% [markdown]
# ### Peran El Niño
# Tahun-tahun puncak (1997–98, 2015–16, 2019, 2023–24) bertepatan dengan El Niño/IOD positif. Untuk paper, tambahkan indeks ONI (NOAA CPC) sebagai kovariat agar tren jangka panjang terpisah dari variabilitas ENSO.
