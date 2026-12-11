"""Fase 6 — Dashboard Streamlit.

    streamlit run app/dashboard.py
Mode "Live" menarik data Open-Meteo terbaru; mode "Uji mundur" memakai data historis lokal sehingga bisa
didemokan tanpa internet.
"""
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hi_lib import load_data, load_nwp  # noqa: E402
from forecast_service import fetch_open_meteo, fetch_open_meteo_nwp, forecast  # noqa: E402

st.set_page_config(page_title="Heat Index Jakarta", layout="wide")
st.title("Prakiraan Heat Index Jakarta (72 jam)")
_b = ROOT / "models" / "hi_bundle_nwp.joblib"
bundle = joblib.load(_b if _b.exists() else ROOT / "models" / "hi_bundle.joblib")
nwp = None

mode = st.sidebar.radio("Sumber data", ["Uji mundur (data lokal)", "Live (Open-Meteo)"])
if mode.startswith("Live"):
    hist = fetch_open_meteo(past_days=14); issue = None
    if bundle.get("uses_nwp"):
        nwp = fetch_open_meteo_nwp()
else:
    hist = load_data(str(ROOT / "data" / "DataHeatIndex_Jakarta_2023-2025.xlsx"))
    if bundle.get("uses_nwp"):
        nwp = load_nwp(str(ROOT / "data" / "nwp_ecmwf_ifs025.csv"))
    d = st.sidebar.date_input("Tanggal terbit", pd.Timestamp("2025-10-15").date(),
                              min_value=pd.Timestamp("2024-04-01" if bundle.get("uses_nwp") else "2023-01-10").date(),
                              max_value=pd.Timestamp("2025-12-28").date())
    hr = st.sidebar.slider("Jam terbit (WIB)", 0, 23, 7)
    issue = pd.Timestamp(d) + pd.Timedelta(hours=hr)

fc = forecast(hist, bundle, issue, nwp=nwp)
st.sidebar.caption(f"Model: {fc['model']}")
H = pd.DataFrame(fc["hourly"]); H["time"] = pd.to_datetime(H["time"])
CAT_COLOR = {"Normal": "#9e9e9e", "Caution": "#f2c037", "Extreme Caution": "#f08a24", "Danger": "#d7301f", "Extreme Danger": "#7f0000"}

c1, c2, c3 = st.columns(3)
c1.metric("HI maks 24 jam ke depan", f"{fc['max_hi_next24_f']:.1f} °F", f"{(fc['max_hi_next24_f']-32)*5/9:.1f} °C", delta_color="off")
p = fc["prob_hot_day_tomorrow"]
c2.metric(f"P(hari panas, HI maks ≥ {fc['hot_day_threshold_f']:.0f} °F) {fc['warning_target_date']}", "–" if p is None else f"{p:.0%}")
worst = H.loc[H.hi_f.idxmax()]
c3.metric("Kategori NWS tertinggi (72 j)", worst["category"], worst["time"].strftime("%d %b %H:%M"), delta_color="off")

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.fill_between(H.time, H.lo80_f, H.hi80_f, alpha=.25, label="Interval 80%")
ax.plot(H.time, H.hi_f, lw=2, label="Prakiraan HI (median)")
if issue is not None:
    act = hist.hi_f.reindex(H.time)
    ax.plot(H.time, act.values, "k--", lw=1, label="Aktual")
for thr, name in [(80, "Caution"), (90, "Extreme Caution"), (103, "Danger")]:
    ax.axhline(thr, color=CAT_COLOR[name], lw=.8, ls=":"); ax.text(H.time.iloc[0], thr + .3, name, color=CAT_COLOR[name], fontsize=8)
ax.set_ylabel("Heat Index (°F)"); ax.legend(loc="upper right")
st.pyplot(fig)
st.caption("Sumber data: Open-Meteo (satu titik grid). Model: LightGBM direct per horizon + Conformalized Quantile Regression. "
           "Kategori: NWS (Caution ≥80, Extreme Caution ≥90, Danger ≥103 °F).")
st.dataframe(H.set_index("time"), width="stretch")

# ---- Peta risiko antarwilayah (Fase 5, dari data grid 2023–2025) ----
summ_path = ROOT / "results" / "phase5_spatial_summary.csv"
if summ_path.exists():
    st.subheader("Peta risiko panas antarwilayah (2023–2025)")
    S = pd.read_csv(summ_path)
    metric = st.radio("Ukuran", ["jam_danger", "jam_EC_plus", "hi_p95", "hi_mean"], horizontal=True,
                      format_func={"jam_danger": "Jam Danger (≥103 °F)", "jam_EC_plus": "Jam ≥90 °F",
                                   "hi_p95": "HI persentil-95", "hi_mean": "HI rata-rata"}.get)
    fig2, ax2 = plt.subplots(figsize=(7, 5.5))
    sc = ax2.scatter(S.lon, S.lat, c=S[metric], s=900, marker="s", cmap="YlOrRd", edgecolor="k", lw=.3)
    for _, r in S.iterrows():
        if not r.point_id.startswith("g"):
            ax2.annotate(r.point_id, (r.lon, r.lat), fontsize=8, ha="center", va="center", weight="bold")
    plt.colorbar(sc, ax=ax2); ax2.set_xlabel("Bujur"); ax2.set_ylabel("Lintang"); ax2.set_aspect("equal")
    st.pyplot(fig2)
    st.caption("Grid ~8 km dari Open-Meteo; resolusi sumber ~9–11 km, sehingga beberapa titik berdekatan bernilai sama.")
