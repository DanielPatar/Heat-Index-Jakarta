"""
forecast_service.py — inti layanan prakiraan Heat Index (Fase 6).

- train_bundle(): latih paket model produksi (median + kuantil 10/90 + offset CQR per horizon, dan
  model peringatan hari panas H+1) dari data historis, simpan ke satu file joblib.
- fetch_open_meteo(): tarik data per jam terbaru (past_days) dari Open-Meteo Forecast API.
- forecast(): dari riwayat >= 7 hari, hasilkan prakiraan HI 1–72 jam + interval 80% + kategori NWS
  + probabilitas hari panas besok.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from hi_lib import (RAW_COLS, TRAIN_END, add_time_features, dew_point, f_to_c, heat_index_nws,
                    heat_index_rothfusz, humidex, make_features, nws_category, nwp_features, NWP_VARS,
                    target_time_features)

PROD_HORIZONS = list(range(1, 25)) + list(range(27, 73, 3))  # 40 horizon; antar-horizon diinterpolasi
PARAMS = dict(n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=0.4, verbose=-1, n_jobs=4)
OPEN_METEO_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure",
                   "cloud_cover", "shortwave_radiation"]
JAKARTA = (-6.2214, 106.7809)
HOT_THR = 100.0


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hi_f"] = heat_index_nws(df["temp_c"], df["rh"])
    df["hi_c"] = f_to_c(df["hi_f"])
    df["hi_roth_f"] = heat_index_rothfusz(df["temp_c"], df["rh"])
    df["dewpoint_c"] = dew_point(df["temp_c"], df["rh"])
    df["humidex"] = humidex(df["temp_c"], df["dewpoint_c"])
    return df


def _nwp_daily(nwp: pd.DataFrame, K: int) -> pd.DataFrame:
    T, Rh = nwp[f"temperature_2m_previous_day{K}_nwp"], nwp[f"relative_humidity_2m_previous_day{K}_nwp"]
    hi_n = pd.Series(heat_index_nws(T.values, np.clip(Rh.values, 0, 100)), index=nwp.index)
    return pd.DataFrame({"nwp_HImax": hi_n.resample("D").max(), "nwp_HImean": hi_n.resample("D").mean(),
                         "nwp_Tmax": T.resample("D").max(), "nwp_RHmin": Rh.resample("D").min(),
                         "nwp_PRsum": nwp[f"precipitation_previous_day{K}_nwp"].resample("D").sum(min_count=20),
                         "nwp_CCmean": nwp[f"cloud_cover_previous_day{K}_nwp"].resample("D").mean()})


def _warning_features(df: pd.DataFrame, issue_times: pd.DatetimeIndex, clim: pd.Series, nwp: pd.DataFrame | None = None) -> pd.DataFrame:
    F = make_features(df).reindex(issue_times)
    dmax = df.hi_f.resample("D").max()
    prev = dmax.shift(1)
    day = issue_times.normalize()
    F["dmax_yday"] = prev.reindex(day).values
    F["dmax_mean7"] = prev.rolling(7).mean().reindex(day).values
    F["hot_days7"] = (prev >= HOT_THR).rolling(7).sum().reindex(day).values
    tday = day + pd.Timedelta(days=1)
    F["tgt_doy_sin"] = np.sin(2 * np.pi * tday.dayofyear / 365.25)
    F["tgt_doy_cos"] = np.cos(2 * np.pi * tday.dayofyear / 365.25)
    F["clim_freq"] = clim.reindex(tday.month).values
    if nwp is not None:  # hari target D+1, terbit 07.00 hari D -> previous_day2 (lihat notebook 06)
        nd = _nwp_daily(nwp, 2).reindex(tday)
        for c in nd.columns:
            F[c] = nd[c].values
    return F


def _X(F, df, h, nwp):
    X = F.join(target_time_features(df.index, h))
    if nwp is not None:
        X = X.join(nwp_features(nwp, h, df.index))
    return X


def train_bundle(df: pd.DataFrame, out_path: str, cal_months: int = 4, train_end: str | None = None,
                 nwp: pd.DataFrame | None = None) -> dict:
    """Latih semua model produksi. Kuantil difit sebelum periode kalibrasi, CQR dihitung di periode kalibrasi,
    lalu model median difit ulang di seluruh data."""
    t0 = time.time()
    end = pd.Timestamp(train_end) if train_end else df.index.max()
    df = df.loc[:end]
    if nwp is not None:
        nwp = nwp.reindex(df.index)
        first = nwp[[f"{v}_previous_day3_nwp" for v in NWP_VARS.values()]].dropna().index.min()
        df = df.loc[first - pd.Timedelta(days=3):]  # cukup riwayat untuk lag 48 j
        nwp = nwp.reindex(df.index)
        print(f"Mode NWP: data latih mulai {first}")
    cal_start = end - pd.DateOffset(months=cal_months)
    F = make_features(df)
    models = {}
    for h in PROD_HORIZONS:
        X = _X(F, df, h, nwp); y = df.hi_f.shift(-h)
        ok = X.notna().all(axis=1) & y.notna()
        fit = ok & (df.index < cal_start - pd.Timedelta(hours=h)); cal = ok & (df.index >= cal_start)
        q = {}
        for a in (0.1, 0.9):
            q[a] = lgb.LGBMRegressor(objective="quantile", alpha=a, **PARAMS).fit(X[fit], y[fit])
        s = np.maximum(q[0.1].predict(X[cal]) - y[cal], y[cal] - q[0.9].predict(X[cal]))
        n = len(s); qhat = float(np.quantile(s, min(1, np.ceil((n + 1) * 0.8) / n)))
        med = lgb.LGBMRegressor(**PARAMS).fit(X[ok], y[ok])
        models[h] = {"median": med, "q10": q[0.1], "q90": q[0.9], "cqr80": qhat}
    # model peringatan hari panas H+1 (terbit 07.00 WIB)
    dmax = df.hi_f.resample("D").max()
    clim = (dmax >= HOT_THR).groupby(dmax.index.month).mean()
    issue = df.index[df.index.hour == 7]
    W = _warning_features(df, issue, clim, nwp)
    yw = pd.Series((dmax.reindex(issue.normalize() + pd.Timedelta(days=1)).values >= HOT_THR).astype(float), index=issue)
    has = dmax.reindex(issue.normalize() + pd.Timedelta(days=1)).notna().values
    okw = W.notna().all(axis=1).values & has
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if nwp is not None:  # notebook 06: logistic regression + NWP terbaik (BSS 0,35)
        wcols = ["nwp_HImax", "nwp_HImean", "nwp_Tmax", "nwp_RHmin", "nwp_PRsum", "nwp_CCmean",
                 "hi_f_lag0", "dmax_yday", "dmax_mean7", "clim_freq"]
        W = W[wcols]; okw = W.notna().all(axis=1).values & has
        wmodel = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    else:
        wmodel = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.6, verbose=-1, n_jobs=4)
    wmodel.fit(W[okw], yw[okw])
    bundle = {"models": models, "warning": {"model": wmodel, "features": list(W.columns), "clim": clim},
              "feature_columns": list(F.columns), "uses_nwp": nwp is not None, "trained_until": str(end), "created": pd.Timestamp.now().isoformat()}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)
    print(f"Bundle disimpan ke {out_path} ({time.time()-t0:.0f} dtk)")
    return bundle


def fetch_open_meteo(lat=JAKARTA[0], lon=JAKARTA[1], past_days=10) -> pd.DataFrame:
    """Data per jam beberapa hari terakhir sampai jam sekarang, zona Asia/Jakarta."""
    import requests
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "hourly": ",".join(OPEN_METEO_VARS),
        "past_days": past_days, "forecast_days": 1, "timezone": "Asia/Jakarta"})
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").rename(columns={
        "temperature_2m": "temp_c", "relative_humidity_2m": "rh", "wind_speed_10m": "wind_kmh",
        "surface_pressure": "pressure_hpa", "cloud_cover": "cloud_pct", "shortwave_radiation": "sw_rad"})
    now = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None).floor("h")
    return enrich(df.loc[:now].dropna())


def fetch_open_meteo_nwp(lat=JAKARTA[0], lon=JAKARTA[1], past_days=10, forecast_days=4, model="ecmwf_ifs025") -> pd.DataFrame:
    """Prakiraan NWP dengan kolom previous_day1..3 (sama dengan data latih, lihat scripts/fetch_historical_forecast.py)."""
    import requests
    hourly = [f"{v}_previous_day{d}" for v in NWP_VARS.values() for d in (1, 2, 3)]
    r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=60, params={
        "latitude": lat, "longitude": lon, "hourly": ",".join(hourly), "models": model,
        "past_days": past_days, "forecast_days": forecast_days, "timezone": "Asia/Jakarta"})
    r.raise_for_status()
    n = pd.DataFrame(r.json()["hourly"])
    n["time"] = pd.to_datetime(n["time"]); n = n.set_index("time")
    n.columns = [c + "_nwp" for c in n.columns]
    return n


def forecast(history: pd.DataFrame, bundle: dict, issue_time: pd.Timestamp | None = None,
             nwp: pd.DataFrame | None = None) -> dict:
    """history: DataFrame per jam (kolom temp_c, rh, wind_kmh, pressure_hpa, cloud_pct, sw_rad), minimal 7 hari."""
    if "hi_f" not in history:
        history = enrich(history)
    history = history.asfreq("h").interpolate(limit=3)
    t = pd.Timestamp(issue_time) if issue_time is not None else history.index.max()
    hist = history.loc[:t]
    if bundle.get("uses_nwp") and nwp is None:
        raise ValueError("Bundle ini memakai fitur NWP: berikan data nwp (fetch_open_meteo_nwp).")
    if len(hist) < 24 * 7:
        raise ValueError("Butuh minimal 7 hari data per jam sebelum waktu terbit.")
    F = make_features(hist).loc[[t]]
    if F.isna().any(axis=None):
        raise ValueError("Fitur tidak lengkap (cek data hilang dalam 48 jam terakhir).")
    rows = []
    for h, m in bundle["models"].items():
        X = F.join(target_time_features(F.index, h))
        if bundle.get("uses_nwp"):
            X = X.join(nwp_features(nwp, h, F.index))
        X = X[m["median"].feature_name_]
        if X.isna().any(axis=None):  # NWP untuk horizon ini belum tersedia
            continue
        med = float(m["median"].predict(X)[0])
        lo = float(m["q10"].predict(X)[0]) - m["cqr80"]
        hi_ = float(m["q90"].predict(X)[0]) + m["cqr80"]
        rows.append({"h": h, "median": med, "lo80": min(lo, med), "hi80": max(hi_, med)})
    fc = pd.DataFrame(rows).set_index("h").reindex(range(1, 73)).interpolate()
    fc.index = [t + pd.Timedelta(hours=int(h)) for h in fc.index]
    fc["median_c"] = f_to_c(fc["median"])
    fc["category"] = nws_category(fc["median"]).astype(str)
    # model peringatan dilatih untuk terbitan 07.00 WIB: pakai terbitan 07.00 terakhir <= t
    w = bundle["warning"]
    t7 = t.normalize() + pd.Timedelta(hours=7)
    if t7 > t:
        t7 -= pd.Timedelta(days=1)
    W = _warning_features(hist, pd.DatetimeIndex([t7]), w["clim"], nwp if bundle.get("uses_nwp") else None)[w["features"]]
    p_hot = float(w["model"].predict_proba(W)[0, 1]) if not W.isna().any(axis=None) else None
    return {
        "issued_at": t.isoformat(),
        "warning_issued_at": t7.isoformat(),
        "warning_target_date": (t7.normalize() + pd.Timedelta(days=1)).date().isoformat(),
        "location_note": "satu titik grid Open-Meteo",
        "model": "LightGBM + NWP ECMWF IFS" if bundle.get("uses_nwp") else "LightGBM (riwayat lokal)",
        "hot_day_threshold_f": HOT_THR,
        "prob_hot_day_tomorrow": p_hot,
        "max_hi_next24_f": float(fc["median"].iloc[:24].max()),
        "hourly": [{"time": i.isoformat(), "hi_f": round(r["median"], 2), "hi_c": round(r["median_c"], 2),
                    "lo80_f": round(r["lo80"], 2), "hi80_f": round(r["hi80"], 2), "category": r["category"]}
                   for i, r in fc.iterrows()],
    }
