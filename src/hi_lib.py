"""
hi_lib.py — utilitas bersama untuk proyek Prediksi Heat Index Jakarta (versi lanjutan).

Isi:
- load_data()            : baca Excel/CSV Open-Meteo -> DataFrame berindeks waktu (WIB, GMT+7)
- heat_index_nws()       : Heat Index algoritma NWS lengkap (Steadman + Rothfusz + 2 koreksi), °F
- heat_index_rothfusz()  : rumus Rothfusz saja (seperti UTS), untuk pembanding
- humidex(), dew_point() : indeks/variabel turunan
- nws_category()         : kategori risiko NWS (Normal, Caution, Extreme Caution, Danger, Extreme Danger)
- make_features()        : fitur lag/rolling/siklus waktu yang BEBAS KEBOCORAN (hanya memakai data <= t)
- make_target()          : target HI(t+h)
- metrics(), skill_score(), diebold_mariano()
- time_split()           : pembagian kronologis tetap (train 2023-2024, test 2025)
- rolling_origin_splits(): expanding-window CV dengan jeda (gap)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
RAW_COLS = {
    "temperature_2m (°C)": "temp_c",
    "relative_humidity_2m (%)": "rh",
    "wind_speed_10m (km/h)": "wind_kmh",
    "surface_pressure (hPa)": "pressure_hpa",
    "cloud_cover (%)": "cloud_pct",
    "shortwave_radiation (W/m²)": "sw_rad",
}

TRAIN_END = "2024-12-31 23:00"   # data latih + validasi: 2023-2024
TEST_START = "2025-01-01 00:00"  # data uji hold-out: seluruh 2025


def load_data(path: str) -> pd.DataFrame:
    """Baca file Open-Meteo (xlsx atau csv ';' seperti UTS). Header metadata 3 baris dilewati."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, skiprows=3)
    else:
        enc = "utf-8"
        try:
            with open(path, encoding=enc) as fh:
                first = fh.readline(); fh.read(1 << 16)
        except UnicodeDecodeError:  # CSV lama (mis. ekspor Excel UTS) biasanya latin-1
            enc = "latin-1"
            with open(path, encoding=enc) as fh:
                first = fh.readline()
        if first.startswith("time"):  # CSV polos (mis. hasil scripts/fetch_openmeteo_history.py)
            df = pd.read_csv(path, sep="," if "," in first else ";", encoding=enc)
        else:  # CSV unduhan Open-Meteo / UTS (3–4 baris metadata)
            sep = ";" if ";" in first else ","
            df = pd.read_csv(path, sep=sep, skiprows=3, encoding=enc)
            if "time" not in df.columns:
                df = pd.read_csv(path, sep=sep, skiprows=4, encoding=enc)
    df = df.rename(columns=RAW_COLS)
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index()
    df = df[[c for c in RAW_COLS.values() if c in df.columns]].astype(float)
    # pastikan grid per jam lengkap
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    if len(full) != len(df):
        df = df.reindex(full).interpolate(limit=3)
    df.index.name = "time"
    df["hi_f"] = heat_index_nws(df["temp_c"], df["rh"])
    df["hi_c"] = f_to_c(df["hi_f"])
    df["hi_roth_f"] = heat_index_rothfusz(df["temp_c"], df["rh"])
    df["dewpoint_c"] = dew_point(df["temp_c"], df["rh"])
    df["humidex"] = humidex(df["temp_c"], df["dewpoint_c"])
    return df


# ---------------------------------------------------------------------------
# Indeks panas
# ---------------------------------------------------------------------------
def c_to_f(c):
    return c * 9.0 / 5.0 + 32.0


def f_to_c(f):
    return (f - 32.0) * 5.0 / 9.0


def heat_index_rothfusz(temp_c, rh):
    """Regresi Rothfusz murni (rumus yang dipakai di UTS), °F."""
    T = c_to_f(np.asarray(temp_c, dtype=float))
    R = np.asarray(rh, dtype=float)
    return (-42.379 + 2.04901523 * T + 10.14333127 * R - 0.22475541 * T * R
            - 0.00683783 * T**2 - 0.05481717 * R**2 + 0.00122874 * T**2 * R
            + 0.00085282 * T * R**2 - 0.00000199 * T**2 * R**2)


def heat_index_nws(temp_c, rh):
    """Algoritma NWS/WPC lengkap (https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml), °F.

    1. Hitung rumus sederhana Steadman: HI = 0.5*(T + 61 + (T-68)*1.2 + RH*0.094).
    2. Bila rata-rata (HI_sederhana + T)/2 >= 80 °F, pakai regresi Rothfusz.
    3. Koreksi: RH < 13% & 80<=T<=112 -> kurangi; RH > 85% & 80<=T<=87 -> tambah.
    """
    idx = getattr(temp_c, "index", None)
    T = c_to_f(np.asarray(temp_c, dtype=float))
    R = np.asarray(rh, dtype=float)
    simple = 0.5 * (T + 61.0 + (T - 68.0) * 1.2 + R * 0.094)
    use_full = (simple + T) / 2.0 >= 80.0
    full = heat_index_rothfusz(temp_c, rh)
    adj_low = np.where((R < 13) & (T >= 80) & (T <= 112),
                       ((13 - R) / 4) * np.sqrt(np.clip((17 - np.abs(T - 95.0)) / 17, 0, None)), 0.0)
    adj_high = np.where((R > 85) & (T >= 80) & (T <= 87), ((R - 85) / 10) * ((87 - T) / 5), 0.0)
    full = full - adj_low + adj_high
    hi = np.where(use_full, full, simple)
    return pd.Series(hi, index=idx) if idx is not None else hi


def dew_point(temp_c, rh):
    """Titik embun (Magnus), °C."""
    a, b = 17.625, 243.04
    g = np.log(np.clip(rh, 1, 100) / 100.0) + a * temp_c / (b + temp_c)
    return b * g / (a - g)


def humidex(temp_c, dewpoint_c):
    """Humidex (Masterton & Richardson 1979)."""
    e = 6.11 * np.exp(5417.7530 * (1 / 273.16 - 1 / (273.15 + dewpoint_c)))
    return temp_c + 0.5555 * (e - 10.0)


NWS_BINS = [-np.inf, 80, 90, 103, 124, np.inf]
NWS_LABELS = ["Normal", "Caution", "Extreme Caution", "Danger", "Extreme Danger"]


def nws_category(hi_f):
    return pd.cut(hi_f, bins=NWS_BINS, labels=NWS_LABELS, right=False)


# ---------------------------------------------------------------------------
# Fitur & target (bebas kebocoran: semua fitur hanya memakai nilai <= t)
# ---------------------------------------------------------------------------
BASE_VARS = ["temp_c", "rh", "wind_kmh", "pressure_hpa", "cloud_pct", "sw_rad", "dewpoint_c"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    h = df.index.hour
    doy = df.index.dayofyear
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    m = df.index.month
    # Monsun Jakarta: DJF basah (barat), JJA kering (timur), MAM/SON peralihan
    out["season_wet"] = np.isin(m, [12, 1, 2]).astype(int)
    out["season_dry"] = np.isin(m, [6, 7, 8]).astype(int)
    out["season_trans"] = np.isin(m, [3, 4, 5, 9, 10, 11]).astype(int)
    # posisi matahari kasar (radiasi teoritis langit cerah, proksi)
    out["solar_proxy"] = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)
    return out


def make_features(df: pd.DataFrame,
                  target_col: str = "hi_f",
                  lags=(1, 2, 3, 6, 12, 24, 48),
                  roll_windows=(3, 6, 24),
                  exog=BASE_VARS,
                  exog_lags=(1, 2, 3, 24),
                  include_time=True) -> pd.DataFrame:
    """Matriks fitur pada waktu t. "lag 0" = nilai saat t (sudah teramati)."""
    X = pd.DataFrame(index=df.index)
    y = df[target_col]
    X[f"{target_col}_lag0"] = y
    for L in lags:
        X[f"{target_col}_lag{L}"] = y.shift(L)
    for w in roll_windows:
        r = y.rolling(w, min_periods=w)
        X[f"{target_col}_rmean{w}"] = r.mean()
        X[f"{target_col}_rmax{w}"] = r.max()
        X[f"{target_col}_rstd{w}"] = r.std()
    X[f"{target_col}_d1"] = y.diff(1)
    X[f"{target_col}_d24"] = y.diff(24)
    for v in exog:
        if v not in df:
            continue
        X[f"{v}_lag0"] = df[v]
        for L in exog_lags:
            X[f"{v}_lag{L}"] = df[v].shift(L)
        X[f"{v}_d1"] = df[v].diff(1)
    if "sw_rad" in df:
        X["sw_rad_rsum24"] = df["sw_rad"].rolling(24, min_periods=24).sum()
    if "cloud_pct" in df:
        X["cloud_rmean6"] = df["cloud_pct"].rolling(6, min_periods=6).mean()
    if include_time:
        X = X.join(add_time_features(df))
    return X


def make_target(df: pd.DataFrame, h: int = 1, target_col: str = "hi_f") -> pd.Series:
    """Target y(t+h). Waktu indeks = waktu penerbitan prakiraan (t)."""
    return df[target_col].shift(-h).rename(f"{target_col}_t+{h}")


def target_time_features(index: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    """Fitur kalender untuk WAKTU TARGET (t+h) — diketahui sebelumnya, jadi sah dipakai."""
    t = index + pd.Timedelta(hours=h)
    return pd.DataFrame({
        "tgt_hour_sin": np.sin(2 * np.pi * t.hour / 24),
        "tgt_hour_cos": np.cos(2 * np.pi * t.hour / 24),
    }, index=index)


def build_xy(df, h=1, target_col="hi_f", **kw):
    X = make_features(df, target_col=target_col, **kw).join(target_time_features(df.index, h))
    y = make_target(df, h, target_col)
    ok = X.notna().all(axis=1) & y.notna()
    return X[ok], y[ok]


# ---------------------------------------------------------------------------
# Pembagian waktu
# ---------------------------------------------------------------------------
def time_split(X, y, train_end=TRAIN_END, test_start=TEST_START, h=1):
    """Train <= train_end; test >= test_start. Buang h jam terakhir latih agar target tidak menembus ke 2025."""
    tr = X.index <= pd.Timestamp(train_end) - pd.Timedelta(hours=h)
    te = X.index >= pd.Timestamp(test_start)
    return X[tr], X[te], y[tr], y[te]


def rolling_origin_splits(n, n_splits=5, gap=24, min_train_frac=0.4):
    """Expanding window: lipatan uji berurutan di bagian akhir; jeda `gap` jam antar latih dan uji."""
    start = int(n * min_train_frac)
    fold = (n - start) // n_splits
    for k in range(n_splits):
        te_start = start + k * fold
        te_end = n if k == n_splits - 1 else te_start + fold
        yield np.arange(0, te_start - gap), np.arange(te_start, te_end)


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    e = y_pred - y_true
    ss_res = np.sum(e**2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
            "R2": 1 - ss_res / ss_tot, "Bias": e.mean()}


def skill_score(rmse_model, rmse_ref):
    """SS = 1 - RMSE_model / RMSE_ref. >0 berarti lebih baik dari acuan."""
    return 1 - rmse_model / rmse_ref


def diebold_mariano(y_true, pred_a, pred_b, h=1, power=2):
    """Uji Diebold-Mariano (dengan koreksi Harvey-Leybourne-Newbold).
    H0: akurasi sama. Statistik negatif -> model A lebih baik. Return (DM, p-value dua sisi)."""
    y_true, pred_a, pred_b = map(lambda a: np.asarray(a, float), (y_true, pred_a, pred_b))
    d = np.abs(y_true - pred_a) ** power - np.abs(y_true - pred_b) ** power
    n = len(d)
    d_mean = d.mean()
    gamma = [np.sum((d[k:] - d_mean) * (d[:n - k] - d_mean)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = d_mean / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm *= hln
    p = 2 * stats.t.sf(np.abs(dm), df=n - 1)
    return dm, p


def pinball(y, q_pred, q):
    e = np.asarray(y) - np.asarray(q_pred)
    return np.mean(np.maximum(q * e, (q - 1) * e))


def crps_from_quantiles(y, Q, qs):
    """Aproksimasi CRPS = 2 * rata-rata pinball loss pada banyak kuantil."""
    return 2 * np.mean([pinball(y, Q[:, i], q) for i, q in enumerate(qs)])


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------
def baseline_persistence(df, h, col="hi_f"):
    return df[col]  # prediksi y(t+h) = y(t)


def baseline_seasonal_naive(df, h, col="hi_f", season=24):
    """y(t+h) = y(t+h-season*k) dengan k terkecil sehingga t+h-season*k <= t."""
    k = int(np.ceil(h / season))
    return df[col].shift(season * k - h)


def climatology_table(df_train, col="hi_f"):
    return df_train.groupby([df_train.index.month, df_train.index.hour])[col].mean()


def baseline_climatology(df, h, table, col="hi_f"):
    t = df.index + pd.Timedelta(hours=h)
    vals = table.reindex(list(zip(t.month, t.hour))).values
    return pd.Series(vals, index=df.index)


# ---------------------------------------------------------------------------
# Fitur NWP (prakiraan cuaca numerik, arsip Open-Meteo Previous Runs API)
# ---------------------------------------------------------------------------
NWP_VARS = {"T": "temperature_2m", "RH": "relative_humidity_2m", "CC": "cloud_cover", "PR": "precipitation"}


def nwp_lead_day(h: int) -> int:
    """Kolom previous_dayK yang aman untuk horizon h: terbit <= v - 24K <= t  ->  K = ceil(h/24)."""
    return max(1, int(np.ceil(h / 24)))


def nwp_features(nwp: pd.DataFrame, h: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Fitur NWP untuk prakiraan terbit di `index` (t) dengan horizon h (waktu valid v = t + h).
    nwp: kolom '<var>_previous_day<K>_nwp' berindeks waktu valid. Hanya v, v-1, v-2, v-3 yang dipakai."""
    k = nwp_lead_day(h)
    v = index + pd.Timedelta(hours=h)
    out = {}
    for short, var in NWP_VARS.items():
        col = f"{var}_previous_day{k}_nwp"
        s = nwp[col] if col in nwp else pd.Series(np.nan, index=nwp.index)
        for lag in (0, 1, 2, 3):
            out[f"nwp_{short}_v-{lag}"] = s.reindex(v - pd.Timedelta(hours=lag)).values
    f = pd.DataFrame(out, index=index)
    f["nwp_HI_v"] = heat_index_nws(f["nwp_T_v-0"].values, np.clip(f["nwp_RH_v-0"].values, 0, 100))
    f["nwp_PR_sum4"] = f[[f"nwp_PR_v-{l}" for l in range(4)]].sum(axis=1, min_count=4)
    f["nwp_CC_mean4"] = f[[f"nwp_CC_v-{l}" for l in range(4)]].mean(axis=1)
    f["nwp_lead_k"] = k
    return f


def load_nwp(path: str) -> pd.DataFrame:
    n = pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
    return n[~n.index.duplicated()]
