"""Tes unit: rumus HI, bebas kebocoran fitur, pembagian waktu."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hi_lib import (heat_index_nws, heat_index_rothfusz, f_to_c, make_features, make_target, build_xy,
                    time_split, rolling_origin_splits, baseline_seasonal_naive, diebold_mariano, nws_category)


@pytest.mark.parametrize("T_f,rh,expected", [
    (90, 70, 106), (100, 40, 109), (86, 90, 105), (80, 40, 80), (96, 55, 112)])  # tabel NWS (dibulatkan)
def test_hi_matches_nws_table(T_f, rh, expected):
    assert abs(heat_index_nws(np.array([f_to_c(T_f)]), np.array([rh]))[0] - expected) <= 1.0


def test_simple_formula_used_for_cool_conditions():
    # 70 °F, 50%: rumus Steadman = 0.5*(70+61+2.4+4.7) = 69.05 °F, sedangkan Rothfusz menyimpang
    t = np.array([f_to_c(70.0)]); r = np.array([50.0])
    assert abs(heat_index_nws(t, r)[0] - 69.05) < 0.01
    assert abs(heat_index_rothfusz(t, r)[0] - heat_index_nws(t, r)[0]) > 0.5


def _toy(n=400):
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"temp_c": 27 + 3 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, .5, n),
                       "rh": 80 + rng.normal(0, 5, n), "wind_kmh": 5.0, "pressure_hpa": 1009.0,
                       "cloud_pct": 70.0, "sw_rad": 200.0}, index=idx)
    df["dewpoint_c"] = 23.0
    df["hi_f"] = heat_index_nws(df.temp_c, df.rh)
    return df


def test_features_do_not_use_future():
    df = _toy(); t = df.index[300]
    F1 = make_features(df).loc[t]
    df2 = df.copy(); df2.loc[df2.index > t, ["hi_f", "temp_c", "rh"]] += 50  # ubah masa depan
    F2 = make_features(df2).loc[t]
    pd.testing.assert_series_equal(F1, F2)


def test_target_is_future_value():
    df = _toy()
    assert make_target(df, 5).iloc[10] == df.hi_f.iloc[15]


def test_time_split_has_no_overlap():
    df = _toy(24 * 800)
    X, y = build_xy(df, h=24)
    Xtr, Xte, ytr, yte = time_split(X, y, train_end="2024-12-31 23:00", test_start="2025-01-01", h=24)
    # waktu target terakhir latih harus < awal uji
    assert Xtr.index.max() + pd.Timedelta(hours=24) <= pd.Timestamp("2024-12-31 23:00")
    assert Xte.index.min() >= pd.Timestamp("2025-01-01")


def test_rolling_origin_gap():
    for tr, te in rolling_origin_splits(1000, n_splits=5, gap=24):
        assert te.min() - tr.max() > 24


def test_seasonal_naive_uses_only_past():
    df = _toy()
    for h in (1, 24, 30, 72):
        s = baseline_seasonal_naive(df, h)
        i = 200
        k = int(np.ceil(h / 24))
        assert s.iloc[i] == df.hi_f.iloc[i + h - 24 * k] and (h - 24 * k) <= 0


def test_dm_sign():
    rng = np.random.default_rng(1); y = rng.normal(size=500)
    good, bad = y + rng.normal(0, .1, 500), y + rng.normal(0, 1, 500)
    dm, p = diebold_mariano(y, good, bad)
    assert dm < 0 and p < 0.01


def test_categories():
    c = nws_category(pd.Series([79.9, 80, 95, 103, 130]))
    assert list(c.astype(str)) == ["Normal", "Caution", "Extreme Caution", "Danger", "Extreme Danger"]
