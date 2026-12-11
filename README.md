# Jakarta Heat Index Early-Warning System

Hourly **Heat Index (HI) forecasts for Jakarta, 1–72 hours ahead**, with uncertainty intervals, a next-day hot-day probability and a spatial risk map. It began as a university ML assignment, a one-hour SVR regression, and grew into an honest forecasting benchmark plus a working early-warning service.

**Live demo:** _coming soon_ <!-- replace with your https://....streamlit.app link -->
&nbsp;·&nbsp; **Daily forecast archive:** [`outputs/latest.json`](outputs/latest.json), refreshed every day at 07:00 WIB by GitHub Actions

![Dashboard: 72-hour forecast with 80% interval](docs/dashboard_forecast.png)

## Key results (hold-out test on all of 2025)

| | Result |
|---|---|
| Original coursework model (SVR, current-hour features) | RMSE 2.84 °F at 1 h, only **3% better than a naive persistence baseline** |
| LightGBM + engineered lag, calendar and radiation features | RMSE **1.87 °F** at 1 h (**36% better** than persistence) |
| Adding leakage-free ECMWF weather forecasts (NWP) | 24 h RMSE **3.44 → 2.90 °F** (−16%, Diebold-Mariano p < 0.001) |
| Uncertainty (conformalized quantile regression) | 80% and 95% intervals with calibrated coverage (0.93–0.95 for 95%) |
| Next-day hot-day warning (daily max HI ≥ 100 °F) | Brier skill score **0.12 → 0.35** and ROC-AUC 0.85 with NWP |

Other findings:
- LightGBM and SARIMA are statistically tied beyond 3 h.
- LSTM and TCN (PyTorch) do not beat gradient boosting on this data.
- Without NWP, skill against climatology falls to about zero by 72 h.
- In ERA5 data for 1990–2025, days with HI ≥ 100 °F rose from about 34 to 96 per year.

![RMSE by horizon, with and without NWP features](figures/f6_nwp_error_vs_horizon.png)

## What's inside

| Part | Description |
|---|---|
| `src/hi_lib.py` | Full NWS Heat Index algorithm, leakage-free features, time splits, metrics, Diebold-Mariano test |
| `src/forecast_service.py` | Production forecasting: per-horizon LightGBM, quantile models + CQR, warning model, Open-Meteo fetchers |
| `notebooks/00–07` | One executed notebook per phase: evaluation protocol, tabular models, multi-horizon + deep learning, uncertainty and extremes, SHAP, spatial analysis, NWP features, 1990–2025 trend. Notebooks are written in Indonesian. |
| `app/dashboard.py` | Streamlit dashboard with backtest and live modes, plus the spatial risk map |
| `app/api.py` | FastAPI endpoint returning the 72-hour forecast as JSON |
| `.github/workflows/` | Daily forecast job (07:00 WIB) that commits results to `outputs/` |
| `tests/` | Unit tests: HI formula against NWS tables, no future leakage in features, non-overlapping splits |

![Spatial heat-risk map](docs/dashboard_map.png)

## Evaluation protocol
- **Target:** NWS Heat Index, full algorithm (Steadman + Rothfusz + adjustments). The coursework's Rothfusz-only formula is wrong for about 46% of hours.
- **Splits:** train on 2023–2024, test on all of 2025. Tuning uses only rolling-origin CV with a 24-hour gap.
- **Baselines:** every model is compared with persistence, a 24-hour seasonal naive forecast and month × hour climatology, using skill scores and Diebold-Mariano tests.
- **NWP leakage rule:** for horizon *h*, only use forecasts issued at least ⌈h/24⌉ days before the valid time.

## Run locally

```bash
pip install -r requirements.txt
python -m pytest tests                  # 13 tests
streamlit run app/dashboard.py          # backtest mode works offline
uvicorn app.api:app --reload            # http://127.0.0.1:8000/docs
python scripts/daily_pipeline.py        # live forecast (needs internet)
```

## Data and limitations
- **Weather data:** hourly data from [Open-Meteo](https://open-meteo.com/) (best-match reanalysis/forecast) at one grid point plus a 30-point grid over Jakarta, 2023–2025.
- **NWP archive:** ECMWF IFS 0.25° archive from the Open-Meteo Previous Runs API, available from March 2024.
- **Long-term trend:** ERA5 data for 1990–2025.
- **Main limitation:** targets are model/reanalysis output, not station observations. Validation against BMKG stations is planned.

**Stack:** Python, pandas, scikit-learn, LightGBM, statsmodels, PyTorch, SHAP, Optuna, FastAPI, Streamlit, Docker, GitHub Actions.
