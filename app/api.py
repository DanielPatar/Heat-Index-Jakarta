"""Fase 6 — REST API prakiraan Heat Index Jakarta.

Jalankan:
    uvicorn app.api:app --reload            (dari folder akar proyek)
Endpoint:
    GET  /health
    GET  /forecast?lat=-6.22&lon=106.78     -> tarik data terbaru Open-Meteo lalu prakiraan 72 jam
    POST /forecast                          -> kirim riwayat per jam sendiri (>= 7 hari), lihat ObservationIn
"""
import os, sys
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from forecast_service import JAKARTA, fetch_open_meteo, fetch_open_meteo_nwp, forecast  # noqa: E402

_default = ROOT / "models" / "hi_bundle_nwp.joblib"
BUNDLE_PATH = os.environ.get("HI_BUNDLE", str(_default if _default.exists() else ROOT / "models" / "hi_bundle.joblib"))
app = FastAPI(title="Jakarta Heat Index Forecast API", version="1.0",
              description="Prakiraan Heat Index (NWS) 1–72 jam dengan interval 80% terkalibrasi dan probabilitas hari panas.")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(BUNDLE_PATH)
    return _bundle


class ObservationIn(BaseModel):
    time: str
    temp_c: float
    rh: float
    wind_kmh: float
    pressure_hpa: float
    cloud_pct: float
    sw_rad: float


class ForecastRequest(BaseModel):
    observations: List[ObservationIn]
    issue_time: Optional[str] = None
    nwp: Optional[List[dict]] = None  # baris {"time": ..., "<var>_previous_dayK_nwp": ...}; wajib untuk bundle NWP


@app.get("/health")
def health():
    b = bundle()
    return {"status": "ok", "trained_until": b["trained_until"], "n_horizon_models": len(b["models"])}


@app.get("/forecast")
def forecast_live(lat: float = JAKARTA[0], lon: float = JAKARTA[1]):
    try:
        hist = fetch_open_meteo(lat, lon, past_days=14)
        nwp = fetch_open_meteo_nwp(lat, lon) if bundle().get("uses_nwp") else None
    except Exception as e:  # jaringan / API
        raise HTTPException(502, f"Gagal menarik data Open-Meteo: {e}")
    return forecast(hist, bundle(), nwp=nwp)


@app.post("/forecast")
def forecast_custom(req: ForecastRequest):
    df = pd.DataFrame([o.model_dump() for o in req.observations])
    df["time"] = pd.to_datetime(df["time"]); df = df.set_index("time").sort_index()
    nwp = None
    if req.nwp:
        nwp = pd.DataFrame(req.nwp); nwp["time"] = pd.to_datetime(nwp["time"]); nwp = nwp.set_index("time").sort_index()
    try:
        return forecast(df, bundle(), req.issue_time, nwp=nwp)
    except ValueError as e:
        raise HTTPException(422, str(e))
