"""Fase 6 — Latih paket model produksi (models/hi_bundle.joblib) dari data historis.

    python scripts/train_production.py --data data/DataHeatIndex_Jakarta_2023-2025.xlsx --out models/hi_bundle.joblib
    python scripts/train_production.py --nwp data/nwp_ecmwf_ifs025.csv --out models/hi_bundle_nwp.joblib
Jalankan ulang tiap bulan (atau otomatis lewat GitHub Actions) agar model mengikuti data terbaru.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hi_lib import load_data, load_nwp
from forecast_service import train_bundle

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/DataHeatIndex_Jakarta_2023-2025.xlsx")
    ap.add_argument("--out", default="models/hi_bundle.joblib")
    ap.add_argument("--train-end", default=None, help="mis. 2024-12-31 23:00 untuk uji mundur")
    ap.add_argument("--nwp", default=None, help="mis. data/nwp_ecmwf_ifs025.csv -> bundle memakai fitur NWP (lebih akurat 3–72 jam)")
    a = ap.parse_args()
    train_bundle(load_data(a.data), a.out, train_end=a.train_end, nwp=load_nwp(a.nwp) if a.nwp else None)
