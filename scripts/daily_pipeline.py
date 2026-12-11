"""Fase 6 — Pipeline harian: tarik data terbaru -> prakiraan 72 jam -> simpan -> verifikasi prakiraan lama.

    python scripts/daily_pipeline.py --bundle models/hi_bundle.joblib --outdir outputs
Menulis:
    outputs/forecasts/forecast_<YYYYmmdd_HH>.json   (prakiraan terbaru)
    outputs/latest.json                             (salinan terbaru, untuk dashboard/API statis)
    outputs/verification.csv                        (galat prakiraan lama vs data aktual -> pemantauan drift)
"""
import argparse, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecast_service import fetch_open_meteo, fetch_open_meteo_nwp, forecast


def verify(outdir: Path, actual: pd.DataFrame):
    rows = []
    for f in sorted((outdir / "forecasts").glob("forecast_*.json")):
        fc = json.loads(f.read_text())
        issued = pd.Timestamp(fc["issued_at"])
        for r in fc["hourly"]:
            t = pd.Timestamp(r["time"])
            if t in actual.index:
                rows.append({"issued_at": issued, "time": t, "lead_h": int((t - issued) / pd.Timedelta(hours=1)),
                             "pred": r["hi_f"], "lo80": r["lo80_f"], "hi80": r["hi80_f"], "actual": actual.loc[t, "hi_f"]})
    if not rows:
        return None
    v = pd.DataFrame(rows).drop_duplicates(["issued_at", "time"])
    v.to_csv(outdir / "verification.csv", index=False)
    v["abs_err"] = (v.pred - v.actual).abs()
    v["covered"] = (v.actual >= v.lo80) & (v.actual <= v.hi80)
    s = v.groupby(pd.cut(v.lead_h, [0, 6, 24, 48, 72])).agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), cov80=("covered", "mean"))
    print("Verifikasi berjalan:\n", s)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/hi_bundle_nwp.joblib"); ap.add_argument("--outdir", default="outputs")
    a = ap.parse_args()
    out = Path(a.outdir); (out / "forecasts").mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(a.bundle)
    hist = fetch_open_meteo(past_days=14)
    nwp = fetch_open_meteo_nwp() if bundle.get("uses_nwp") else None
    fc = forecast(hist, bundle, nwp=nwp)
    stamp = pd.Timestamp(fc["issued_at"]).strftime("%Y%m%d_%H")
    (out / "forecasts" / f"forecast_{stamp}.json").write_text(json.dumps(fc, indent=1))
    (out / "latest.json").write_text(json.dumps(fc, indent=1))
    print(f"Prakiraan terbit {fc['issued_at']}: HI maks 24 j = {fc['max_hi_next24_f']:.1f} °F, P(hari panas besok) = {fc['prob_hot_day_tomorrow']}")
    verify(out, hist)
