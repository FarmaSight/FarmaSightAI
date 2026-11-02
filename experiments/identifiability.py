"""Apakah pengaruh cuaca tiap obat dapat DIKENALI dari data? Regresi per obat: permintaan relatif (high-pass) terhadap
anomali hujan bertunda (hujan dikurangi pola musimnya). Dibandingkan dengan pengaruh yang sebenarnya ditanam (rain_b)."""
import sys
from datetime import date
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from app.data import clean_history, weather_frame
from app.schemas import PredictionRequest
from app.synthetic import DRUGS, make_dataset

RAIN_B = {d[0]: d[4] for d in DRUGS}
MAXLAG = 6


def seasonal_anomaly(rain: pd.Series, harmonics: int = 2) -> pd.Series:
    t = np.asarray(rain.index.dayofyear, dtype=float) / 365.25 * 2 * np.pi
    X = np.column_stack([np.ones(len(t))] + [f(k * t) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)])
    ok = rain.notna().to_numpy()
    beta, *_ = np.linalg.lstsq(X[ok], rain.to_numpy()[ok], rcond=None)
    a = rain - X @ beta
    return a / a[ok].std()


def sensitivity(y: pd.Series, z: pd.Series, ridge: float = 1.0):
    m = y.rolling(9, center=True, min_periods=5).mean()
    u = np.log((y + 1) / (m + 1))
    X = pd.concat([z.shift(l) for l in range(MAXLAG + 1)], axis=1)
    X.columns = range(MAXLAG + 1)
    ok = X.notna().all(axis=1) & u.notna()
    A, b = X[ok].to_numpy(), u[ok].to_numpy()
    beta = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ b)
    resid = b - A @ beta
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A + ridge * np.eye(A.shape[1])))) * resid.std()
    return beta, se, int(ok.sum())


def run(weeks, seeds):
    corr, prof = [], {"peka": [], "tidak": []}
    tstat_peak = {"peka": [], "tidak": []}
    for s in seeds:
        req = PredictionRequest(**make_dataset(weeks=weeks, seed=s, end=date(2026, 10, 30)))
        wx = weather_frame(req.weather)
        z = seasonal_anomaly(wx["rain"])
        est, tru = [], []
        for d in req.drugs:
            if d.drug_id == "new-drug-e":
                continue
            y = clean_history(d.history).y
            beta, se, n = sensitivity(y, z.reindex(y.index))
            est.append(beta[2] + beta[3]); tru.append(RAIN_B[d.drug_id])    # lag 2-3 = lag yang ditanam di generator
            grp = "peka" if RAIN_B[d.drug_id] >= 0.20 else ("tidak" if RAIN_B[d.drug_id] <= 0.05 else None)
            if grp:
                prof[grp].append(beta); tstat_peak[grp].append(np.max(np.abs(beta / se)))
        corr.append(np.corrcoef(est, tru)[0, 1])
    return corr, {g: np.mean(v, axis=0) for g, v in prof.items()}, {g: float(np.mean(v)) for g, v in tstat_peak.items()}


if __name__ == "__main__":
    for weeks in (52, 78, 156):
        corr, prof, tp = run(weeks, range(1, 7))
        print(f"\n=== {weeks} minggu, 6 seed ===")
        print(f"korelasi (estimasi vs pengaruh sebenarnya antarobat): rata-rata {np.mean(corr):.2f} (min {np.min(corr):.2f}, maks {np.max(corr):.2f})")
        print("profil koefisien per lag 0..6 | obat PEKA (rain_b>=0.2):  ", np.round(prof["peka"], 3))
        print("profil koefisien per lag 0..6 | obat TIDAK PEKA (<=0.05):", np.round(prof["tidak"], 3))
        print(f"|t| maksimum rata-rata: peka {tp['peka']:.1f} vs tidak peka {tp['tidak']:.1f}")
