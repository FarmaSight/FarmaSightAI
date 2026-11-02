"""Studi model dasar. Pertanyaan: seberapa dekat peramal kita ke batas terbaik (oracle), dan apakah ada peramal sederhana
yang lebih baik dari AMC? Data SINTETIS: hasil menunjukkan apa yang dapat dicapai mesin, bukan bukti di lapangan.
Metrik titik: WAPE (jumlah |galat| / jumlah aktual) pada horizon 1-2 minggu, minggu uji saja, tanpa kebocoran."""
from __future__ import annotations
import sys, json, time
from datetime import date
import numpy as np
sys.path.insert(0, ".")
from app import config as C
from app.backtest import _test_quantiles
from app.data import CleanSeries, clean_history, weather_frame
from app.features import origin_frame
from app.forecasting import make_bundle, train_pooled
from app.schemas import PredictionRequest
from app.synthetic import DRUGS, make_dataset

END = date(2026, 10, 30)
INTERM = {d[0] for d in DRUGS if d[6]}


from app.engine_stat import best_alpha, ses_levels  # noqa: E402  (satu sumber dengan kode produksi)


def sba_series(y, alpha=0.1):
    """Croston dengan koreksi Syntetos-Boylan (SBA) untuk permintaan intermiten."""
    z = p = None
    q, out = 1, np.zeros(len(y))
    for i, v in enumerate(y):
        if v > 0:
            z, p = (v, q) if z is None else (alpha * v + (1 - alpha) * z, alpha * q + (1 - alpha) * p)
            q = 1
        else:
            q += 1
        out[i] = (1 - alpha / 2) * z / p if z is not None else 0.0
    return out


def oracle_medians(levels, interm, rng, n=3000):
    """Median distribusi SEBENARNYA tiap minggu (generator yang sama), batas terbaik titik-forecast untuk WAPE."""
    out = np.empty(len(levels))
    for i, lvl in enumerate(levels):
        d = (rng.binomial(1, 0.55, n) * rng.lognormal(np.log(lvl / 0.55), 0.5, n)) if interm else rng.gamma(25, lvl / 25, n)
        out[i] = np.median(d)
    return out


METHODS = ["oracle", "amc12", "amc8", "amc4", "amc26", "ses", "sba", "gbm", "ens_gbm_amc12", "ens_gbm_ses"]


def run_seed(seed, weeks, train_frac=0.6, horizons=(1, 2)):
    truth = {}
    req = PredictionRequest(**make_dataset(weeks=weeks, seed=seed, end=END, truth_out=truth))
    wx = weather_frame(req.weather)
    items = [(d, clean_history(d.history)) for d in req.drugs]
    items = [(d, c) for d, c in items if len(c.y) >= C.MIN_BACKTEST_WEEKS]
    split = {d.drug_id: max(int(len(c.y) * train_frac), C.MIN_WEEKS) for d, c in items}
    bundles = [make_bundle(d.drug_id, d.name, CleanSeries(c.y.iloc[: split[d.drug_id]], 0, 0), wx) for d, c in items]
    model = train_pooled(bundles)
    rng = np.random.default_rng(seed + 12345)
    acc = {g: {m: [0.0, 0.0] for m in METHODS} for g in ("semua", "reguler", "intermiten")}
    for d, c in items:
        y, sp = c.y, split[d.drug_id]
        yv, T = y.to_numpy(), len(y)
        q = _test_quantiles(model, y, origin_frame(y, wx), sp, C.MAX_HORIZON_WEEKS)
        alpha = best_alpha(yv[:sp])
        ses = ses_levels(yv, alpha)
        sba = sba_series(yv)
        orc = oracle_medians(truth[d.drug_id]["levels"], truth[d.drug_id]["interm"], rng)
        grp = "intermiten" if d.drug_id in INTERM else "reguler"
        for t in range(sp - 1, T - 1):
            am = lambda k: yv[max(0, t - k + 1): t + 1].mean()
            for h in horizons:
                if t + h > T - 1:
                    continue
                a = yv[t + h]
                gbm = q[t][h - 1][C.I_MED]
                f = {"oracle": orc[t + h], "amc12": am(12), "amc8": am(8), "amc4": am(4), "amc26": am(26),
                     "ses": ses[t], "sba": sba[t], "gbm": gbm, "ens_gbm_amc12": 0.5 * (gbm + am(12)), "ens_gbm_ses": 0.5 * (gbm + ses[t])}
                for m, fv in f.items():
                    for g in ("semua", grp):
                        acc[g][m][0] += abs(a - fv); acc[g][m][1] += a
    return {g: {m: 100 * e / s for m, (e, s) in ms.items()} for g, ms in acc.items()}


def aggregate(per_seed):
    out = {}
    for g in ("semua", "reguler", "intermiten"):
        out[g] = {}
        base = np.array([r[g]["amc12"] for r in per_seed])
        for m in METHODS:
            w = np.array([r[g][m] for r in per_seed])
            rel = (w - base) / base * 100
            out[g][m] = {"wape": float(w.mean()), "vs_amc12_pct": float(rel.mean()),
                         "vs_amc12_se": float(rel.std(ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None}
    return out


if __name__ == "__main__":
    t0 = time.time()
    n, weeks = int(sys.argv[1]), int(sys.argv[2])
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    seeds = list(range(start, start + n))
    res = aggregate([run_seed(s, weeks) for s in seeds])
    print(json.dumps({"weeks": weeks, "seeds": seeds, "results": res}))
    print(f"# {time.time() - t0:.0f} dtk", file=sys.stderr)
