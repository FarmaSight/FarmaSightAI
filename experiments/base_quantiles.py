"""Perbandingan KUANTIL (yang dipakai untuk stok pengaman). Metrik: pinball loss rata-rata 7 kuantil, horizon 1-2 minggu,
dinormalisasi rata-rata permintaan tiap obat (lebih kecil = lebih baik). Pembanding adil = statistik sederhana
(lokasi AMC/SES x kuantil rasio galat empiris dari riwayat sendiri), BUKAN AMC polos."""
from __future__ import annotations
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
from app import config as C
from app.backtest import _test_quantiles
from app.data import CleanSeries, clean_history, weather_frame
from app.features import origin_frame
from app.forecasting import make_bundle, train_pooled
from app.schemas import PredictionRequest
from app.synthetic import make_dataset
from experiments.base_study import END, INTERM, best_alpha, ses_levels
from experiments.weather_study import pinball

TAUS = np.asarray(C.TAUS)
REG = dict(max_iter=60, learning_rate=0.05, max_depth=2, min_samples_leaf=40, l2_regularization=5.0)
METHODS = ["oracle", "amc_emp", "ses_emp", "ses_emp_pooled", "gbm", "gbm_reg"]


def oracle_q(levels, interm, rng, n=3000):
    out = np.empty((len(levels), len(TAUS)))
    for i, lvl in enumerate(levels):
        d = (rng.binomial(1, 0.55, n) * rng.lognormal(np.log(lvl / 0.55), 0.5, n)) if interm else rng.gamma(25, lvl / 25, n)
        out[i] = np.quantile(d, TAUS)
    return out


def ratios(yv, level, sp, h, warm=8):
    s = np.arange(warm, sp - h)
    return yv[s + h] / np.maximum(level[s], C.EPS)


def run_seed(seed, weeks, train_frac=0.6, horizons=(1, 2)):
    truth = {}
    req = PredictionRequest(**make_dataset(weeks=weeks, seed=seed, end=END, truth_out=truth))
    wx = weather_frame(req.weather)
    items = [(d, clean_history(d.history)) for d in req.drugs]
    items = [(d, c) for d, c in items if len(c.y) >= C.MIN_BACKTEST_WEEKS]
    split = {d.drug_id: max(int(len(c.y) * train_frac), C.MIN_WEEKS) for d, c in items}
    bundles = [make_bundle(d.drug_id, d.name, CleanSeries(c.y.iloc[: split[d.drug_id]], 0, 0), wx) for d, c in items]
    models = {"gbm": train_pooled(bundles), "gbm_reg": train_pooled(bundles, params=REG)}
    rng = np.random.default_rng(seed + 777)
    # rasio galat empiris dikumpulkan DARI JENDELA LATIH saja
    pre = {}
    for d, c in items:
        yv, sp = c.y.to_numpy(), split[d.drug_id]
        ses = ses_levels(yv, best_alpha(yv[:sp]))
        amc = np.array([yv[max(0, t - 11): t + 1].mean() for t in range(len(yv))])
        pre[d.drug_id] = (yv, sp, ses, amc)
    pooled = {}
    for grp in ("reg", "int"):
        for h in horizons:
            pooled[(grp, h)] = np.concatenate([ratios(yv, ses, sp, h) for k, (yv, sp, ses, amc) in pre.items()
                                               if (k in INTERM) == (grp == "int")])
    rows = []
    for d, c in items:
        yv, sp, ses, amc = pre[d.drug_id]
        T = len(yv)
        grp = "int" if d.drug_id in INTERM else "reg"
        orc = oracle_q(truth[d.drug_id]["levels"], truth[d.drug_id]["interm"], rng)
        qs = {m: _test_quantiles(mod, c.y, origin_frame(c.y, wx), sp, C.MAX_HORIZON_WEEKS) for m, mod in models.items()}
        rq = {h: {"amc": np.quantile(ratios(yv, amc, sp, h), TAUS), "ses": np.quantile(ratios(yv, ses, sp, h), TAUS),
                  "pool": np.quantile(pooled[(grp, h)], TAUS)} for h in horizons}
        pb = {m: [] for m in METHODS}
        for t in range(sp - 1, T - 1):
            for h in horizons:
                if t + h > T - 1:
                    continue
                a = yv[t + h]
                pb["oracle"].append(pinball(a, orc[t + h]))
                pb["amc_emp"].append(pinball(a, amc[t] * rq[h]["amc"]))
                pb["ses_emp"].append(pinball(a, ses[t] * rq[h]["ses"]))
                pb["ses_emp_pooled"].append(pinball(a, ses[t] * rq[h]["pool"]))
                pb["gbm"].append(pinball(a, qs["gbm"][t][h - 1]))
                pb["gbm_reg"].append(pinball(a, qs["gbm_reg"][t][h - 1]))
        mu = max(yv[sp:].mean(), 1e-9)
        rows.append({"grp": grp, **{m: float(np.mean(v)) / mu for m, v in pb.items()}})
    out = {}
    for g in ("semua", "reg", "int"):
        sel = [r for r in rows if g == "semua" or r["grp"] == g]
        out[g] = {m: float(np.mean([r[m] for r in sel])) for m in METHODS}
    return out


def aggregate(per_seed):
    res = {}
    for g in ("semua", "reg", "int"):
        base = np.array([r[g]["amc_emp"] for r in per_seed])
        res[g] = {}
        for m in METHODS:
            v = np.array([r[g][m] for r in per_seed])
            rel = (v - base) / base * 100
            res[g][m] = {"pinball": float(v.mean()), "vs_amc_emp_pct": float(rel.mean()),
                         "se": float(rel.std(ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None}
    return res


if __name__ == "__main__":
    t0 = time.time()
    n, weeks = int(sys.argv[1]), int(sys.argv[2])
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    seeds = list(range(start, start + n))
    print(json.dumps({"weeks": weeks, "seeds": seeds, "results": aggregate([run_seed(s, weeks) for s in seeds])}))
    print(f"# {time.time() - t0:.0f} dtk", file=sys.stderr)
