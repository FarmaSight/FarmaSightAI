"""Kurva trade-off keputusan: hari obat kosong vs persediaan rata-rata (minggu cakupan), untuk kebijakan
(R,s,S) yang sama dengan backtest. Membandingkan pada PERSEDIAAN YANG SAMA, bukan satu titik acak:
 - amc      : AMC12 x (lead+review) x (1+buffer)        [cara LPLPO; buffer disapu 0..150%]
 - ses_pool : SES + kuantil rasio galat empiris gabungan [statistik sederhana; tingkat layanan disapu]
 - gbm      : model kuantil FarmaSight saat ini          [tingkat layanan disapu]
 - gbm_reg  : GBM teregularisasi                         [tingkat layanan disapu]"""
from __future__ import annotations
import math, sys, json, time
import numpy as np
sys.path.insert(0, ".")
from app import config as C
from app.backtest import _test_quantiles
from app.data import CleanSeries, clean_history, weather_frame
from app.features import origin_frame
from app.forecasting import make_bundle, train_pooled
from app.policy import ceil_pack, order_levels, order_quantity, week_samples
from app.schemas import PredictionRequest
from app.synthetic import make_dataset
from experiments.base_quantiles import REG, ratios
from experiments.base_study import END, INTERM, best_alpha, ses_levels

BUFFERS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]
SERVICE = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99]
TAUS = np.asarray(C.TAUS)
K = C.MAX_HORIZON_WEEKS


def simulate(yv, split, L, R, pack, policy):
    T, Lw = len(yv), max(1, math.ceil(L / 7))
    amc = lambda t: yv[max(0, t - 11): t + 1].mean()
    stock = ceil_pack(amc(split - 1) * (L + R) / 7 * 1.2 + amc(split - 1) * R / 7, pack)   # estimasi awal sama untuk semua
    arrivals = np.zeros(T + Lw + 2)
    mu, so, cover = max(yv[:split].mean(), 1e-9), 0.0, []
    for t in range(split, T):
        stock += arrivals[t]
        if yv[t] > stock:
            so += 7.0 * (1.0 - stock / yv[t]); stock = 0.0
        else:
            stock -= yv[t]
        cover.append(stock / mu)
        s, S = policy(t)
        qty = order_quantity(stock + arrivals[t + 1:].sum(), s, S, pack)
        if qty > 0:
            arrivals[t + Lw] += qty
    return so, float(np.mean(cover))


def run_seed(seed, weeks, train_frac=0.6):
    req = PredictionRequest(**make_dataset(weeks=weeks, seed=seed, end=END))
    wx = weather_frame(req.weather)
    items = [(d, clean_history(d.history)) for d in req.drugs]
    items = [(d, c) for d, c in items if len(c.y) >= C.MIN_BACKTEST_WEEKS]
    split = {d.drug_id: max(int(len(c.y) * train_frac), C.MIN_WEEKS) for d, c in items}
    bundles = [make_bundle(d.drug_id, d.name, CleanSeries(c.y.iloc[: split[d.drug_id]], 0, 0), wx) for d, c in items]
    models = {"gbm": train_pooled(bundles), "gbm_reg": train_pooled(bundles, params=REG)}
    pre = {}
    for d, c in items:
        yv, sp = c.y.to_numpy(), split[d.drug_id]
        pre[d.drug_id] = (yv, sp, ses_levels(yv, best_alpha(yv[:sp])))
    pooled = {(g, h): np.concatenate([ratios(yv, ses, sp, h) for k, (yv, sp, ses) in pre.items() if (k in INTERM) == (g == "int")])
              for g in ("reg", "int") for h in range(1, K + 1)}
    res = {"amc": {b: [0.0, []] for b in BUFFERS}, **{m: {s: [0.0, []] for s in SERVICE} for m in ("ses_pool", "gbm", "gbm_reg")}}
    for d, c in items:
        yv, sp, ses = pre[d.drug_id]
        L, R, grp = d.lead_time_days, d.review_period_days, "int" if d.drug_id in INTERM else "reg"
        qg = {m: _test_quantiles(mod, c.y, origin_frame(c.y, wx), sp, K) for m, mod in models.items()}
        rq = np.array([np.quantile(pooled[(grp, h)], TAUS) for h in range(1, K + 1)])      # (K, taus)
        qmap = {"gbm": lambda t: qg["gbm"][t], "gbm_reg": lambda t: qg["gbm_reg"][t], "ses_pool": lambda t: ses[t] * rq}
        for b in BUFFERS:
            def pol(t, b=b):
                a = yv[max(0, t - 11): t + 1].mean()
                s = a * (L + R) / 7 * (1 + b)
                return s, s + a * R / 7
            so, cv = simulate(yv, sp, L, R, d.pack_size, pol)
            res["amc"][b][0] += so; res["amc"][b][1].append(cv)
        for m in ("ses_pool", "gbm", "gbm_reg"):
            for sv in SERVICE:
                rng = np.random.default_rng(seed * 1000 + 7)
                def pol(t, m=m, sv=sv, rng=rng):
                    r_, _, S_ = order_levels(week_samples(qmap[m](t), C.N_SAMPLES, rng), L, R, sv)
                    return r_, S_
                so, cv = simulate(yv, sp, L, R, d.pack_size, pol)
                res[m][sv][0] += so; res[m][sv][1].append(cv)
    return {m: {str(p): [float(np.mean(cv)), so] for p, (so, cv) in pts.items()} for m, pts in res.items()}


if __name__ == "__main__":
    t0 = time.time()
    n, weeks = int(sys.argv[1]), int(sys.argv[2])
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    seeds = list(range(start, start + n))
    per = [run_seed(s, weeks) for s in seeds]
    print(json.dumps({"weeks": weeks, "seeds": seeds, "curves": per}))
    print(f"# {time.time() - t0:.0f} dtk", file=sys.stderr)
