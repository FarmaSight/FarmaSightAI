"""Studi sinyal cuaca. Pertanyaan: apakah model dapat MENEMUKAN pengaruh cuaca yang sengaja ditanam pada data sintetis
(kontrol positif), dan apakah ia TIDAK mengarang pengaruh bila tidak ada (kontrol negatif)?
Catatan: pada data sintetis, hasil hanya membuktikan mesinnya bekerja; BUKAN bahwa cuaca penting di dunia nyata."""
from __future__ import annotations
import sys, json, time
from datetime import date
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from app import config as C
from app.backtest import _test_quantiles
from app.data import CleanSeries, clean_history, weather_frame
from app.features import origin_frame
from app.forecasting import make_bundle, train_pooled
from app.schemas import PredictionRequest
from app.synthetic import DRUGS, make_dataset

END = date(2026, 10, 30)
RAIN_B = {d[0]: d[4] for d in DRUGS}
SENSITIVE = {k for k, v in RAIN_B.items() if v >= 0.20}
INSENSITIVE = {k for k, v in RAIN_B.items() if v <= 0.05 and k != "new-drug-e"}
TAUS = np.asarray(C.TAUS)


def pinball(a, q):
    d = a - q
    return float(np.mean(np.maximum(TAUS * d, (TAUS - 1) * d)))


MODE_CFG = {"tanpa_cuaca": "raw", "mentah": "raw", "id_obat": "raw", "eff": "eff", "adj": "adj", "adj_r1": "adj", "adj_oracle": "adj", "mentah+eff": "raw+eff"}


def evaluate(seed: int, weeks: int, mode: str, rain_scale: float = 1.0, rain_lag: int = 3,
             train_frac: float = 0.6, horizons=(1, 2)):
    from app.features import feature_list
    from app.forecasting import make_context
    C.WEATHER_MODE = MODE_CFG[mode]
    C.SENS_MIN_WEEKS = 0     # studi: pengaman dimatikan agar perilaku estimator pada data pendek dapat diukur
    C.SENS_STRUCTURE = "rank1" if mode == "adj_r1" else "free"
    data = make_dataset(weeks=weeks, seed=seed, end=END, rain_scale=rain_scale, rain_lag=rain_lag)
    req = PredictionRequest(**data)
    wx = weather_frame(req.weather) if mode != "tanpa_cuaca" else None
    K = C.MAX_HORIZON_WEEKS
    items = []
    for d in req.drugs:
        c = clean_history(d.history)
        if len(c.y) >= C.MIN_BACKTEST_WEEKS:
            items.append((d, c))
    split = {d.drug_id: max(int(len(c.y) * train_frac), C.MIN_WEEKS) for d, c in items}
    trunc = {d.drug_id: CleanSeries(c.y.iloc[: split[d.drug_id]], 0, 0) for d, c in items}
    ctx = make_context(trunc, wx, fit_end=max(t.y.index[-1] for t in trunc.values()))   # dipelajari hanya dari jendela latih
    if mode == "adj_oracle" and ctx is not None:
        # ORACLE: sensitivitas yang benar dari generator (efek 0.5*rain_b pada lag rain_lag-1 dan rain_lag per unit hujan-z-total),
        # dikonversi ke satuan anomali terstandar. Batas atas manfaat bila sensitivitas diketahui sempurna.
        rain = wx["rain"]
        # anomali terstandar z = anom/sd_anom; unit hujan-z-total = rain/std_total  =>  1 unit z = sd_anom/std_total unit total
        from app.features import _season_design
        fit = rain[rain.index <= ctx.fit_end].dropna()
        coef, *_ = np.linalg.lstsq(_season_design(fit.index), fit.to_numpy(), rcond=None)
        sd_anom = float((fit.to_numpy() - _season_design(fit.index) @ coef).std())
        k = sd_anom / float(fit.std())
        for did in list(ctx.beta):
            b = np.zeros(C.SENS_MAX_LAG + 1)
            b[rain_lag - 1] = b[rain_lag] = 0.5 * RAIN_B[did] * rain_scale * k   # generator: rata-rata hujan lag (rain_lag-1, rain_lag)
            ctx.beta[did] = b
    code = {d.drug_id: i for i, (d, _) in enumerate(items)}
    bundles = [make_bundle(d.drug_id, d.name, trunc[d.drug_id], wx, ctx) for d, c in items]
    if mode == "id_obat":
        for b in bundles:
            b.origin["drug_idx"] = code[b.drug_id]
        model = train_pooled(bundles, features=feature_list("raw") + ["drug_idx"], categorical=["drug_idx"])
    else:
        model = train_pooled(bundles)
    rows = []
    for d, c in items:
        y, sp = c.y, split[d.drug_id]
        yv, T = y.to_numpy(), len(y)
        origin = origin_frame(y, wx, ctx=ctx, drug_id=d.drug_id)
        if mode == "id_obat":
            origin["drug_idx"] = code[d.drug_id]
        q = _test_quantiles(model, y, origin, sp, K)
        pb, ae, act = [], 0.0, 0.0
        for t in range(sp - 1, T - 1):
            for h in horizons:
                if t + h <= T - 1:
                    a = yv[t + h]
                    pb.append(pinball(a, q[t][h - 1]))
                    ae += abs(a - q[t][h - 1][C.I_MED]); act += a
        rows.append({"drug": d.drug_id, "pinball": float(np.mean(pb)) / max(yv[sp:].mean(), 1e-9),
                     "wape": ae / act * 100 if act else None})
    return rows


def summarize(rows):
    def avg(sel, key):
        v = [r[key] for r in rows if sel(r["drug"])]
        return float(np.mean(v)) if v else None
    return {g: {"pinball": avg(f, "pinball"), "wape": avg(f, "wape")} for g, f in
            (("semua", lambda k: True), ("peka", lambda k: k in SENSITIVE), ("tidak_peka", lambda k: k in INSENSITIVE))}


def compare(label, weeks, seeds, rain_scale, variants):
    """variants: dict nama -> callable(seed)->rows. Mengembalikan rata-rata dan selisih berpasangan terhadap 'tanpa_cuaca'."""
    res = {}
    for name, fn in variants.items():
        res[name] = [summarize(fn(s)) for s in seeds]
    out = {"label": label, "weeks": weeks, "seeds": list(seeds), "rain_scale": rain_scale, "variants": {}}
    base = res["tanpa_cuaca"]
    for name, lst in res.items():
        entry = {}
        for g in ("semua", "peka", "tidak_peka"):
            pb = np.array([x[g]["pinball"] for x in lst]); bp = np.array([x[g]["pinball"] for x in base])
            diff = (pb - bp) / bp * 100            # % perubahan pinball vs tanpa cuaca (negatif = lebih baik)
            entry[g] = {"pinball": float(pb.mean()), "delta_pct_mean": float(diff.mean()),
                        "delta_pct_se": float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else None}
        out["variants"][name] = entry
    return out


if __name__ == "__main__":
    t0 = time.time()
    nseeds, weeks = int(sys.argv[1]), int(sys.argv[2])
    rs = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    lag = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    start = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    seeds = list(range(start, start + nseeds))
    modes = (sys.argv[5].split(",") if len(sys.argv) > 5 else ["tanpa_cuaca", "mentah", "adj", "adj_r1"])
    v = {m: (lambda s, m=m: evaluate(s, weeks, m, rs, lag)) for m in modes}
    out = compare(f"minggu={weeks} rain_scale={rs} lag={lag}", weeks, seeds, rs, v)
    out["rain_lag"] = lag
    print(json.dumps(out))
    print(f"# {time.time() - t0:.0f} dtk", file=sys.stderr)
