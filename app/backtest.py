"""Simulasi ulang (backtest): kebijakan AMC vs FarmaSight pada riwayat yang sama, tanpa kebocoran data.
Model dilatih hanya pada porsi awal riwayat; porsi akhir dipakai untuk simulasi persediaan."""
from __future__ import annotations
import math
import zlib
import numpy as np
import pandas as pd
from . import config as C
from .data import CleanSeries, clean_history, weather_frame
from .engine_stat import StatEngine
from .features import expand, origin_frame
from .forecasting import fallback_quantiles, make_bundle, make_context, train_pooled
from .policy import order_levels, order_quantity, ceil_pack, week_samples
from .schemas import (BacktestDrugResult, BacktestRequest, BacktestResponse, Indicator, MatchedComparison,
                      ServicePoint)


def _test_quantiles(model, y: pd.Series, origin: pd.DataFrame, split: int, K: int) -> dict[int, np.ndarray]:
    """Kuantil (K, T) untuk setiap minggu asal t = split-1 .. T-1. Fitur hanya memakai data <= t."""
    T = len(y)
    idx = np.arange(split - 1, T)
    if model is None:
        return {int(t): fallback_quantiles(y.iloc[: t + 1], K) for t in idx}
    sub = origin.iloc[idx]
    X = pd.concat([expand(sub, h) for h in range(1, K + 1)])
    P = model.predict(X).reshape(K, len(idx), -1)
    scale = sub["scale"].to_numpy()
    return {int(t): P[:, i, :] * scale[i] for i, t in enumerate(idx)}


def _amc_levels(yv, t, L, R, buf):
    amc = yv[max(0, t - C.AMC_WINDOW_WEEKS + 1): t + 1].mean()
    s = amc * (L + R) / 7 * (1 + buf)
    return s, s + amc * R / 7


def _simulate(yv, split, d, qarr, service, buf, W, policy, seed) -> tuple[float, float, float]:
    T = len(yv)
    L, R = d.lead_time_days, d.review_period_days
    Lw = max(1, math.ceil(L / 7))
    s0, S0 = _amc_levels(yv, split - 1, L, R, buf)
    stock = ceil_pack(S0, d.pack_size)           # stok awal sama untuk kedua kebijakan
    arrivals = np.zeros(T + Lw + 2)
    rng = np.random.default_rng(seed)
    so_days, exp_vals, cover = 0.0, [], []
    mu = max(float(yv[:split].mean()), 1e-9)
    for t in range(split, T):
        stock += arrivals[t]
        demand = yv[t]
        if demand > stock:
            so_days += 7.0 * (1.0 - stock / demand)  # asumsi pemakaian merata dalam minggu
            stock = 0.0
        else:
            stock -= demand
        cover.append(stock / mu)                  # persediaan akhir minggu dalam minggu-pemakaian
        pos = stock + arrivals[t + 1:].sum()
        if policy == "amc":
            s, S = _amc_levels(yv, t, L, R, buf)
        else:
            ws = week_samples(qarr[t], C.N_SAMPLES, rng)
            s, _, S = order_levels(ws, L, R, service)
        qty = order_quantity(pos, s, S, d.pack_size)
        if qty > 0:
            arrivals[t + Lw] += qty
        if t + 1 + W <= T:
            exp_vals.append(max(0.0, pos + qty - yv[t + 1: t + 1 + W].sum()) * d.unit_cost)
    return so_days, float(np.mean(exp_vals)) if exp_vals else 0.0, float(np.mean(cover)) if cover else 0.0


SERVICE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
MATCHED_REPS = 3


def _matched(items, splits, qarrs, req, cov_amc, so_amc) -> MatchedComparison:
    """Sapu tingkat layanan FarmaSight lalu bandingkan dengan titik AMC+buffer pada PERSEDIAAN SAMA (dan sebaliknya).
    Perbandingan satu titik (mis. layanan 95% vs buffer 20%) menyesatkan karena kedua titik berada di kurva yang berbeda."""
    curve = []
    for sv in SERVICE_GRID:
        so, covs = 0.0, []
        for rep in range(MATCHED_REPS):       # rata-rata beberapa replikasi Monte Carlo untuk menekan derau keputusan acak
            r_so, r_cov = 0.0, []
            for d, c in items:
                yv = c.y.to_numpy()
                sf, _, cf = _simulate(yv, splits[d.drug_id], d, qarrs[d.drug_id], sv, req.amc_buffer, req.expiry_horizon_weeks,
                                      "fs", C.SEED + zlib.crc32(d.drug_id.encode()) % 1000 + 7919 * rep)
                r_so += sf; r_cov.append(cf)
            so += r_so / MATCHED_REPS; covs.append(float(np.mean(r_cov)))
        curve.append((float(np.mean(covs)), so, sv))
    curve.sort()
    xs = np.array([p[0] for p in curve]); ys = np.minimum.accumulate(np.array([p[1] for p in curve]))
    so_same = float(np.interp(cov_amc, xs, ys)) if xs[0] <= cov_amc <= xs[-1] else None
    cov_same = float(np.interp(-so_amc, -ys, xs)) if so_amc > 0 and ys[-1] <= so_amc <= ys[0] else None
    r = lambda v: None if v is None else round(v, 2)
    return MatchedComparison(
        amc_buffer=req.amc_buffer, amc_cover_weeks=round(cov_amc, 2), amc_stockout_days=round(so_amc, 1),
        farmasight_stockout_days_same_cover=r(so_same),
        stockout_reduction_pct=None if so_same is None or so_amc <= 0 else round((so_amc - so_same) / so_amc * 100, 1),
        farmasight_cover_same_stockouts=r(cov_same),
        inventory_reduction_pct=None if cov_same is None else round((cov_amc - cov_same) / cov_amc * 100, 1),
        curve=[ServicePoint(service_level=sv, cover_weeks=round(c, 2), stockout_days=round(so, 1)) for c, so, sv in curve],
        note=("Klaim dampak yang sah: hari kosong pada persediaan yang sama, atau persediaan pada hari kosong yang sama. "
              "Indikator tunggal lain membandingkan dua titik operasi berbeda (layanan FarmaSight vs buffer AMC)."))


def _red(base, new):
    return None if base is None or base <= 1e-9 else round((base - new) / base * 100, 1)


def run_backtest(req: BacktestRequest) -> BacktestResponse:
    wx = weather_frame(req.weather)
    K = C.MAX_HORIZON_WEEKS
    items, skipped = [], []
    for d in req.drugs:
        c = clean_history(d.history)
        if len(c.y) < C.MIN_BACKTEST_WEEKS:
            skipped.append(f"{d.name}: riwayat {len(c.y)} minggu (minimal {C.MIN_BACKTEST_WEEKS}).")
        else:
            items.append((d, c))
    if not items:
        raise ValueError(f"Tidak ada obat dengan riwayat >= {C.MIN_BACKTEST_WEEKS} minggu.")

    splits = {d.drug_id: max(int(len(c.y) * req.train_frac), C.MIN_WEEKS) for d, c in items}
    trunc = {d.drug_id: CleanSeries(c.y.iloc[: splits[d.drug_id]], 0, 0) for d, c in items}
    # Parameter cuaca dipelajari HANYA dari jendela latih; dipakai ulang apa adanya pada fase uji (tanpa kebocoran)
    ctx = make_context(trunc, wx, fit_end=max(t.y.index[-1] for t in trunc.values()))
    train_bundles = [make_bundle(d.drug_id, d.name, trunc[d.drug_id], wx, ctx) for d, c in items]
    if C.ENGINE == "stat":
        stat, model = StatEngine().fit({k: t.y.to_numpy() for k, t in trunc.items()}), None
    else:
        stat, model = None, train_pooled(train_bundles)

    tot = dict(so_b=0.0, so_f=0.0, ex_b=0.0, ex_f=0.0, ae_b=0.0, ae_f=0.0, act=0.0, cov=0, ncov=0)
    per_drug, test_weeks, qarrs, covs_amc = [], 0, {}, []
    for d, c in items:
        y, split = c.y, splits[d.drug_id]
        yv, T = y.to_numpy(), len(y)
        test_weeks = max(test_weeks, T - split)
        if stat is not None:
            qarr = stat.path(d.drug_id, yv, split - 1)
        else:
            qarr = _test_quantiles(model, y, origin_frame(y, wx, ctx=ctx, drug_id=d.drug_id), split, K)
        qarrs[d.drug_id] = qarr
        seed = C.SEED + zlib.crc32(d.drug_id.encode()) % 1000      # deterministik antar-proses (hash() string diacak)
        sb, eb, cb = _simulate(yv, split, d, qarr, req.service_level, req.amc_buffer, req.expiry_horizon_weeks, "amc", seed)
        sf, ef, _ = _simulate(yv, split, d, qarr, req.service_level, req.amc_buffer, req.expiry_horizon_weeks, "fs", seed)
        per_drug.append(BacktestDrugResult(drug_id=d.drug_id, name=d.name,
                                           stockout_days_baseline=round(sb, 1), stockout_days_farmasight=round(sf, 1),
                                           expiry_risk_baseline=round(eb, 1), expiry_risk_farmasight=round(ef, 1)))
        covs_amc.append(cb)
        tot["so_b"] += sb; tot["so_f"] += sf; tot["ex_b"] += eb; tot["ex_f"] += ef
        for t in range(split - 1, T - 1):
            amc = yv[max(0, t - C.AMC_WINDOW_WEEKS + 1): t + 1].mean()
            for h in C.EVAL_HORIZONS:
                if t + h <= T - 1:
                    a, q = yv[t + h], qarr[t][h - 1]
                    tot["ae_f"] += abs(a - q[C.I_MED]); tot["ae_b"] += abs(a - amc); tot["act"] += a
                    tot["cov"] += int(q[C.I_LO] <= a <= q[C.I_HI]); tot["ncov"] += 1

    wape_b = tot["ae_b"] / tot["act"] * 100 if tot["act"] > 0 else None
    wape_f = tot["ae_f"] / tot["act"] * 100 if tot["act"] > 0 else None
    cov = tot["cov"] / tot["ncov"] * 100 if tot["ncov"] else None
    r_so, r_ex = _red(tot["so_b"], tot["so_f"]), _red(tot["ex_b"], tot["ex_f"])
    r_wp = _red(wape_b, wape_f) if wape_b is not None else None
    r = lambda v: None if v is None else round(v, 1)
    indicators = [
        Indicator(key="stockout_days", label="Hari obat kosong", baseline=r(tot["so_b"]), farmasight=r(tot["so_f"]),
                  change_pct=r_so, target="turun ≥ 30%", target_met=None if r_so is None else r_so >= 30),
        Indicator(key="expiry_risk", label="Nilai risiko kedaluwarsa (proksi)", baseline=r(tot["ex_b"]),
                  farmasight=r(tot["ex_f"]), change_pct=r_ex, target="turun ≥ 20%",
                  target_met=None if r_ex is None else r_ex >= 20),
        Indicator(key="wape", label="Kesalahan perkiraan (WAPE, %)", baseline=r(wape_b), farmasight=r(wape_f),
                  change_pct=r_wp, target="turun ≥ 15%", target_met=None if r_wp is None else r_wp >= 15),
        Indicator(key="interval_coverage", label="Cakupan interval prediksi 80% (%)", baseline=None,
                  farmasight=r(cov), change_pct=None, target="75–85%",
                  target_met=None if cov is None else 75 <= cov <= 85),
        Indicator(key="order_prep_time", label="Waktu menyusun permintaan", baseline=None, farmasight=None,
                  change_pct=None, target="turun > 50%", target_met=None),
    ]
    matched = _matched(items, splits, qarrs, req, float(np.mean(covs_amc)), tot["so_b"])
    return BacktestResponse(
        facility_id=req.facility_id, test_weeks=test_weeks, indicators=indicators, per_drug=per_drug,
        skipped=skipped,
        assumptions=[
            f"Model dilatih pada {int(req.train_frac * 100)}% awal riwayat; sisanya dipakai simulasi (tanpa kebocoran data).",
            f"Baseline AMC: rata-rata {C.AMC_WINDOW_WEEKS} minggu terakhir × (lead + review) × (1 + {req.amc_buffer:.0%}); kebijakan (s, S) sama.",
            "Pemakaian terobservasi diasumsikan = permintaan sebenarnya setelah koreksi hari kosong; pemakaian merata dalam minggu.",
            f"Risiko kedaluwarsa = stok posisi yang tidak habis dipakai dalam {req.expiry_horizon_weeks} minggu ke depan × harga satuan (proksi, tanpa data batch).",
            "Waktu menyusun permintaan tidak dapat dihitung otomatis; perlu uji dengan petugas.",
            "Pada data sintetis, hasil hanya menunjukkan mesinnya berjalan, bukan bukti manfaat di lapangan.",
        ],
        disclaimer=C.DISCLAIMER, matched=matched)
