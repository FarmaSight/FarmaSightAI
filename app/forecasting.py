"""Orkestrasi peramalan: siapkan data, latih model gabungan antarobat, hasilkan prediksi & saran."""
from __future__ import annotations
import zlib
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import config as C
from .data import CleanSeries, clean_history, weather_frame
from .engine_stat import StatEngine
from .features import EFF_COL, WEATHER_COLS, build_weather_context, expand, origin_frame, training_rows, uses_ctx
from .model import QuantileForecaster
from .policy import (cum_demand, days_to_stockout, order_levels, order_quantity,
                     risk_level, stockout_probability, week_samples)
from .schemas import (DrugInput, DrugPrediction, PredictionMeta, PredictionRequest,
                      PredictionResponse, Reason, Recommendation, Summary, WeeklyForecast)


@dataclass
class Bundle:
    drug_id: str
    name: str
    clean: CleanSeries
    origin: pd.DataFrame | None
    ok: bool
    ctx: object | None = None        # WeatherContext bersama (anomali hujan + sensitivitas per obat)


def uses_eff() -> bool:
    return uses_ctx()


def make_bundle(drug_id: str, name: str, clean: CleanSeries, wx, ctx=None) -> Bundle:
    ok = len(clean.y) >= C.MIN_WEEKS
    origin = origin_frame(clean.y, wx, ctx=ctx, drug_id=drug_id) if ok else None
    return Bundle(drug_id, name, clean, origin, ok, ctx)


def make_context(cleans: dict, wx, fit_end=None):
    """Konteks cuaca (anomali + sensitivitas per obat) hanya bila mode memakainya dan ada data hujan."""
    if not uses_eff() or wx is None:
        return None
    return build_weather_context(wx, {k: c.y for k, c in cleans.items() if len(c.y) >= C.MIN_WEEKS}, fit_end)


def prepare(drugs, wx) -> list[Bundle]:
    cleans = {d.drug_id: clean_history(d.history) for d in drugs}
    ctx = make_context(cleans, wx)
    return [make_bundle(d.drug_id, d.name, cleans[d.drug_id], wx, ctx) for d in drugs]


def train_pooled(bundles: list[Bundle], features=None, categorical=None, params=None) -> QuantileForecaster | None:
    """Satu model untuk semua obat (belajar antarobat). Split waktu per seri: latih | (celah) | kalibrasi."""
    tr, cal = [], []
    for b in bundles:
        if not b.ok:
            continue
        rows = training_rows(b.clean.y, b.origin, C.MAX_HORIZON_WEEKS)
        cut = int(len(b.clean.y) * (1 - C.CALIB_FRAC))
        tr.append(rows[rows["target_pos"] < cut])
        cal.append(rows[rows["origin_pos"] >= cut])
    if not tr:
        return None
    tr = pd.concat(tr)
    cal = pd.concat(cal) if cal else None
    if len(tr) < 60:
        return None
    return QuantileForecaster(features, categorical, params=params).fit(
        tr, tr["target"].to_numpy(),
        cal, None if cal is None else cal["target"].to_numpy(),
    )


def fallback_quantiles(y: pd.Series, K: int) -> np.ndarray:
    """Cadangan bila data terlalu sedikit untuk model: kuantil empiris 12 minggu terakhir."""
    recent = y.iloc[-12:].to_numpy()
    q = np.quantile(recent, C.TAUS)
    return np.tile(q, (K, 1))


def predict_quantiles(model: QuantileForecaster | None, b: Bundle, K: int, counterfactual=False):
    if model is None:
        return fallback_quantiles(b.clean.y, K), "empirical_fallback"
    last = b.origin.iloc[[-1]]
    X = pd.concat([expand(last, h) for h in range(1, K + 1)])
    if counterfactual:
        for c in WEATHER_COLS:
            X[c] = b.origin[c].mean()
        X[EFF_COL] = 0.0              # tanpa anomali hujan = pengaruh cuaca netral
    return model.predict(X) * float(last["scale"].iloc[0]), "quantile_gbm"


def _weather_effect(model, b: Bundle) -> float | None:
    """Selisih perkiraan median 2 minggu ke depan: cuaca aktual vs cuaca rata-rata historis."""
    if model is None:
        return None
    # Kolom di frame asal: fitur mentah bernama sama; efek cuaca bernama wx_eff_h1 (wx_eff baru dibuat saat ekspansi horizon)
    used = [c for c in model.features if c in WEATHER_COLS]
    if EFF_COL in model.features or model.adjust:
        used.append("wx_eff_h1")
    if not used or b.origin[used].isna().all().all():
        return None
    base, _ = predict_quantiles(model, b, 2, counterfactual=True)
    act, _ = predict_quantiles(model, b, 2)
    denom = float(base[:, C.I_MED].sum())
    return None if denom <= 1e-9 else float((act[:, C.I_MED].sum() - denom) / denom * 100)


def _reasons(b: Bundle, d: DrugInput, rop, safety, wx_effect, has_weather, engine: str = "gbm") -> list[Reason]:
    y = b.clean.y.to_numpy()
    recent, prev = y[-4:].mean(), y[-12:-4].mean() if len(y) >= 12 else y[:-4].mean()
    trend = (recent / prev - 1) * 100 if prev > 0 else 0.0
    txt = (f"Pemakaian 4 minggu terakhir {abs(trend):.0f}% "
           f"{'lebih tinggi' if trend >= 0 else 'lebih rendah'} dari 8 minggu sebelumnya.")
    if (y[-12:] == 0).mean() > 0.25:
        txt += " Pola permintaan tidak teratur (banyak minggu tanpa pemakaian)."
    out = [Reason(key="pola_pemakaian", label="Pola pemakaian", text=txt, value=round(trend, 1))]
    if wx_effect is None and engine == "stat":
        out.append(Reason(key="sinyal_cuaca", label="Sinyal cuaca",
                          text="Mesin statistik tidak memakai cuaca historis; prakiraan BMKG dipakai sebagai pemicu peringatan."))
    elif wx_effect is None:
        wtxt = "Data cuaca belum tersedia atau tidak cukup; sinyal cuaca tidak dipakai." if not has_weather \
            else "Sinyal cuaca tidak dapat dihitung untuk obat ini."
        out.append(Reason(key="sinyal_cuaca", label="Sinyal cuaca", text=wtxt))
    elif abs(wx_effect) < 2:
        out.append(Reason(key="sinyal_cuaca", label="Sinyal cuaca",
                          text="Pengaruh cuaca pada perkiraan 2 minggu ke depan kecil.", value=round(wx_effect, 1)))
    else:
        out.append(Reason(key="sinyal_cuaca", label="Sinyal cuaca",
                          text=f"Kondisi cuaca {'menaikkan' if wx_effect > 0 else 'menurunkan'} "
                               f"perkiraan 2 minggu ke depan sekitar {abs(wx_effect):.0f}%.",
                          value=round(wx_effect, 1)))
    out.append(Reason(key="stok_pengaman", label="Stok pengaman",
                      text=(f"Stok pengaman {safety:.0f} {d.unit}, titik pesan ulang {rop:.0f} {d.unit}; "
                            f"stok saat ini {d.stock_on_hand:.0f} {d.unit}."),
                      value=round(safety, 1)))
    return out


def run_predictions(req: PredictionRequest) -> PredictionResponse:
    wx = weather_frame(req.weather)
    bundles = prepare(req.drugs, wx)
    engine_name = C.ENGINE
    if engine_name == "stat":
        stat = StatEngine().fit({b.drug_id: b.clean.y.to_numpy() for b in bundles if b.ok})
        model = None
    elif engine_name == "gbm":
        stat, model = None, train_pooled(bundles)
    else:
        raise ValueError(f"FARMASIGHT_ENGINE tidak dikenal: {engine_name!r}; pilih 'stat' atau 'gbm'")
    K = C.MAX_HORIZON_WEEKS
    preds: list[DrugPrediction] = []

    for d, b in zip(req.drugs, bundles):
        if not b.ok:
            preds.append(DrugPrediction(
                drug_id=d.drug_id, name=d.name, unit=d.unit, status="insufficient_data",
                risk="tinjau_data",
                notes=[f"Riwayat {len(b.clean.y)} minggu; minimal {C.MIN_WEEKS} minggu diperlukan."]))
            continue
        if stat is not None:
            q, model_name = stat.forecast(d.drug_id, b.clean.y.to_numpy()), "ses_empirical"
        else:
            q, model_name = predict_quantiles(model, b, K)
        rng = np.random.default_rng([C.SEED, zlib.crc32(d.drug_id.encode())])
        ws = week_samples(q, C.N_SAMPLES, rng)

        prob = stockout_probability(cum_demand(ws, req.horizon_days), d.stock_on_hand)
        days, beyond = days_to_stockout(q[:, C.I_MED], d.stock_on_hand)
        rop, safety, s_level = order_levels(ws, d.lead_time_days, d.review_period_days, req.service_level)
        position = d.stock_on_hand + d.on_order
        qty = order_quantity(position, rop, s_level, d.pack_size)
        cov, _ = days_to_stockout(q[:, C.I_MED], position + qty)
        notes = []
        if b.clean.n_censored or b.clean.n_imputed:
            notes.append(f"{b.clean.n_censored} minggu dikoreksi karena hari obat kosong, "
                         f"{b.clean.n_imputed} minggu tidak tercatat diisi otomatis.")
        if model_name == "empirical_fallback":
            notes.append("Data gabungan belum cukup untuk melatih model; memakai kuantil empiris.")
        preds.append(DrugPrediction(
            drug_id=d.drug_id, name=d.name, unit=d.unit, status="ok", model=model_name,
            risk=risk_level(prob), stockout_probability=round(prob, 3),
            days_to_stockout=None if days is None else round(days, 1),
            days_to_stockout_beyond_cap=beyond,
            demand_forecast=[WeeklyForecast(week_offset=k + 1, p10=round(float(q[k, C.I_LO]), 1),
                                            p50=round(float(q[k, C.I_MED]), 1),
                                            p90=round(float(q[k, C.I_HI]), 1)) for k in range(K)],
            recommendation=Recommendation(
                reorder_point=round(rop, 1), safety_stock=round(safety, 1), order_up_to=round(s_level, 1),
                order_quantity=qty, should_reorder=qty > 0,
                coverage_days_after_order=None if cov is None else round(cov, 1)),
            reasons=_reasons(b, d, rop, safety, _weather_effect(model, b), wx is not None, engine_name),
            notes=notes))

    order = {"tinggi": 0, "sedang": 1, "pantau": 2, "rendah": 3, "tinjau_data": 4}
    preds.sort(key=lambda p: (order[p.risk], -(p.stockout_probability or 0)))
    by_risk = {k: 0 for k in order}
    for p in preds:
        by_risk[p.risk] += 1
    probs = [p.stockout_probability for p in preds if p.stockout_probability is not None]
    return PredictionResponse(
        facility_id=req.facility_id, predictions=preds,
        summary=Summary(total_drugs=len(preds), by_risk=by_risk,
                        reorder_suggestions=sum(1 for p in preds if p.recommendation and p.recommendation.should_reorder),
                        max_stockout_probability=max(probs) if probs else None),
        meta=PredictionMeta(
            model_version=C.VERSION, engine=engine_name, horizon_days=req.horizon_days,
            trained_rows=(stat.n_samples if stat is not None else (0 if model is None else model.trained_rows)),
            conformal_q=None if model is None or model.conformal_q is None else round(model.conformal_q, 4),
            conformal_n=0 if model is None else model.conformal_n,
            weather_used=wx is not None and stat is None, disclaimer=C.DISCLAIMER))
