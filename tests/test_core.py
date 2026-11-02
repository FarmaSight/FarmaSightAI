import numpy as np
import pandas as pd
import pytest
from app import config as C
from app.apriori import mine_rules
from app.data import clean_history
from app.forecasting import run_predictions
from app.policy import (cum_demand, days_to_stockout, order_levels, order_quantity,
                        risk_level, stockout_probability, week_samples)
from app.schemas import PredictionRequest, WeekRecord


def test_apriori_support_confidence():
    tx = [["A", "B"]] * 3 + [["A"]] * 1 + [["C"]] * 6          # n=10
    out = mine_rules(tx, min_support=0.1, min_confidence=0.5)
    r = [x for x in out.rules if x.antecedent == ["A"] and x.consequent == "B"][0]
    assert r.support == 0.3 and r.confidence == 0.75 and r.count == 3
    assert not any(x.consequent == "C" and x.antecedent == ["A"] for x in out.rules)


def test_censored_weeks_are_corrected_and_missing_filled():
    h = [WeekRecord(week_start=f"2026-01-{5 + 7 * i:02d}", demand=100) for i in range(3)]
    h[1] = WeekRecord(week_start="2026-01-12", demand=50, stockout_days=3)   # 7/(7-3) -> x1.75
    c = clean_history(h)
    assert abs(c.y.iloc[1] - 87.5) < 1e-6 and c.n_censored == 1
    gap = [h[0], WeekRecord(week_start="2026-01-26", demand=100)]            # minggu tengah hilang
    assert clean_history(gap).n_imputed == 2


def test_risk_thresholds():
    assert [risk_level(p) for p in (0.7, 0.58, 0.31, 0.12)] == ["tinggi", "sedang", "pantau", "rendah"]


def test_stockout_probability_monotone_in_stock():
    q = np.tile(np.array([60, 70, 85, 100, 115, 130, 140.0]), (4, 1))
    ws = week_samples(q, 4000, np.random.default_rng(1))
    cum = cum_demand(ws, 14)
    probs = [stockout_probability(cum, s) for s in (0, 100, 200, 300, 500)]
    assert probs[0] == 1.0 and probs == sorted(probs, reverse=True) and probs[-1] < 0.01


def test_days_to_stockout_and_order_rule():
    d, beyond = days_to_stockout(np.array([70.0, 70, 70, 70]), 140)
    assert abs(d - 14) < 1e-6 and not beyond
    assert days_to_stockout(np.zeros(4), 100) == (None, True)
    q = np.tile(np.array([60, 70, 85, 100, 115, 130, 140.0]), (4, 1))
    ws = week_samples(q, 4000, np.random.default_rng(2))
    rop, safety, S = order_levels(ws, 7, 7, 0.95)
    assert safety > 0 and S > rop
    assert order_quantity(rop + 1, rop, S, 10) == 0           # di atas titik pesan -> tidak memesan
    assert order_quantity(rop - 1, rop, S, 10) % 10 == 0       # kelipatan kemasan


@pytest.mark.parametrize("engine", ["stat", "gbm"])
def test_predictions_end_to_end(dataset, monkeypatch, engine):
    monkeypatch.setattr(C, "ENGINE", engine)
    res = run_predictions(PredictionRequest(**dataset))
    assert res.meta.engine == engine
    assert len(res.predictions) == len(dataset["drugs"])
    short = [p for p in res.predictions if p.status == "insufficient_data"]
    assert len(short) == 1 and short[0].risk == "tinjau_data" and short[0].recommendation is None
    for p in res.predictions:
        if p.status != "ok":
            continue
        assert 0 <= p.stockout_probability <= 1
        assert all(f.p10 <= f.p50 <= f.p90 for f in p.demand_forecast)
        assert {r.key for r in p.reasons} == {"pola_pemakaian", "sinyal_cuaca", "stok_pengaman"}
        # konsistensi: risiko tinggi/sedang berarti stok di bawah titik pesan -> ada saran pesan
        if p.risk in ("tinggi", "sedang"):
            assert p.recommendation.should_reorder
    assert res.summary.total_drugs == 15
    if engine == "gbm":
        assert res.meta.weather_used and res.meta.conformal_n > 0
    else:                                   # mesin statistik tidak memakai cuaca historis dan tidak memakai conformal
        assert not res.meta.weather_used and res.meta.conformal_q is None and res.meta.trained_rows > 0
        assert all(p.model == "ses_empirical" for p in res.predictions if p.status == "ok")


def test_predictions_are_deterministic(dataset):
    a = run_predictions(PredictionRequest(**dataset))
    b = run_predictions(PredictionRequest(**dataset))
    assert a.model_dump() == b.model_dump()


def test_zero_stock_means_certain_stockout(dataset):
    d = dict(dataset)
    d["drugs"] = [dict(dataset["drugs"][0], stock_on_hand=0)]
    p = run_predictions(PredictionRequest(**d)).predictions[0]
    assert p.stockout_probability == 1.0 and p.risk == "tinggi" and p.days_to_stockout == 0


def test_gbm_works_without_weather(dataset, monkeypatch):
    monkeypatch.setattr(C, "ENGINE", "gbm")
    res = run_predictions(PredictionRequest(**dict(dataset, weather=[])))
    assert not res.meta.weather_used
    ok = [p for p in res.predictions if p.status == "ok"][0]
    assert "tidak dipakai" in [r for r in ok.reasons if r.key == "sinyal_cuaca"][0].text


def test_stat_engine_explains_that_weather_is_a_trigger_only(dataset):
    res = run_predictions(PredictionRequest(**dataset))      # mesin bawaan = stat
    ok = [p for p in res.predictions if p.status == "ok"][0]
    assert "pemicu peringatan" in [r for r in ok.reasons if r.key == "sinyal_cuaca"][0].text


def test_unknown_engine_is_rejected(dataset, monkeypatch):
    monkeypatch.setattr(C, "ENGINE", "ngawur")
    with pytest.raises(ValueError):
        run_predictions(PredictionRequest(**dataset))
