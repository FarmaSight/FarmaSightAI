"""Pengaman fitur cuaca eksperimental: tanpa kebocoran, tidak aktif pada riwayat pendek, menyusut ke nol saat hanya noise."""
import numpy as np
import pandas as pd
import pytest
from datetime import date
from app import config as C
from app.features import build_weather_context, drug_sensitivity, mode_flags, rain_anomaly
from app.forecasting import run_predictions
from app.schemas import PredictionRequest
from app.synthetic import make_dataset


def make_series(weeks, seed, strength=0.0, lag=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=weeks, freq="7D")
    woy = np.asarray(idx.isocalendar().week, dtype=float)
    rain = pd.Series(np.clip(55 + 45 * np.sin(2 * np.pi * (woy - 40) / 52.18) + rng.normal(0, 25, weeks), 0, None), index=idx)
    z = rain_anomaly(rain, idx[-1])
    y = 200 * rng.gamma(25, 1 / 25, weeks) * np.exp(strength * z.shift(lag).fillna(0).to_numpy())
    return rain, pd.Series(y, index=idx)


def demand_from(rain, seed, strength=0.0, lag=3):
    """Permintaan yang dipengaruhi hujan BERSAMA `rain` (semua obat satu fasilitas memakai hujan yang sama)."""
    rng = np.random.default_rng(seed)
    z = rain_anomaly(rain, rain.index[-1])
    y = 200 * rng.gamma(25, 1 / 25, len(rain)) * np.exp(strength * z.shift(lag).fillna(0).to_numpy())
    return pd.Series(y, index=rain.index)


def test_rain_anomaly_removes_season_and_is_standardised():
    rain, _ = make_series(156, 1)
    z = rain_anomaly(rain, rain.index[-1])
    woy = np.asarray(rain.index.isocalendar().week, dtype=float)
    assert abs(np.corrcoef(z, np.sin(2 * np.pi * (woy - 40) / 52.18))[0, 1]) < 0.15
    assert abs(z.std() - 1) < 0.05


def test_sensitivity_recovers_planted_lag_and_sign():
    hits = 0
    for seed in range(1, 6):
        rain, y = make_series(260, seed, strength=0.30, lag=3)
        z = rain_anomaly(rain, y.index[-1])
        beta, se = drug_sensitivity(y, z, y.index[-1])
        hits += int(np.argmax(beta) == 3 and beta[3] > 0)
    assert hits >= 4


def test_pure_noise_shrinks_toward_zero_but_planted_effect_survives(monkeypatch):
    monkeypatch.setattr(C, "SENS_MIN_WEEKS", 0)
    rain, _ = make_series(200, 99)
    noise = {f"n{i}": demand_from(rain, 10 + i) for i in range(8)}
    planted = {f"p{i}": demand_from(rain, 50 + i, strength=0.35) for i in range(4)}
    wx = pd.DataFrame({"rain": rain})
    ctx_noise = build_weather_context(wx, noise)
    ctx_mix = build_weather_context(wx, {**noise, **planted})
    noise_mag = np.mean([np.abs(b).max() for b in ctx_noise.beta.values()])
    mix_noise = np.mean([np.abs(ctx_mix.beta[k]).max() for k in noise])
    mix_planted = np.mean([np.abs(ctx_mix.beta[k]).max() for k in planted])
    assert noise_mag < 0.03                 # hanya noise: efek disusutkan hampir nol
    assert mix_planted > 3 * mix_noise      # efek nyata bertahan, noise tetap kecil


def test_guard_blocks_short_histories(monkeypatch):
    monkeypatch.setattr(C, "SENS_MIN_WEEKS", 90)
    rain, y = make_series(60, 3, strength=0.3)
    assert build_weather_context(pd.DataFrame({"rain": rain}), {"a": y}) is None


def test_no_leakage_from_data_after_fit_end(monkeypatch):
    monkeypatch.setattr(C, "SENS_MIN_WEEKS", 0)
    rain, y = make_series(150, 4, strength=0.3)
    cut = y.index[99]
    ctx1 = build_weather_context(pd.DataFrame({"rain": rain}), {"a": y, "b": make_series(150, 5)[1]}, fit_end=cut)
    rain2, y2 = rain.copy(), y.copy()
    rain2[rain2.index > cut] *= 7.0         # ubah drastis data SETELAH fit_end
    y2[y2.index > cut] *= 5.0
    ctx2 = build_weather_context(pd.DataFrame({"rain": rain2}), {"a": y2, "b": make_series(150, 5)[1]}, fit_end=cut)
    assert np.allclose(ctx1.beta["a"], ctx2.beta["a"])
    assert np.allclose(ctx1.z[:cut], ctx2.z[:cut])


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        mode_flags("ngawur")


def test_experimental_adj_mode_is_harmless_on_short_history(monkeypatch):
    """Mode 'adj' pada riwayat pendek (< SENS_MIN_WEEKS) tidak boleh mengubah hasil dibanding tanpa cuaca."""
    monkeypatch.setattr(C, "WEATHER_MODE", "adj")
    data = make_dataset(weeks=60, end=date(2026, 10, 30))
    with_wx = run_predictions(PredictionRequest(**data))
    without = run_predictions(PredictionRequest(**dict(data, weather=[])))
    f = lambda r: [(p.drug_id, p.demand_forecast and [w.p50 for w in p.demand_forecast]) for p in r.predictions]
    assert f(with_wx) == f(without)


def test_experimental_adj_mode_end_to_end_on_long_history(monkeypatch):
    monkeypatch.setattr(C, "WEATHER_MODE", "adj")
    monkeypatch.setattr(C, "SENS_MIN_WEEKS", 90)
    res = run_predictions(PredictionRequest(**make_dataset(weeks=156, end=date(2026, 10, 30))))
    ok = [p for p in res.predictions if p.status == "ok"]
    assert ok and all(0 <= p.stockout_probability <= 1 for p in ok)
    assert all(f.p10 <= f.p50 <= f.p90 for p in ok for f in p.demand_forecast)
    assert all({r.key for r in p.reasons} == {"pola_pemakaian", "sinyal_cuaca", "stok_pengaman"} for p in ok)
