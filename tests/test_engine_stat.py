"""Mesin statistik: kebenaran dasar, ketahanan, dan perbandingan keputusan pada persediaan sama."""
import numpy as np
import pytest
from datetime import date
from app import config as C
from app.backtest import run_backtest
from app.engine_stat import StatEngine, best_alpha, ses_levels
from app.schemas import BacktestRequest
from app.synthetic import make_dataset


def test_ses_tracks_a_level_shift_and_alpha_follows_volatility():
    y = np.concatenate([np.full(30, 100.0), np.full(30, 200.0)])
    assert abs(ses_levels(y, 0.3)[-1] - 200) < 1 and ses_levels(y, 0.05)[-1] < 200
    rng = np.random.default_rng(0)
    stable = 100 + rng.normal(0, 2, 80)
    walk = 100 + np.cumsum(rng.normal(0, 8, 80))                 # level bergeser: alpha harus lebih besar
    assert best_alpha(walk) > best_alpha(stable)


def test_quantiles_are_monotone_positive_and_scale_with_level():
    rng = np.random.default_rng(1)
    series = {f"r{i}": rng.gamma(25, 10 * (i + 1) / 25, 80) for i in range(6)}
    e = StatEngine().fit(series)
    for k, y in series.items():
        q = e.forecast(k, y)
        assert q.shape == (C.MAX_HORIZON_WEEKS, len(C.TAUS)) and np.all(np.diff(q, axis=1) >= 0) and np.all(q >= 0)
    assert e.forecast("r5", series["r5"])[0, 3] > 3 * e.forecast("r0", series["r0"])[0, 3]


def test_intermittent_series_get_their_own_ratio_distribution():
    rng = np.random.default_rng(2)
    series = {f"r{i}": rng.gamma(25, 8, 80) for i in range(4)}
    series.update({f"i{i}": rng.binomial(1, 0.5, 80) * rng.lognormal(3, 0.5, 80) for i in range(4)})
    e = StatEngine().fit(series)
    assert {e.group[k] for k in series if k.startswith("i")} == {"int"} and {e.group[k] for k in series if k.startswith("r")} == {"reg"}
    # intermiten: kuantil bawah = 0 (banyak minggu tanpa pemakaian) dan ekor atas lebih lebar daripada reguler
    assert e.q[("int", 1)][0] == 0.0 and e.q[("reg", 1)][0] > 0.5
    assert e.q[("int", 1)][-1] > e.q[("reg", 1)][-1]


def test_pooled_fallback_when_group_has_too_few_samples():
    rng = np.random.default_rng(3)
    e = StatEngine().fit({"a": rng.gamma(25, 8, 80), "b": rng.binomial(1, 0.4, 14) * rng.lognormal(3, 0.5, 14)})
    assert np.all(np.isfinite(e.q[("int", 1)])) and np.all(np.isfinite(e.q[("reg", 1)]))


def test_path_uses_only_data_up_to_each_origin():
    rng = np.random.default_rng(4)
    y = rng.gamma(25, 8, 80)
    e = StatEngine().fit({"a": y[:50]})
    y2 = y.copy(); y2[60:] *= 10                                   # ubah data masa depan
    p1, p2 = e.path("a", y, 49), e.path("a", y2, 49)
    assert all(np.allclose(p1[t], p2[t]) for t in range(49, 60))   # asal t<60 tidak terpengaruh
    assert not np.allclose(p1[70], p2[70])


@pytest.fixture(scope="module")
def backtest_stat():
    d = make_dataset(end=date(2026, 10, 30))
    keep = ("drug_id", "name", "lead_time_days", "review_period_days", "pack_size", "history")
    return run_backtest(BacktestRequest(facility_id="t", weather=d["weather"], drugs=[{k: v for k, v in x.items() if k in keep} for x in d["drugs"]]))


def test_backtest_matched_comparison_is_present_and_coherent(backtest_stat):
    m = backtest_stat.matched
    assert m is not None and len(m.curve) == 7
    covers = [p.cover_weeks for p in m.curve]
    assert covers == sorted(covers)                                # persediaan naik dengan tingkat layanan
    stockouts = [p.stockout_days for p in m.curve]
    assert stockouts[0] >= stockouts[-1]                           # hari kosong turun dengan tingkat layanan
    assert m.farmasight_stockout_days_same_cover is not None and m.stockout_reduction_pct is not None
    assert "titik operasi" in m.note


def test_stat_engine_beats_amc_buffer_at_equal_inventory(backtest_stat):
    """Pada persediaan yang sama, kebijakan kuantil tidak boleh lebih buruk dari AMC+buffer (bukti: experiments/README.md)."""
    assert backtest_stat.matched.stockout_reduction_pct > 0


def test_backtest_is_deterministic_across_processes():
    """Regresi: hash() string diacak per proses; backtest harus memberi hasil identik di proses berbeda."""
    import os, subprocess, sys
    code = (
        "from datetime import date\n"
        "from app.synthetic import make_dataset\n"
        "from app.schemas import BacktestRequest\n"
        "from app.backtest import run_backtest\n"
        "d = make_dataset(n_drugs=8, weeks=60, end=date(2026, 10, 30))\n"
        "keep = ('drug_id','name','lead_time_days','review_period_days','pack_size','history')\n"
        "r = run_backtest(BacktestRequest(weather=d['weather'], drugs=[{k: v for k, v in x.items() if k in keep} for x in d['drugs']]))\n"
        "print(r.matched.model_dump_json(), [i.model_dump_json() for i in r.indicators])\n"
    )
    root = os.path.dirname(os.path.dirname(__file__))
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("1", "2")]
    assert outs[0].strip() and outs[0] == outs[1]
