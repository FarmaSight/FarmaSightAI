"""Dari kuantil permintaan mingguan menjadi: peluang habis, hari menuju habis, titik & jumlah pesan."""
from __future__ import annotations
import math
import numpy as np
from scipy.special import ndtr
from .config import (RISK_PANTAU, RISK_SEDANG, RISK_TINGGI, TAUS, WEEK_CORR)

_EXT_T = np.concatenate([[0.0], np.asarray(TAUS), [1.0]])


def week_samples(q: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sampel permintaan per minggu (n, K) dari fungsi kuantil hasil interpolasi.
    Antarminggu dikorelasikan (copula Gauss, WEEK_CORR) agar ketidakpastian kumulatif tidak diremehkan.
    Ekor di luar kuantil 5%/95% diekstrapolasi linear (asumsi)."""
    K = q.shape[0]
    z0 = rng.standard_normal((n, 1))
    zk = rng.standard_normal((n, K))
    u = ndtr(math.sqrt(WEEK_CORR) * z0 + math.sqrt(1 - WEEK_CORR) * zk)
    out = np.empty((n, K))
    for k in range(K):
        lo = max(0.0, 2 * q[k, 0] - q[k, 1])
        hi = q[k, -1] + 2 * (q[k, -1] - q[k, -2])
        out[:, k] = np.interp(u[:, k], _EXT_T, np.concatenate([[lo], q[k], [hi]]))
    return out


def cum_demand(ws: np.ndarray, days: float) -> np.ndarray:
    """Permintaan kumulatif selama `days` hari (minggu terakhir dihitung proporsional)."""
    w = np.clip(days / 7.0 - np.arange(ws.shape[1]), 0.0, 1.0)
    return ws @ w


def stockout_probability(cum: np.ndarray, stock: float) -> float:
    if stock <= 0:
        return 1.0
    return float(np.mean(cum > stock))


def days_to_stockout(q50: np.ndarray, stock: float, cap: float = 90.0) -> tuple[float | None, bool]:
    """Perkiraan hari sampai stok habis menurut lintasan median. (hari, melewati_batas)."""
    if stock <= 0:
        return 0.0, False
    cum = np.cumsum(q50)
    hit = np.nonzero(cum >= stock)[0]
    if hit.size:
        k = int(hit[0])
        before = cum[k - 1] if k > 0 else 0.0
        rate = max(q50[k] / 7.0, 1e-9)
        return float(7 * k + (stock - before) / rate), False
    rate = q50[-1] / 7.0
    if rate <= 1e-9:
        return None, True
    days = 7 * len(q50) + (stock - cum[-1]) / rate
    return (cap, True) if days > cap else (float(days), False)


def risk_level(prob: float) -> str:
    if prob >= RISK_TINGGI:
        return "tinggi"
    if prob >= RISK_SEDANG:
        return "sedang"
    if prob >= RISK_PANTAU:
        return "pantau"
    return "rendah"


def ceil_pack(x: float, pack: int) -> float:
    return float(math.ceil(x / pack - 1e-9) * pack) if x > 0 else 0.0


def order_levels(ws: np.ndarray, lead_days: int, review_days: int, service: float):
    """Kebijakan periodic-review (R, s, S).
    s (titik pesan ulang) = kuantil permintaan selama lead time + periode review, karena stok baru
    dicek lagi setelah satu periode review. Stok pengaman = s - rata-rata permintaan pada jendela itu.
    S (target) = s + rata-rata permintaan satu periode review (satu siklus pesan)."""
    d_lr = cum_demand(ws, lead_days + review_days)
    rop = float(np.quantile(d_lr, service))
    safety = max(0.0, rop - float(d_lr.mean()))
    s_level = rop + float(cum_demand(ws, review_days).mean())
    return rop, safety, s_level


def order_quantity(position: float, rop: float, s_level: float, pack: int) -> float:
    if position > rop:
        return 0.0
    return ceil_pack(s_level - position, pack)
