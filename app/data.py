"""Pembersihan data: penyeragaman minggu, koreksi data tersensor (hari obat kosong), imputasi."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .config import MAX_CENSOR_FACTOR


def to_monday(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts).normalize()
    return ts - pd.Timedelta(days=ts.weekday())


@dataclass
class CleanSeries:
    y: pd.Series          # pemakaian mingguan setelah koreksi, indeks = hari Senin
    n_censored: int       # minggu dikoreksi karena ada hari kosong (1-6 hari)
    n_imputed: int        # minggu kosong total / tidak tercatat yang diisi


def clean_history(history) -> CleanSeries:
    """Pemakaian saat obat kosong tercatat rendah/nol padahal pasien tetap datang (tersensor).
    Minggu dengan 1-6 hari kosong diskalakan 7/(7-hari_kosong) (dibatasi); 7 hari kosong dianggap hilang."""
    if not history:
        return CleanSeries(pd.Series(dtype=float), 0, 0)
    df = pd.DataFrame(
        [{"week": to_monday(h.week_start), "demand": h.demand, "so": h.stockout_days} for h in history]
    )
    g = df.groupby("week").agg(demand=("demand", "sum"), so=("so", "max"))
    idx = pd.date_range(g.index.min(), g.index.max(), freq="7D")
    g = g.reindex(idx)
    missing = g["demand"].isna()
    so = g["so"].fillna(0).astype(int)
    y = g["demand"].astype(float).copy()
    partial = (so > 0) & (so < 7) & ~missing
    factor = np.minimum(7.0 / (7 - so[partial]), MAX_CENSOR_FACTOR)
    y[partial] = y[partial] * factor
    unknown = missing | (so >= 7)
    y[unknown] = np.nan
    n_imputed = int(unknown.sum())
    if y.notna().any():
        fill = y.rolling(5, center=True, min_periods=1).median()
        y = y.fillna(fill).fillna(float(y.median()))
    else:
        y = y.fillna(0.0)
    y.index.name = "week"
    return CleanSeries(y.astype(float), int(partial.sum()), n_imputed)


def weather_frame(weather) -> pd.DataFrame | None:
    if not weather:
        return None
    df = pd.DataFrame(
        [{"week": to_monday(w.week_start), "rain": w.rainfall_mm, "temp": w.temp_c} for w in weather]
    )
    df = df.groupby("week").mean(numeric_only=True)
    if df[["rain", "temp"]].isna().all().all():
        return None
    return df
