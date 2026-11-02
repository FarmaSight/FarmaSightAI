"""Fitur model. Semua fitur pada asal prakiraan (origin) t hanya memakai data sampai minggu t."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import config as C
from .config import EPS, SCALE_WINDOW

WEATHER_COLS = ["rain_g0", "rain_g1", "rain_g2", "rain_g3", "temp_g1", "temp_g2"]
BASE_FEATURES = ["h", "log_scale", "ratio_l0", "ratio_l1", "ratio_l2", "ratio_l3", "ratio_r4",
                 "zero_share8", "woy_sin", "woy_cos"]
FEATURES = BASE_FEATURES + WEATHER_COLS      # perilaku lama (WEATHER_MODE = "raw")
EFF_COL = "wx_eff"


# raw = kelompok lag cuaca mentah sebagai fitur GBM; eff = efek cuaca (selisih) sebagai fitur GBM;
# adj = efek cuaca sebagai penyesuaian multiplikatif PASCA-model (offset), bukan fitur GBM.
MODES = {
    "raw": dict(raw=True, eff=False, adj=False), "eff": dict(raw=False, eff=True, adj=False),
    "raw+eff": dict(raw=True, eff=True, adj=False), "adj": dict(raw=False, eff=False, adj=True),
    "raw+adj": dict(raw=True, eff=False, adj=True),
}


def mode_flags(mode: str | None = None) -> dict:
    mode = mode or C.WEATHER_MODE
    if mode not in MODES:
        raise ValueError(f"WEATHER_MODE tidak dikenal: {mode!r}; pilih salah satu dari {sorted(MODES)}")
    return MODES[mode]


def uses_ctx(mode: str | None = None) -> bool:
    f = mode_flags(mode)
    return f["eff"] or f["adj"]


def feature_list(mode: str | None = None) -> list[str]:
    f = mode_flags(mode)
    return BASE_FEATURES + (WEATHER_COLS if f["raw"] else []) + ([EFF_COL] if f["eff"] else [])


# ---------------- cuaca: anomali hujan & sensitivitas per obat ----------------
@dataclass
class WeatherContext:
    """Parameter yang DIPELAJARI dari data sampai `fit_end` saja (mencegah kebocoran pada backtest)."""
    z: pd.Series                                   # anomali hujan terstandar (hujan dikurangi pola musimnya)
    beta: dict[str, np.ndarray] = field(default_factory=dict)   # sensitivitas per obat, lag 0..SENS_MAX_LAG
    fit_end: pd.Timestamp | None = None


def _season_design(index: pd.DatetimeIndex, harmonics: int = 2) -> np.ndarray:
    t = np.asarray(index.dayofyear, dtype=float) / 365.25 * 2 * np.pi
    cols = [np.ones(len(t))] + [f(k * t) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)]
    return np.column_stack(cols)


def rain_anomaly(rain: pd.Series, fit_end: pd.Timestamp) -> pd.Series | None:
    """Hujan dikurangi pola musim (2 harmonik), dibagi simpangan baku pada data fit. None bila data terlalu sedikit."""
    fit = rain[rain.index <= fit_end].dropna()
    if len(fit) < C.WX_MIN_WEEKS:
        return None
    coef, *_ = np.linalg.lstsq(_season_design(fit.index), fit.to_numpy(), rcond=None)
    sd = float((fit.to_numpy() - _season_design(fit.index) @ coef).std())
    if sd < 1e-9:
        return None
    return (rain - _season_design(rain.index) @ coef) / sd


def drug_sensitivity(y: pd.Series, z: pd.Series, fit_end: pd.Timestamp):
    """Ridge: permintaan relatif (high-pass, log) terhadap anomali hujan lag 0..L. Mengembalikan (beta, se) atau None."""
    L = C.SENS_MAX_LAG
    yy = y[y.index <= fit_end]
    zz = z.reindex(yy.index)
    m = yy.rolling(9, center=True, min_periods=5).mean()
    u = np.log((yy + 1) / (m + 1))
    X = pd.concat([zz.shift(k) for k in range(L + 1)], axis=1)
    ok = X.notna().all(axis=1) & u.notna()
    if int(ok.sum()) < C.SENS_MIN_ROWS:
        return None
    A, b = X[ok].to_numpy(), u[ok].to_numpy()
    G = A.T @ A + C.SENS_RIDGE * np.eye(L + 1)
    beta = np.linalg.solve(G, A.T @ b)
    sigma = float((b - A @ beta).std())
    return beta, np.sqrt(np.diag(np.linalg.inv(G))) * sigma


def build_weather_context(wx: pd.DataFrame | None, series: dict[str, pd.Series], fit_end: pd.Timestamp | None = None):
    """Estimasi sensitivitas tiap obat lalu SUSUTKAN ke nol (empirical Bayes): bila antarobat tak ada pengaruh yang
    melebihi galat estimasi, bobot -> 0 sehingga model tidak mengarang pengaruh cuaca."""
    if wx is None or "rain" not in wx or not series:
        return None
    fit_end = fit_end or max(s.index[-1] for s in series.values())
    # Pengaman: obat dengan riwayat pendek tidak diestimasi (estimasi dari data sedikit terbukti merugikan)
    series = {k: y for k, y in series.items() if int((y.index <= fit_end).sum()) >= C.SENS_MIN_WEEKS}
    if not series:
        return None
    z = rain_anomaly(wx["rain"], fit_end)
    if z is None:
        return None
    est = {k: drug_sensitivity(y, z, fit_end) for k, y in series.items()}
    est = {k: v for k, v in est.items() if v is not None}
    if not est:
        return None
    B = np.array([v[0] for v in est.values()])
    SE2 = np.array([v[1] for v in est.values()]) ** 2
    if C.SENS_STRUCTURE == "rank1" and len(B) >= 3:
        # Profil lag bersama (arah utama antarobat) x amplitudo per obat; hanya amplitudo yang disusutkan ke nol.
        phi = np.linalg.svd(B, full_matrices=False)[2][0]
        phi = phi if phi.sum() >= 0 else -phi
        a, se2_a = B @ phi, SE2 @ (phi ** 2)
        tau2 = max(0.0, float((a ** 2).mean() - se2_a.mean()))
        shrunk = ((tau2 / (tau2 + se2_a)) * a)[:, None] * phi[None, :]
    else:
        tau2 = np.maximum(0.0, (B ** 2).mean(axis=0) - SE2.mean(axis=0))    # ragam pengaruh sebenarnya antarobat, per lag
        shrunk = (tau2 / (tau2 + SE2)) * B
    return WeatherContext(z=z, beta={k: shrunk[i] for i, k in enumerate(est)}, fit_end=fit_end)


# ---------------- fitur per minggu asal ----------------
def origin_frame(y: pd.Series, wx: pd.DataFrame | None, ctx: WeatherContext | None = None,
                 drug_id: str | None = None) -> pd.DataFrame:
    """Satu baris per minggu asal. Fitur dinormalisasi dengan skala (rata-rata 8 minggu)
    supaya satu model bisa dipakai bersama untuk banyak obat (belajar antarobat)."""
    scale = y.rolling(SCALE_WINDOW).mean().clip(lower=EPS)
    f = pd.DataFrame(index=y.index)
    f["scale"] = scale
    f["log_scale"] = np.log1p(scale)
    for k in range(4):
        f[f"ratio_l{k}"] = y.shift(k) / scale
    f["ratio_r4"] = y.rolling(4).mean() / scale
    f["zero_share8"] = (y == 0).astype(float).rolling(SCALE_WINDOW).mean()

    rain = temp = None
    if wx is not None:
        rain = wx["rain"].reindex(y.index) if "rain" in wx else None
        temp = wx["temp"].reindex(y.index) if "temp" in wx else None
    nan = pd.Series(np.nan, index=y.index)
    rain = nan if rain is None else rain
    temp = nan if temp is None else temp
    # Kelompok lag cuaca relatif terhadap minggu asal: 0, 1-2, 3-4, 5-8 minggu sebelumnya
    f["rain_g0"] = rain
    f["rain_g1"] = rain.shift(1).rolling(2, min_periods=1).mean()
    f["rain_g2"] = rain.shift(3).rolling(2, min_periods=1).mean()
    f["rain_g3"] = rain.shift(5).rolling(4, min_periods=1).mean()
    f["temp_g1"] = temp.shift(1).rolling(2, min_periods=1).mean()
    f["temp_g2"] = temp.shift(3).rolling(2, min_periods=1).mean()

    # Pengaruh cuaca RELATIF pada minggu target t+h (log-skala):
    #   efek_target = sum_{lag>=h} beta[lag] * z[t+h-lag]   (anomali minggu yang belum terjadi diasumsikan 0)
    #   efek_tertanam = rata-rata efek cuaca pada 8 minggu terakhir (sudah termuat dalam level terkini / 'scale')
    # Fitur = efek_target - efek_tertanam, agar pengaruh cuaca tidak dihitung dua kali.
    beta = None if ctx is None or drug_id is None else ctx.beta.get(drug_id)
    if beta is not None:
        z = ctx.z.reindex(y.index)
        full = pd.concat([beta[l] * z.shift(l) for l in range(len(beta))], axis=1).sum(axis=1, skipna=False)
        embedded = full.rolling(SCALE_WINDOW).mean()
    for h in range(1, C.MAX_HORIZON_WEEKS + 1):
        if beta is None:
            f[f"wx_eff_h{h}"] = np.nan
        else:
            terms = [beta[l] * z.shift(l - h) for l in range(h, len(beta))]
            f[f"wx_eff_h{h}"] = pd.concat(terms, axis=1).sum(axis=1, skipna=False) - embedded
    return f


def expand(origin: pd.DataFrame, h: int) -> pd.DataFrame:
    """Tambahkan horizon h dan musim minggu-target (sin/cos minggu dalam tahun)."""
    d = origin.copy()
    target_dates = d.index + pd.Timedelta(weeks=h)
    woy = np.asarray(target_dates.isocalendar().week, dtype=float)
    d["h"] = float(h)
    d["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    d["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    d[EFF_COL] = d[f"wx_eff_h{h}"]
    return d


def training_rows(y: pd.Series, origin: pd.DataFrame, h_max: int) -> pd.DataFrame:
    """Baris pelatihan (origin t, horizon h): target = y[t+h] / skala[t]. Kolom 'origin_pos' untuk split waktu."""
    parts = []
    pos = np.arange(len(y))
    for h in range(1, h_max + 1):
        d = expand(origin, h)
        d["target"] = (y.shift(-h) / origin["scale"]).clip(upper=10.0)
        d["origin_pos"] = pos
        d["target_pos"] = pos + h
        parts.append(d)
    out = pd.concat(parts)
    return out.dropna(subset=["scale", "target"] + ["ratio_l3", "ratio_r4"])
