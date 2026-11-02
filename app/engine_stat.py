"""Mesin statistik: lokasi = exponential smoothing (SES), sebaran = kuantil rasio galat empiris GABUNGAN antarobat.

Dasar pemilihan (experiments/README.md): pada data sintetis, mesin ini lebih akurat daripada GBM pada kuantil (-5% s.d. -7%
pinball vs 'AMC + kuantil empiris', GBM +4% s.d. +6% pada 78 minggu), lebih baik pada keputusan stok untuk riwayat pendek,
setara pada riwayat 3 tahun, serta lebih sederhana, cepat, dan mudah dijelaskan ke petugas."""
from __future__ import annotations
import numpy as np
from . import config as C

ALPHA_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
INTERMITTENT_ZERO_SHARE = 0.20      # >= 20% minggu tanpa pemakaian -> kelompok intermiten
MIN_POOL = 50                       # minimal sampel rasio per kelompok/horizon; kurang dari ini pakai gabungan semua
WARM = 8                            # minggu awal dibuang saat mengumpulkan rasio (level SES belum stabil)


def ses_levels(y: np.ndarray, alpha: float) -> np.ndarray:
    out, prev = np.empty(len(y)), float(np.mean(y[:4]))
    for i, v in enumerate(y):
        prev = alpha * v + (1 - alpha) * prev
        out[i] = prev
    return out


def best_alpha(ytrain: np.ndarray, grid=ALPHA_GRID) -> float:
    """alpha yang meminimalkan galat kuadrat satu langkah di jendela latih."""
    sse = [float(np.sum((ytrain[1:] - ses_levels(ytrain, a)[:-1]) ** 2)) for a in grid]
    return grid[int(np.argmin(sse))]


class StatEngine:
    def __init__(self):
        self.alpha: dict[str, float] = {}
        self.group: dict[str, str] = {}
        self.q: dict[tuple[str, int], np.ndarray] = {}
        self.n_samples = 0

    def fit(self, series: dict[str, np.ndarray]) -> "StatEngine":
        K = C.MAX_HORIZON_WEEKS
        pools: dict[tuple[str, int], list] = {}
        for key, y in series.items():
            self.alpha[key] = best_alpha(y)
            self.group[key] = "int" if float(np.mean(y == 0)) >= INTERMITTENT_ZERO_SHARE else "reg"
            lv = np.maximum(ses_levels(y, self.alpha[key]), C.EPS)
            for h in range(1, K + 1):
                s = np.arange(WARM, len(y) - h)
                if len(s):
                    pools.setdefault((self.group[key], h), []).append(y[s + h] / lv[s])
        allq = {}
        for h in range(1, K + 1):
            parts = [np.concatenate(v) for (g, hh), v in pools.items() if hh == h]
            pooled_all = np.concatenate(parts) if parts else np.ones(1)
            allq[h] = np.quantile(pooled_all, C.TAUS)
            for g in ("reg", "int"):
                arr = np.concatenate(pools[(g, h)]) if (g, h) in pools else np.empty(0)
                self.n_samples += len(arr)
                self.q[(g, h)] = np.quantile(arr, C.TAUS) if len(arr) >= MIN_POOL else allq[h]
        return self

    def _ratio_q(self, key: str) -> np.ndarray:
        g = self.group.get(key, "reg")
        return np.array([self.q[(g, h)] for h in range(1, C.MAX_HORIZON_WEEKS + 1)])     # (K, taus)

    def forecast(self, key: str, y: np.ndarray) -> np.ndarray:
        """Kuantil (K, taus) pada asal terakhir."""
        return float(ses_levels(y, self.alpha[key])[-1]) * self._ratio_q(key)

    def path(self, key: str, y: np.ndarray, start: int) -> dict[int, np.ndarray]:
        """Kuantil untuk setiap asal t >= start (level SES diperbarui sampai t; alpha dan rasio tetap dari jendela latih)."""
        lv, rq = ses_levels(y, self.alpha[key]), self._ratio_q(key)
        return {int(t): lv[t] * rq for t in range(start, len(y))}
