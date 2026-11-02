"""Model kuantil (gradient boosting) + kalibrasi conformal (CQR) untuk rentang 80%."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from .config import (CONFORMAL_ALPHA, I_HI, I_LO, MIN_CALIB, SEED, TAUS)
from .features import EFF_COL, feature_list, mode_flags


class QuantileForecaster:
    def __init__(self, features: list[str] | None = None, categorical: list[str] | None = None, adjust: bool | None = None, params: dict | None = None):
        self.features = features or feature_list()
        self.adjust = mode_flags()["adj"] if adjust is None else adjust   # penyesuaian cuaca pasca-model
        self.categorical = categorical
        self.params = {**dict(max_iter=120, learning_rate=0.06, max_depth=3, min_samples_leaf=15, l2_regularization=1.0), **(params or {})}
        self.models: list[HistGradientBoostingRegressor] = []
        self.conformal_q: float | None = None
        self.conformal_n = 0
        self.trained_rows = 0

    def fit(self, X, y, X_cal=None, y_cal=None):
        X = X[self.features]
        self.trained_rows = len(X)
        self.models = [
            HistGradientBoostingRegressor(
                loss="quantile", quantile=tau, random_state=SEED, categorical_features=self.categorical, **self.params,
            ).fit(X, y)
            for tau in TAUS
        ]
        # Conformalized quantile regression (Romano dkk.) pada data kalibrasi yang terpisah waktu
        if X_cal is not None and len(X_cal) >= MIN_CALIB:
            raw = self._raw(X_cal)
            s = np.maximum(raw[:, I_LO] - y_cal, y_cal - raw[:, I_HI])
            n = len(s)
            level = min(1.0, np.ceil((n + 1) * (1 - CONFORMAL_ALPHA)) / n)
            self.conformal_q = float(np.quantile(s, level, method="higher"))
            self.conformal_n = n
        return self

    def _raw(self, X) -> np.ndarray:
        adj = None
        if self.adjust and EFF_COL in X.columns:   # offset multiplikatif, dibatasi agar anomali ekstrem tidak meledak
            adj = np.exp(np.clip(np.nan_to_num(X[EFF_COL].to_numpy(dtype=float), nan=0.0), -0.7, 0.7))
        P = np.sort(np.column_stack([m.predict(X[self.features]) for m in self.models]), axis=1)  # cegah kuantil bersilang
        return P if adj is None else P * adj[:, None]

    def predict(self, X) -> np.ndarray:
        """Kuantil (dalam satuan skala), dengan pelebaran conformal pada kuantil luar."""
        P = self._raw(X)
        if self.conformal_q is not None:
            taus = np.asarray(TAUS)
            shift = np.sign(taus - 0.5) * self.conformal_q * np.minimum(1.0, np.abs(taus - 0.5) / 0.4)
            P = P + shift[None, :]
        P = np.maximum.accumulate(np.clip(P, 0.0, None), axis=1)
        return P
